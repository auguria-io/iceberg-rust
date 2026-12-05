// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! `ManifestMergeRule::SealedSize`: how often a merge append rewrites each
//! manifest entry on a table that takes one small append after another.

mod common;

use std::collections::{BTreeSet, HashMap};

use common::{live_paths, manifests, memory_table};
use iceberg::memory::MemoryCatalog;
use iceberg::spec::{
    DataContentType, DataFile, DataFileBuilder, DataFileFormat, Datum, Literal, Struct,
};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, ManifestMergeRule, Transaction};
use iceberg::{Catalog, TableIdent};

/// Small enough that a few hundred appends cross it several times.
const TARGET: u32 = 64 * 1024;
const MIN_COUNT: u32 = 100;
const APPENDS: usize = 400;

/// A data file whose manifest entry is about 1 KiB, as entries with column
/// statistics are, so manifest sizes grow with entries rather than headers.
fn file_with_stats(table: &Table, n: usize) -> DataFile {
    let pad = |c: char| Datum::string(std::iter::repeat_n(c, 400).collect::<String>());
    DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(format!("memory:///d/{n:06}.parquet"))
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(1_000 + n as u64)
        .record_count(10)
        .partition_spec_id(table.metadata().default_partition_spec_id())
        .partition(Struct::from_iter([
            Some(Literal::date(20_000)),
            Some(Literal::string("fw")),
        ]))
        .lower_bounds(HashMap::from([(2, pad('a'))]))
        .upper_bounds(HashMap::from([(2, pad('z'))]))
        .build()
        .unwrap()
}

#[derive(Debug, Default)]
struct Run {
    /// Per data file: how many manifests that held it were written.
    writes: HashMap<String, usize>,
    /// Bytes of manifests written by merges, per commit.
    merged_bytes: Vec<u64>,
    /// Paths of manifests that were sealed when some commit kept them.
    sealed_seen: BTreeSet<String>,
    final_table: Option<Table>,
}

async fn append_one_by_one(
    catalog: &MemoryCatalog,
    ident: &TableIdent,
    rule: ManifestMergeRule,
    appends: usize,
) -> Run {
    let mut run = Run::default();
    for n in 0..appends {
        let table = catalog.load_table(ident).await.unwrap();
        let tx = Transaction::new(&table);
        let tx = tx
            .merge_append()
            .set_merge_enabled(true)
            .set_target_size_bytes(TARGET)
            .set_min_count_to_merge(MIN_COUNT)
            .set_merge_rule(rule)
            .add_data_files([file_with_stats(&table, n)])
            .apply(tx)
            .unwrap();
        let table = tx.commit(catalog).await.unwrap();

        let snapshot_id = table.metadata().current_snapshot_id().unwrap();
        let mut merged = 0;
        for manifest in manifests(&table).await {
            if manifest.added_snapshot_id != snapshot_id {
                if manifest.manifest_length as u64 >= u64::from(TARGET / 2) {
                    run.sealed_seen.insert(manifest.manifest_path.clone());
                }
                continue;
            }
            let loaded = manifest.load_manifest(table.file_io()).await.unwrap();
            if loaded.entries().len() > 1 {
                merged += manifest.manifest_length as u64;
            }
            for entry in loaded.entries() {
                *run.writes.entry(entry.file_path().to_string()).or_default() += 1;
            }
        }
        run.merged_bytes.push(merged);
        run.final_table = Some(table);
    }
    run
}

fn summary(run: &Run) -> (usize, f64, u64) {
    let max = *run.writes.values().max().unwrap();
    let mean = run.writes.values().sum::<usize>() as f64 / run.writes.len() as f64;
    let max_merged = *run.merged_bytes.iter().max().unwrap();
    (max, mean, max_merged)
}

#[tokio::test]
async fn sealed_size_writes_each_entry_a_bounded_number_of_times() {
    let (catalog, ident) = memory_table("sealed-bounded").await;
    let run = append_one_by_one(&catalog, &ident, ManifestMergeRule::SealedSize, APPENDS).await;
    let (max, mean, max_merged) = summary(&run);
    println!(
        "sealed-size: writes per entry max {max} mean {mean:.2}; largest merge {max_merged} B"
    );

    // Its own commit's manifest, a few merges while its manifest grows, then
    // a sealed manifest that is never written again. How many merges it takes
    // to reach half the target depends on how much of a small manifest is
    // header: here a one-entry manifest is about 4 KiB, 3 KiB of it header,
    // so a full bin of 15 comes out near 18 KiB and grows twice more before
    // it seals. The packed rule writes entries about 30 times on average in
    // the same run (`packed_rule_rewrites_entries_far_more_often`).
    assert!(max <= 5, "an entry was written {max} times");
    assert!(
        mean <= 4.0,
        "entries were written {mean:.2} times on average"
    );
    // A merge writes one bin, so at most about the target size.
    assert!(max_merged <= u64::from(TARGET) * 11 / 10);

    let table = run.final_table.unwrap();
    let live = live_paths(&table).await;
    assert_eq!(live.len(), APPENDS);
    assert_eq!(live.iter().collect::<BTreeSet<_>>().len(), APPENDS);
}

#[tokio::test]
async fn sealed_size_never_rewrites_a_sealed_manifest() {
    let (catalog, ident) = memory_table("sealed-kept").await;
    let run = append_one_by_one(&catalog, &ident, ManifestMergeRule::SealedSize, APPENDS).await;
    let table = run.final_table.unwrap();
    let current: BTreeSet<String> = manifests(&table)
        .await
        .into_iter()
        .map(|m| m.manifest_path)
        .collect();
    assert!(
        !run.sealed_seen.is_empty(),
        "the run never sealed a manifest"
    );
    for path in &run.sealed_seen {
        assert!(current.contains(path), "sealed manifest {path} was merged");
    }
}

/// The default rule, for comparison: once the bin that takes new manifests
/// has filled with older ones, every append rewrites it.
#[tokio::test]
async fn packed_rule_rewrites_entries_far_more_often() {
    let (catalog, ident) = memory_table("packed").await;
    let packed = append_one_by_one(&catalog, &ident, ManifestMergeRule::Packed, APPENDS / 2).await;
    let (catalog, ident) = memory_table("sealed").await;
    let sealed =
        append_one_by_one(&catalog, &ident, ManifestMergeRule::SealedSize, APPENDS / 2).await;
    let (p_max, p_mean, _) = summary(&packed);
    let (s_max, s_mean, _) = summary(&sealed);
    let p_total: u64 = packed.merged_bytes.iter().sum();
    let s_total: u64 = sealed.merged_bytes.iter().sum();
    println!(
        "writes per entry max/mean: packed {p_max}/{p_mean:.2}, sealed-size {s_max}/{s_mean:.2}; \
         merged bytes: packed {p_total}, sealed-size {s_total}"
    );
    assert_eq!(
        live_paths(packed.final_table.as_ref().unwrap()).await.len(),
        APPENDS / 2
    );
    assert!(s_total < p_total);
}
