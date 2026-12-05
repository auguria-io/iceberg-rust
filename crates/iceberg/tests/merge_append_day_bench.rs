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

//! A simulated day on one busy table: what a merge append costs as the day
//! goes on, under each `ManifestMergeRule`. Ignored by default; run with
//!
//! ```sh
//! BENCH_RULE=sealed cargo test --release -p iceberg --test merge_append_day_bench -- --ignored --nocapture
//! ```
//!
//! Settings (environment):
//! - `BENCH_RULE`: `packed` or `sealed` (default `sealed`)
//! - `BENCH_COMMITS`: commits in the run (default 8640: one every 10 s for a day)
//! - `BENCH_ROLL`: commits between rolling compactions of the files appended
//!   since the last one (default 90; 0 for none)
//! - `BENCH_PRUNE`: `1` gives each rolling rewrite the data sequence range
//!   of its inputs (`set_removed_sequence_range`), so it reads only the
//!   manifests written since the last roll (default off)
//! - `BENCH_STAT_COLS`: columns with statistics in each entry (default 110)
//! - `BENCH_REPORTS`: progress lines over the run (default 8)
//!
//! Each commit appends 4 or 5 files (4.75 on average), expires snapshots past
//! the last 360 in the same catalog update, and merges manifests with an
//! 8 MiB target and a minimum count of 100. Times are CPU and memory only.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalog, MemoryCatalogBuilder};
use iceberg::spec::{
    DataContentType, DataFile, DataFileBuilder, DataFileFormat, Datum, Literal, NestedField,
    PrimitiveType, Schema, Struct, Transform, Type, UnboundPartitionSpec,
};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, ManifestMergeRule, Transaction};
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation, TableIdent};

const STRING_COLS: usize = 300;
const RETAIN: i32 = 360;
const DAY: i32 = 20_000;

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

async fn hot_table() -> (MemoryCatalog, TableIdent) {
    let catalog = MemoryCatalogBuilder::default()
        .load(
            "bench",
            HashMap::from([(
                MEMORY_CATALOG_WAREHOUSE.to_string(),
                "memory:///bench".to_string(),
            )]),
        )
        .await
        .unwrap();
    let namespace = NamespaceIdent::new("ns".to_string());
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let mut fields = vec![
        Arc::new(NestedField::optional(
            1,
            "ts",
            Type::Primitive(PrimitiveType::Timestamptz),
        )),
        Arc::new(NestedField::optional(
            2,
            "ts_ms",
            Type::Primitive(PrimitiveType::Long),
        )),
    ];
    fields.extend((0..STRING_COLS).map(|i| {
        Arc::new(NestedField::optional(
            3 + i as i32,
            format!("col_{i:04}"),
            Type::Primitive(PrimitiveType::String),
        ))
    }));
    let schema = Schema::builder().with_fields(fields).build().unwrap();
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(1, "event_day", Transform::Day)
        .unwrap()
        .build();
    catalog
        .create_table(
            &namespace,
            TableCreation::builder()
                .name("hot".to_string())
                .schema(schema)
                .partition_spec(spec)
                .build(),
        )
        .await
        .unwrap();
    (catalog, TableIdent::new(namespace, "hot".to_string()))
}

/// A data file with statistics on `stat_cols` columns: sizes, value and null
/// counts, and bounds with strings cut to 16 characters.
fn data_file(table: &Table, serial: u64, size: u64, stat_cols: usize) -> DataFile {
    let mut sizes = HashMap::new();
    let mut values = HashMap::new();
    let mut nulls = HashMap::new();
    let mut lower = HashMap::new();
    let mut upper = HashMap::new();
    for i in 0..stat_cols {
        let id = 1 + i as i32;
        sizes.insert(id, 40_000 + i as u64);
        values.insert(id, 15_000);
        nulls.insert(id, (i as u64 * 7) % 100);
        let (lo, hi) = match i {
            0 => {
                let t0 = i64::from(DAY) * 86_400_000_000;
                (
                    Datum::timestamptz_micros(t0 + 1),
                    Datum::timestamptz_micros(t0 + 3_600_000_000),
                )
            }
            1 => {
                let t0 = i64::from(DAY) * 86_400_000;
                (Datum::long(t0 + 1), Datum::long(t0 + 3_600_000))
            }
            _ => (
                Datum::string(format!("{:016x}", serial ^ (i as u64 * 31))),
                Datum::string(format!("{:016x}", !serial ^ (i as u64 * 17))),
            ),
        };
        lower.insert(id, lo);
        upper.insert(id, hi);
    }
    DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(format!(
            "memory:///bench/data/event_day={DAY}/{serial:08}.parquet"
        ))
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(size)
        .record_count(15_000)
        .partition_spec_id(table.metadata().default_partition_spec_id())
        .partition(Struct::from_iter([Some(Literal::date(DAY))]))
        .column_sizes(sizes)
        .value_counts(values)
        .null_value_counts(nulls)
        .lower_bounds(lower)
        .upper_bounds(upper)
        .build()
        .unwrap()
}

#[derive(Default)]
struct Window {
    append_ms: Vec<f64>,
    merged_bytes: u64,
    rewrite_ms: Vec<f64>,
}

impl Window {
    fn line(&mut self, commit: usize, table: &Table, manifests: &[iceberg::spec::ManifestFile]) {
        self.append_ms.sort_by(f64::total_cmp);
        let n = self.append_ms.len().max(1);
        let mean = self.append_ms.iter().sum::<f64>() / n as f64;
        let p50 = self.append_ms.get(n / 2).copied().unwrap_or_default();
        let p95 = self
            .append_ms
            .get(n * 95 / 100)
            .copied()
            .unwrap_or_default();
        let max = self.append_ms.last().copied().unwrap_or_default();
        let rw = if self.rewrite_ms.is_empty() {
            0.0
        } else {
            self.rewrite_ms.iter().sum::<f64>() / self.rewrite_ms.len() as f64
        };
        let live: u64 = manifests
            .iter()
            .map(|m| {
                u64::from(m.added_files_count.unwrap_or(0) + m.existing_files_count.unwrap_or(0))
            })
            .sum();
        let bytes: i64 = manifests.iter().map(|m| m.manifest_length).sum();
        println!(
            "{commit:6} | {live:7} {:4} {:8.1} | {mean:8.2} {p50:8.2} {p95:8.2} {max:8.1} | {:10.3} | {rw:8.1} | {}",
            manifests.len(),
            bytes as f64 / (1 << 20) as f64,
            self.merged_bytes as f64 / n as f64 / (1 << 20) as f64,
            table.metadata().snapshots().count(),
        );
        *self = Window::default();
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "benchmark: run with --ignored --nocapture, preferably --release"]
async fn merge_append_cost_over_a_day() {
    let rule = match std::env::var("BENCH_RULE").as_deref() {
        Ok("packed") => ManifestMergeRule::Packed,
        _ => ManifestMergeRule::SealedSize,
    };
    let commits: usize = env("BENCH_COMMITS", 8_640);
    let roll: usize = env("BENCH_ROLL", 90);
    let stat_cols: usize = env("BENCH_STAT_COLS", 110);
    let reports: usize = env("BENCH_REPORTS", 8);
    let prune = env("BENCH_PRUNE", 0u8) == 1;
    let every = (commits / reports.max(1)).max(1);

    let (catalog, ident) = hot_table().await;
    println!(
        "rule={rule:?} commits={commits} roll={roll} prune={prune} stat_cols={stat_cols} retain={RETAIN} target=8MiB min_count=100"
    );
    println!(
        "commit |    live  mfs   mf_MiB |  app_ms   app_p50  app_p95  app_max | merged_MiB/commit | rw_ms    | snapshots"
    );

    let mut serial = 0u64;
    let mut since_roll: Vec<DataFile> = vec![];
    // Data sequence numbers of the first and last append since the last roll.
    let mut roll_seqs: Option<(i64, i64)> = None;
    let mut window = Window::default();
    let wall = Instant::now();
    for c in 1..=commits {
        let table = catalog.load_table(&ident).await.unwrap();
        let files: Vec<DataFile> = (0..if c % 4 == 0 { 4 } else { 5 })
            .map(|_| {
                serial += 1;
                data_file(&table, serial, 11_000_000 + serial, stat_cols)
            })
            .collect();
        since_roll.extend(files.iter().cloned());

        let started = Instant::now();
        let tx = Transaction::new(&table);
        let tx = tx
            .expire_snapshot()
            .expire_older_than(i64::MAX)
            .retain_last(RETAIN)
            .apply(tx)
            .unwrap();
        let tx = tx
            .merge_append()
            .set_check_duplicate(false)
            .set_merge_enabled(true)
            .set_merge_rule(rule)
            .add_data_files(files)
            .apply(tx)
            .unwrap();
        let table = tx.commit(&catalog).await.unwrap();
        let seq = table
            .metadata()
            .current_snapshot()
            .unwrap()
            .sequence_number();
        roll_seqs = Some(roll_seqs.map_or((seq, seq), |(oldest, _)| (oldest, seq)));
        window
            .append_ms
            .push(started.elapsed().as_secs_f64() * 1_000.0);

        let snapshot_id = table.metadata().current_snapshot_id().unwrap();
        let manifests = table
            .metadata()
            .current_snapshot()
            .unwrap()
            .load_manifest_list(table.file_io(), table.metadata())
            .await
            .unwrap()
            .entries()
            .to_vec();
        window.merged_bytes += manifests
            .iter()
            .filter(|m| {
                m.added_snapshot_id == snapshot_id
                    && m.added_files_count.unwrap_or(0) + m.existing_files_count.unwrap_or(0) > 5
            })
            .map(|m| m.manifest_length as u64)
            .sum::<u64>();

        let table = if roll > 0 && c % roll == 0 {
            // Replace the files appended since the last roll with 128 MiB ones.
            let total: u64 = since_roll.iter().map(|f| f.file_size_in_bytes()).sum();
            let outputs = total.div_ceil(128 << 20);
            let added: Vec<DataFile> = (0..outputs)
                .map(|_| {
                    serial += 1;
                    data_file(&table, serial, 128 << 20, stat_cols)
                })
                .collect();
            let started = Instant::now();
            let tx = Transaction::new(&table);
            let mut action = tx
                .rewrite_files()
                .add_data_files(added)
                .delete_files(std::mem::take(&mut since_roll));
            if let (true, Some((oldest, newest))) = (prune, roll_seqs.take()) {
                action = action.set_removed_sequence_range(oldest, newest);
            }
            let tx = action.apply(tx).unwrap();
            let table = tx.commit(&catalog).await.unwrap();
            window
                .rewrite_ms
                .push(started.elapsed().as_secs_f64() * 1_000.0);
            table
        } else {
            table
        };

        if c % every == 0 || c == commits {
            let manifests = table
                .metadata()
                .current_snapshot()
                .unwrap()
                .load_manifest_list(table.file_io(), table.metadata())
                .await
                .unwrap()
                .entries()
                .to_vec();
            window.line(c, &table, &manifests);
        }
    }
    println!("wall {:.0} s", wall.elapsed().as_secs_f64());
}
