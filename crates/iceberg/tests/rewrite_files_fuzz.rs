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

//! A seeded fuzz of appends and rewrites driven by a log, committed with the
//! exact-base compare-and-swap under faults.
//!
//! Each cycle loads the table, reads the log after the table's own cursor
//! (a table property written in the same catalog update as each snapshot),
//! and commits one append of the next run of append entries or one rewrite.
//! A rewrite whose inputs are not all live is skipped by moving the cursor
//! alone. Faults: stop before the catalog call, lose the reply, or let a
//! second committer run a whole cycle in between.
//!
//! After every cycle, whatever happened: the live files are exactly the log
//! folded up to the cursor, each once, so a removed file never comes back.
//!
//! `REWRITE_FUZZ_SEEDS` and `REWRITE_FUZZ_ENTRIES` scale the run (defaults
//! 16 and 120).

mod common;

use std::collections::{BTreeSet, HashMap};

use common::{data_file, entries, live_paths, memory_table};
use iceberg::memory::MemoryCatalog;
use iceberg::spec::DataFile;
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, ManifestMergeRule, Transaction};
use iceberg::{Catalog, ExactCommitError, ExactCommitOutcome, TableIdent};

const CURSOR: &str = "test.log-seq";
const RETAIN: i32 = 3;

/// Xorshift, so a seed gives the same log on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

#[derive(Clone, Debug)]
struct FileSpec {
    path: String,
    day: i32,
    product: Option<&'static str>,
}

impl FileSpec {
    fn data_file(&self, table: &Table) -> DataFile {
        data_file(table, &self.path, self.day, self.product)
    }
}

#[derive(Clone, Debug)]
enum Entry {
    Append(Vec<FileSpec>),
    Rewrite {
        remove: Vec<FileSpec>,
        add: Vec<FileSpec>,
    },
}

/// A random log, and the live set after each prefix of it. A rewrite's
/// inputs were live when it was planned, which may be several entries
/// earlier, so some may be gone by the time it is applied; such a rewrite
/// changes nothing.
fn gen_log(rng: &mut Rng, entries: usize) -> (Vec<Entry>, Vec<BTreeSet<String>>) {
    let mut log = vec![];
    let mut ever: Vec<FileSpec> = vec![];
    let mut live = BTreeSet::new();
    let mut states = vec![live.clone()];
    let mut serial = 0u64;
    let mut new_file = |day: i32, product: Option<&'static str>| {
        serial += 1;
        FileSpec {
            path: format!("memory:///data/{serial:08}.parquet"),
            day,
            product,
        }
    };
    for i in 0..entries {
        let day = 20_000 + (i / 40) as i32;
        if i > 5 && rng.chance(25) {
            let pool: Vec<&FileSpec> = if rng.chance(70) {
                ever.iter().filter(|f| live.contains(&f.path)).collect()
            } else {
                ever.iter().collect()
            };
            let take = 2 + rng.below(5) as usize;
            let mut remove: Vec<FileSpec> = vec![];
            for _ in 0..take.min(pool.len()) {
                let f = pool[rng.below(pool.len() as u64) as usize];
                if !remove.iter().any(|r| r.path == f.path) {
                    remove.push(f.clone());
                }
            }
            let add: Vec<FileSpec> = (0..1 + rng.below(2))
                .map(|_| new_file(remove[0].day, remove[0].product))
                .collect();
            if remove.iter().all(|f| live.contains(&f.path)) {
                for f in &remove {
                    live.remove(&f.path);
                }
                live.extend(add.iter().map(|f| f.path.clone()));
            }
            ever.extend(add.iter().cloned());
            log.push(Entry::Rewrite { remove, add });
        } else {
            let files: Vec<FileSpec> = (0..1 + rng.below(6))
                .map(|_| {
                    let day = if rng.chance(10) { day - 1 } else { day };
                    let product = match rng.below(10) {
                        0..=1 => None,
                        2..=6 => Some("fw"),
                        _ => Some("dns"),
                    };
                    new_file(day, product)
                })
                .collect();
            live.extend(files.iter().map(|f| f.path.clone()));
            ever.extend(files.iter().cloned());
            log.push(Entry::Append(files));
        }
        states.push(live.clone());
    }
    (log, states)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    CrashBeforeCas,
    LostReply,
    Interleave,
}

#[derive(Debug, PartialEq)]
enum Cycle {
    Idle,
    Appended,
    Rewrote,
    SkippedRewrite,
    Contended,
    Unknown,
    Crashed,
}

#[derive(Clone, Debug)]
struct Opts {
    /// Manifest merging in append commits, and with which rule.
    append_merge: Option<ManifestMergeRule>,
    /// Merge manifests in rewrite commits too (packed rule).
    merge_on_rewrite: bool,
    min_count: u32,
    target: u32,
    max_run: usize,
    /// The separate every-manifest existence check before a rewrite.
    check_file_existence: bool,
    /// Skip manifests by partition summary and data sequence range.
    pruning: bool,
}

impl Opts {
    fn for_seed(seed: u64) -> Self {
        Self {
            append_merge: match seed % 4 {
                0 => None,
                1 => Some(ManifestMergeRule::Packed),
                _ => Some(ManifestMergeRule::SealedSize),
            },
            merge_on_rewrite: seed.is_multiple_of(2),
            min_count: 2 + (seed % 3) as u32,
            target: if seed.is_multiple_of(5) {
                16 * 1024
            } else {
                8 << 20
            },
            max_run: 1 + (seed % 5) as usize,
            check_file_existence: seed % 3 == 1,
            pruning: !seed.is_multiple_of(3),
        }
    }
}

fn cursor(table: &Table) -> usize {
    table
        .metadata()
        .properties()
        .get(CURSOR)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// The oldest and newest data sequence number of the files among `paths`
/// that are live in `table`, as a compaction planner reads them.
async fn sequence_range(table: &Table, paths: &BTreeSet<&str>) -> Option<(i64, i64)> {
    let seqs: Vec<i64> = entries(table)
        .await
        .into_iter()
        .filter(|e| e.is_alive() && paths.contains(e.file_path()))
        .filter_map(|e| e.sequence_number())
        .collect();
    Some((*seqs.iter().min()?, *seqs.iter().max()?))
}

async fn cycle(
    catalog: &MemoryCatalog,
    ident: &TableIdent,
    log: &[Entry],
    o: &Opts,
    fault: Fault,
) -> Cycle {
    let base = catalog.load_table_exact(ident).await.unwrap();
    let table = base.table().clone();
    let n = cursor(&table);
    if n >= log.len() {
        return Cycle::Idle;
    }
    let mut tx = Transaction::new(&table);
    // Expiry first: every requirement is checked against the base.
    tx = tx
        .expire_snapshot()
        .expire_older_than(i64::MAX)
        .retain_last(RETAIN)
        .apply(tx)
        .unwrap();
    let (next, rewrite) = match &log[n] {
        Entry::Append(_) => {
            let mut files = vec![];
            let mut m = n;
            while m < log.len() && m - n < o.max_run {
                let Entry::Append(specs) = &log[m] else { break };
                files.extend(specs.iter().map(|f| f.data_file(&table)));
                m += 1;
            }
            tx = match o.append_merge {
                Some(rule) => tx
                    .merge_append()
                    .set_check_duplicate(false)
                    .set_merge_enabled(true)
                    .set_merge_rule(rule)
                    .set_min_count_to_merge(o.min_count)
                    .set_target_size_bytes(o.target)
                    .add_data_files(files)
                    .apply(tx)
                    .unwrap(),
                None => tx
                    .fast_append()
                    .set_check_duplicate(false)
                    .add_data_files(files)
                    .apply(tx)
                    .unwrap(),
            };
            (m, false)
        }
        Entry::Rewrite { remove, add } => {
            let mut action = tx
                .rewrite_files()
                .add_data_files(add.iter().map(|f| f.data_file(&table)))
                .delete_files(remove.iter().map(|f| f.data_file(&table)))
                .set_check_file_existence(o.check_file_existence);
            if o.pruning {
                action = action.set_partition_pruning(true);
                let paths = remove.iter().map(|f| f.path.as_str()).collect();
                if let Some((oldest, newest)) = sequence_range(&table, &paths).await {
                    action = action.set_removed_sequence_range(oldest, newest);
                }
            }
            if o.merge_on_rewrite {
                action.set_snapshot_properties(HashMap::from([
                    (
                        "commit.manifest-merge.enabled".to_string(),
                        "true".to_string(),
                    ),
                    (
                        "commit.manifest.min-count-to-merge".to_string(),
                        o.min_count.to_string(),
                    ),
                    (
                        "commit.manifest.target-size-bytes".to_string(),
                        o.target.to_string(),
                    ),
                ]));
            }
            tx = action.apply(tx).unwrap();
            (n + 1, true)
        }
    };
    tx = tx
        .update_table_properties()
        .set(CURSOR.to_string(), next.to_string())
        .apply(tx)
        .unwrap();

    match fault {
        Fault::CrashBeforeCas => return Cycle::Crashed,
        Fault::Interleave => {
            Box::pin(cycle(catalog, ident, log, o, Fault::None)).await;
        }
        Fault::None | Fault::LostReply => {}
    }
    let result = tx.commit_exact_base(catalog, base).await;
    if fault == Fault::LostReply {
        return Cycle::Unknown;
    }
    match result {
        Ok(ExactCommitOutcome::Committed(_)) if rewrite => Cycle::Rewrote,
        Ok(ExactCommitOutcome::Committed(_)) => Cycle::Appended,
        Ok(ExactCommitOutcome::Noop(_)) => panic!("a cycle with entries produced no update"),
        Err(ExactCommitError::ContendedNoMutation { .. }) => Cycle::Contended,
        Err(ExactCommitError::BeforeCas { source })
            if rewrite && source.to_string().contains("not in the current snapshot") =>
        {
            // The inputs are not all live in this base: the entry is a no-op,
            // which takes effect only if the same base is still current.
            let again = catalog.load_table_exact(ident).await.unwrap();
            if again.table().metadata_location() != table.metadata_location() {
                return Cycle::Contended;
            }
            let tx = Transaction::new(again.table());
            let tx = tx
                .update_table_properties()
                .set(CURSOR.to_string(), next.to_string())
                .apply(tx)
                .unwrap();
            match tx.commit_exact_base(catalog, again).await {
                Ok(_) => Cycle::SkippedRewrite,
                Err(ExactCommitError::ContendedNoMutation { .. }) => Cycle::Contended,
                Err(e) => panic!("skip commit failed: {e:?}"),
            }
        }
        Err(e) => panic!("commit failed: {e:?}"),
    }
}

/// Runs one seed to the end of its log; returns the first broken invariant.
async fn run_seed(seed: u64, entries: usize, tally: &mut HashMap<String, u64>) -> Option<String> {
    let (catalog, ident) = memory_table(&format!("fuzz-{seed}")).await;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed * 7919));
    let (log, states) = gen_log(&mut rng, entries);
    let o = Opts::for_seed(seed);
    let mut cycles = 0;
    loop {
        let fault = match rng.below(100) {
            0..=44 => Fault::None,
            45..=59 => Fault::CrashBeforeCas,
            60..=79 => Fault::LostReply,
            _ => Fault::Interleave,
        };
        let out = cycle(&catalog, &ident, &log, &o, fault).await;
        cycles += 1;
        *tally.entry(format!("{out:?}")).or_default() += 1;

        let table = catalog.load_table(&ident).await.unwrap();
        let c = cursor(&table);
        let live = live_paths(&table).await;
        let set: BTreeSet<String> = live.iter().cloned().collect();
        if live.len() != set.len() {
            return Some(format!("seed {seed}: a path is live twice at cursor {c}"));
        }
        if set != states[c] {
            return Some(format!(
                "seed {seed} ({o:?}): at cursor {c} after {out:?} ({fault:?}): \
                 {} removed files live again, {} files missing",
                set.difference(&states[c]).count(),
                states[c].difference(&set).count(),
            ));
        }
        if table.metadata().snapshots().count() > RETAIN as usize + 1 {
            return Some(format!("seed {seed}: retention not held"));
        }
        if c == log.len() && out == Cycle::Idle {
            return None;
        }
        assert!(cycles < 50 * entries, "seed {seed}: no progress");
    }
}

#[tokio::test]
async fn live_files_always_equal_the_log_folded_to_the_cursor() {
    let seeds: u64 = std::env::var("REWRITE_FUZZ_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let entries: usize = std::env::var("REWRITE_FUZZ_ENTRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);

    let mut tally = HashMap::new();
    let mut violations = vec![];
    for seed in 1..=seeds {
        if let Some(v) = run_seed(seed, entries, &mut tally).await {
            violations.push(v);
        }
    }
    let mut tally: Vec<_> = tally.into_iter().collect();
    tally.sort();
    println!(
        "rewrite fuzz: {seeds} seeds x {entries} entries; seeds that broke the invariant: {}",
        violations.len()
    );
    for (outcome, count) in tally {
        println!("  {outcome:16} {count}");
    }
    assert!(violations.is_empty(), "{violations:#?}");
}
