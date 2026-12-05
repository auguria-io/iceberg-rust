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

//! One transaction with two snapshot-producing actions (an append and a
//! rewrite) commits as one catalog update against its base, and is refused
//! when the base is no longer current.

mod common;

use common::{data_file, live_paths, memory_table};
use iceberg::transaction::{ApplyTransactionAction, ManifestMergeRule, Transaction};
use iceberg::{Catalog, ExactCommitError, ExactCommitOutcome};

const DAY: i32 = 20_000;

async fn seeded() -> (iceberg::memory::MemoryCatalog, iceberg::TableIdent) {
    let (catalog, ident) = memory_table("multi-snapshot").await;
    let table = catalog.load_table(&ident).await.unwrap();
    let tx = Transaction::new(&table);
    let tx = tx
        .fast_append()
        .add_data_files([
            data_file(&table, "memory:///data/a.parquet", DAY, Some("fw")),
            data_file(&table, "memory:///data/b.parquet", DAY, Some("fw")),
        ])
        .apply(tx)
        .unwrap();
    tx.commit(&catalog).await.unwrap();
    (catalog, ident)
}

#[tokio::test]
async fn append_then_rewrite_commit_as_one_update() {
    let (catalog, ident) = seeded().await;
    let base = catalog.load_table_exact(&ident).await.unwrap();
    let table = base.table().clone();
    let snapshots_before = table.metadata().snapshots().count();

    let tx = Transaction::new(&table);
    let tx = tx
        .expire_snapshot()
        .expire_older_than(i64::MAX)
        .retain_last(10)
        .apply(tx)
        .unwrap();
    let tx = tx
        .merge_append()
        .set_check_duplicate(false)
        .set_merge_enabled(true)
        .set_merge_rule(ManifestMergeRule::SealedSize)
        .add_data_files([data_file(
            &table,
            "memory:///data/c.parquet",
            DAY,
            Some("fw"),
        )])
        .apply(tx)
        .unwrap();
    let tx = tx
        .rewrite_files()
        .delete_files([data_file(
            &table,
            "memory:///data/a.parquet",
            DAY,
            Some("fw"),
        )])
        .add_data_files([data_file(
            &table,
            "memory:///data/a2.parquet",
            DAY,
            Some("fw"),
        )])
        .set_partition_pruning(true)
        .apply(tx)
        .unwrap();
    let tx = tx
        .update_table_properties()
        .set("test.log-seq".to_string(), "7".to_string())
        .apply(tx)
        .unwrap();

    let out = tx.commit_exact_base(&catalog, base).await.unwrap();
    let ExactCommitOutcome::Committed(after) = out else {
        panic!("expected a commit")
    };
    assert_eq!(after.metadata().snapshots().count(), snapshots_before + 2);
    assert_eq!(
        after
            .metadata()
            .properties()
            .get("test.log-seq")
            .map(String::as_str),
        Some("7")
    );
    let reloaded = catalog.load_table(&ident).await.unwrap();
    assert_eq!(live_paths(&reloaded).await, vec![
        "memory:///data/a2.parquet".to_string(),
        "memory:///data/b.parquet".to_string(),
        "memory:///data/c.parquet".to_string(),
    ]);
}

#[tokio::test]
async fn rewrite_then_append_commit_as_one_update() {
    let (catalog, ident) = seeded().await;
    let base = catalog.load_table_exact(&ident).await.unwrap();
    let table = base.table().clone();

    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files([data_file(
            &table,
            "memory:///data/b.parquet",
            DAY,
            Some("fw"),
        )])
        .add_data_files([data_file(
            &table,
            "memory:///data/b2.parquet",
            DAY,
            Some("fw"),
        )])
        .apply(tx)
        .unwrap();
    let tx = tx
        .fast_append()
        .set_check_duplicate(false)
        .add_data_files([data_file(&table, "memory:///data/d.parquet", DAY, None)])
        .apply(tx)
        .unwrap();
    tx.commit_exact_base(&catalog, base).await.unwrap();

    let reloaded = catalog.load_table(&ident).await.unwrap();
    assert_eq!(live_paths(&reloaded).await, vec![
        "memory:///data/a.parquet".to_string(),
        "memory:///data/b2.parquet".to_string(),
        "memory:///data/d.parquet".to_string(),
    ]);
}

#[tokio::test]
async fn a_stale_base_is_still_refused() {
    let (catalog, ident) = seeded().await;
    let base = catalog.load_table_exact(&ident).await.unwrap();
    let table = base.table().clone();

    // Someone else commits first.
    let other = catalog.load_table(&ident).await.unwrap();
    let tx = Transaction::new(&other);
    let tx = tx
        .fast_append()
        .add_data_files([data_file(&other, "memory:///data/x.parquet", DAY, None)])
        .apply(tx)
        .unwrap();
    tx.commit(&catalog).await.unwrap();

    let tx = Transaction::new(&table);
    let tx = tx
        .fast_append()
        .add_data_files([data_file(&table, "memory:///data/c.parquet", DAY, None)])
        .apply(tx)
        .unwrap();
    let tx = tx
        .rewrite_files()
        .delete_files([data_file(
            &table,
            "memory:///data/a.parquet",
            DAY,
            Some("fw"),
        )])
        .add_data_files([data_file(
            &table,
            "memory:///data/a2.parquet",
            DAY,
            Some("fw"),
        )])
        .apply(tx)
        .unwrap();
    match tx.commit_exact_base(&catalog, base).await {
        Err(ExactCommitError::ContendedNoMutation { .. }) => {}
        other => panic!("expected contended, got {other:?}"),
    }
}

#[tokio::test]
async fn a_rewrite_of_more_than_the_table_holds_is_refused_without_panicking() {
    let (catalog, ident) = seeded().await;
    let base = catalog.load_table_exact(&ident).await.unwrap();
    let table = base.table().clone();
    // The table holds 2 files (20 records); the rewrite names 5 that are not
    // live (50 records). The snapshot totals would go below zero.
    let gone: Vec<_> = (0..5)
        .map(|i| {
            data_file(
                &table,
                &format!("memory:///data/gone-{i}.parquet"),
                DAY,
                Some("fw"),
            )
        })
        .collect();
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files(gone)
        .add_data_files([data_file(
            &table,
            "memory:///data/out.parquet",
            DAY,
            Some("fw"),
        )])
        .apply(tx)
        .unwrap();
    match tx.commit_exact_base(&catalog, base).await {
        Err(ExactCommitError::BeforeCas { source }) => {
            assert!(
                source.to_string().contains("not in the current snapshot"),
                "{source}"
            );
        }
        other => panic!("expected a refusal before the CAS, got {other:?}"),
    }
}

/// Once a snapshot leaves a total out (here the third append takes
/// `total-records` past `u64::MAX`), later snapshots leave it out too instead
/// of counting again from zero.
#[tokio::test]
async fn a_left_out_total_stays_left_out() {
    let (catalog, ident) = memory_table("left-out-total").await;
    // A manifest stores record counts as `i64`.
    let huge = i64::MAX as u64;
    for (n, records) in [huge, huge, huge, 10].into_iter().enumerate() {
        let table = catalog.load_table(&ident).await.unwrap();
        let file = iceberg::spec::DataFileBuilder::default()
            .content(iceberg::spec::DataContentType::Data)
            .file_path(format!("memory:///data/{n}.parquet"))
            .file_format(iceberg::spec::DataFileFormat::Parquet)
            .file_size_in_bytes(1_000)
            .record_count(records)
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .partition(
                data_file(&table, "memory:///unused", DAY, Some("fw"))
                    .partition()
                    .clone(),
            )
            .build()
            .unwrap();
        let tx = Transaction::new(&table);
        let tx = tx.fast_append().add_data_files([file]).apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();
        let summary = &table
            .metadata()
            .current_snapshot()
            .unwrap()
            .summary()
            .additional_properties;
        assert_eq!(summary["total-data-files"], (n + 1).to_string());
        match n {
            0 | 1 => assert_eq!(
                summary["total-records"],
                (huge * (n as u64 + 1)).to_string()
            ),
            _ => assert!(
                !summary.contains_key("total-records"),
                "snapshot {n}: total-records = {}",
                summary["total-records"]
            ),
        }
    }
}
