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

//! `RewriteFilesAction`: removed files stay removed, kept entries keep their
//! history, missing inputs fail the commit, and manifest pruning skips only
//! manifests that cannot hold a removed file.

mod common;

use std::collections::HashMap;

use common::{commit, data_file, entries, live_paths, manifests, memory_table};
use iceberg::memory::MemoryCatalog;
use iceberg::spec::{DataFile, ManifestFile, ManifestStatus};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::{Catalog, ErrorKind, TableIdent};

fn path(name: &str) -> String {
    format!("memory:///data/{name}.parquet")
}

fn file(table: &Table, name: &str, day: i32, product: Option<&str>) -> DataFile {
    data_file(table, &path(name), day, product)
}

/// One fast append per call, so each call adds one manifest.
async fn append(catalog: &MemoryCatalog, ident: &TableIdent, files: &[(&str, i32, Option<&str>)]) {
    let table = catalog.load_table(ident).await.unwrap();
    let files: Vec<DataFile> = files
        .iter()
        .map(|(name, day, product)| file(&table, name, *day, *product))
        .collect();
    let tx = Transaction::new(&table);
    let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
    commit(catalog, tx).await;
}

fn merge_in_rewrite() -> HashMap<String, String> {
    HashMap::from([
        (
            "commit.manifest-merge.enabled".to_string(),
            "true".to_string(),
        ),
        (
            "commit.manifest.min-count-to-merge".to_string(),
            "2".to_string(),
        ),
    ])
}

/// The manifest of the current snapshot that lists `name`.
async fn manifest_of(table: &Table, name: &str) -> ManifestFile {
    for manifest in manifests(table).await {
        let loaded = manifest.load_manifest(table.file_io()).await.unwrap();
        if loaded.entries().iter().any(|e| e.file_path() == path(name)) {
            return manifest;
        }
    }
    panic!("no manifest lists {name}");
}

fn names(paths: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = paths.iter().map(|n| path(n)).collect();
    out.sort();
    out
}

/// With manifests merged in rewrite commits, a merged manifest holds the
/// rewrite's `Deleted` entries next to live ones. Rewriting that manifest
/// again used to re-add every kept entry as `Added`, dead ones included.
#[tokio::test]
async fn merged_rewrite_does_not_bring_removed_files_back() {
    let (catalog, ident) = memory_table("resurrect").await;
    append(&catalog, &ident, &[
        ("a", 1, Some("fw")),
        ("b", 1, Some("fw")),
    ])
    .await;
    append(&catalog, &ident, &[("c", 1, Some("fw"))]).await;

    for (removed, added) in [("a", "a2"), ("b", "b2")] {
        let table = catalog.load_table(&ident).await.unwrap();
        let tx = Transaction::new(&table);
        let mut action = tx
            .rewrite_files()
            .delete_files([file(&table, removed, 1, Some("fw"))])
            .add_data_files([file(&table, added, 1, Some("fw"))]);
        action.set_snapshot_properties(merge_in_rewrite());
        let tx = action.apply(tx).unwrap();
        commit(&catalog, tx).await;
    }

    let table = catalog.load_table(&ident).await.unwrap();
    assert_eq!(live_paths(&table).await, names(&["a2", "b2", "c"]));
}

#[tokio::test]
async fn kept_entries_stay_existing_with_their_own_history() {
    let (catalog, ident) = memory_table("existing").await;
    append(&catalog, &ident, &[
        ("a", 1, Some("fw")),
        ("b", 1, Some("fw")),
    ])
    .await;
    let first = catalog.load_table(&ident).await.unwrap();
    let first_snapshot = first.metadata().current_snapshot().unwrap();

    let tx = Transaction::new(&first);
    let tx = tx
        .rewrite_files()
        .delete_files([file(&first, "a", 1, Some("fw"))])
        .add_data_files([file(&first, "a2", 1, Some("fw"))])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;

    let b = entries(&table)
        .await
        .into_iter()
        .find(|e| e.file_path() == path("b"))
        .unwrap();
    assert_eq!(b.status(), ManifestStatus::Existing);
    assert_eq!(b.snapshot_id(), Some(first_snapshot.snapshot_id()));
    assert_eq!(b.sequence_number(), Some(first_snapshot.sequence_number()));
    assert_eq!(
        b.file_sequence_number(),
        Some(first_snapshot.sequence_number())
    );
}

/// A second rewrite of an input an earlier rewrite already removed must not
/// commit: it would add a second copy of the same rows.
#[tokio::test]
async fn rewrite_of_a_removed_file_fails_before_the_catalog() {
    let (catalog, ident) = memory_table("gone").await;
    append(&catalog, &ident, &[
        ("a", 1, Some("fw")),
        ("b", 1, Some("fw")),
    ])
    .await;

    let table = catalog.load_table(&ident).await.unwrap();
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files([file(&table, "a", 1, Some("fw"))])
        .add_data_files([file(&table, "a2", 1, Some("fw"))])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;
    let location = table.metadata_location().map(str::to_string);

    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files([
            file(&table, "a", 1, Some("fw")),
            file(&table, "b", 1, Some("fw")),
        ])
        .add_data_files([file(&table, "ab", 1, Some("fw"))])
        .apply(tx)
        .unwrap();
    let err = tx.commit(&catalog).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    assert!(
        err.to_string().contains("not in the current snapshot"),
        "{err}"
    );
    assert!(err.to_string().contains(&path("a")), "{err}");

    let table = catalog.load_table(&ident).await.unwrap();
    assert_eq!(table.metadata_location().map(str::to_string), location);
    assert_eq!(live_paths(&table).await, names(&["a2", "b"]));
}

/// Deletes the manifests that list `names` from storage, so any rewrite
/// that reads one of them fails.
async fn lose_manifests_of(table: &Table, names: &[&str]) -> Vec<String> {
    let mut lost = vec![];
    for name in names {
        lost.push(manifest_of(table, name).await.manifest_path);
    }
    for path in &lost {
        table.file_io().delete(path).await.unwrap();
    }
    lost
}

/// Rewrites `remove` into one new file, with partition pruning and,
/// optionally, a data sequence range.
async fn pruned_rewrite(
    catalog: &MemoryCatalog,
    ident: &TableIdent,
    remove: &[(&str, i32, Option<&str>)],
    sequence_range: Option<(i64, i64)>,
) -> iceberg::Result<Table> {
    let table = catalog.load_table(ident).await.unwrap();
    let tx = Transaction::new(&table);
    let (_, day, product) = remove[0];
    let mut action = tx
        .rewrite_files()
        .set_partition_pruning(true)
        .delete_files(
            remove
                .iter()
                .map(|(name, day, product)| file(&table, name, *day, *product)),
        )
        .add_data_files([file(&table, &format!("{}-out", remove[0].0), day, product)]);
    if let Some((oldest, newest)) = sequence_range {
        action = action.set_removed_sequence_range(oldest, newest);
    }
    let tx = action.apply(tx).unwrap();
    tx.commit(catalog).await
}

#[tokio::test]
async fn partition_pruning_skips_other_days() {
    let (catalog, ident) = memory_table("prune-days").await;
    append(&catalog, &ident, &[("d1", 1, Some("fw"))]).await;
    append(&catalog, &ident, &[("d2", 2, Some("fw"))]).await;
    append(&catalog, &ident, &[("d3", 3, Some("fw"))]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    let lost = lose_manifests_of(&table, &["d1", "d3"]).await;

    let table = pruned_rewrite(&catalog, &ident, &[("d2", 2, Some("fw"))], None)
        .await
        .unwrap();
    // The lost manifests are carried forward unread.
    let kept: Vec<String> = manifests(&table)
        .await
        .into_iter()
        .map(|m| m.manifest_path)
        .collect();
    for path in &lost {
        assert!(kept.contains(path), "{path} was not carried forward");
    }
}

#[tokio::test]
async fn partition_pruning_without_it_reads_every_manifest() {
    let (catalog, ident) = memory_table("prune-off").await;
    append(&catalog, &ident, &[("d1", 1, Some("fw"))]).await;
    append(&catalog, &ident, &[("d2", 2, Some("fw"))]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    lose_manifests_of(&table, &["d1"]).await;

    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files([file(&table, "d2", 2, Some("fw"))])
        .add_data_files([file(&table, "d2-out", 2, Some("fw"))])
        .apply(tx)
        .unwrap();
    assert!(tx.commit(&catalog).await.is_err());
}

/// A manifest whose `product` values are all null cannot hold a removed file
/// with a product, and one without nulls cannot hold a removed null.
#[tokio::test]
async fn partition_pruning_uses_null_counts() {
    let (catalog, ident) = memory_table("prune-null").await;
    append(&catalog, &ident, &[("null", 5, None)]).await;
    append(&catalog, &ident, &[("fw", 5, Some("fw"))]).await;

    let table = catalog.load_table(&ident).await.unwrap();
    lose_manifests_of(&table, &["fw"]).await;
    pruned_rewrite(&catalog, &ident, &[("null", 5, None)], None)
        .await
        .unwrap();

    let (catalog, ident) = memory_table("prune-null-2").await;
    append(&catalog, &ident, &[("null", 5, None)]).await;
    append(&catalog, &ident, &[("fw", 5, Some("fw"))]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    lose_manifests_of(&table, &["null"]).await;
    pruned_rewrite(&catalog, &ident, &[("fw", 5, Some("fw"))], None)
        .await
        .unwrap();
}

/// A manifest holding both null and non-null values may hold either, so it
/// must be read: losing it fails the rewrite.
#[tokio::test]
async fn partition_pruning_reads_a_manifest_with_nulls_and_values() {
    let (catalog, ident) = memory_table("prune-mixed").await;
    append(&catalog, &ident, &[
        ("null", 5, None),
        ("fw", 5, Some("fw")),
    ])
    .await;
    append(&catalog, &ident, &[("other", 5, None)]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    lose_manifests_of(&table, &["fw"]).await;

    assert!(
        pruned_rewrite(&catalog, &ident, &[("other", 5, None)], None)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn sequence_range_skips_older_and_newer_manifests() {
    let (catalog, ident) = memory_table("prune-seq").await;
    append(&catalog, &ident, &[("s1", 1, Some("fw"))]).await;
    append(&catalog, &ident, &[("s2", 1, Some("fw"))]).await;
    append(&catalog, &ident, &[("s3", 1, Some("fw"))]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    let s2 = entries(&table)
        .await
        .into_iter()
        .find(|e| e.file_path() == path("s2"))
        .unwrap()
        .sequence_number()
        .unwrap();
    lose_manifests_of(&table, &["s1", "s3"]).await;

    pruned_rewrite(&catalog, &ident, &[("s2", 1, Some("fw"))], Some((s2, s2)))
        .await
        .unwrap();
}

/// Wrong hints make the commit fail; they never remove less than asked.
#[tokio::test]
async fn wrong_hints_fail_the_commit() {
    let (catalog, ident) = memory_table("prune-wrong").await;
    append(&catalog, &ident, &[("s1", 1, Some("fw"))]).await;
    append(&catalog, &ident, &[("s2", 1, Some("fw"))]).await;
    let table = catalog.load_table(&ident).await.unwrap();
    let location = table.metadata_location().map(str::to_string);
    let s1 = table
        .metadata()
        .snapshots()
        .map(|s| s.sequence_number())
        .min()
        .unwrap();

    // A sequence range that misses the file.
    let err = pruned_rewrite(&catalog, &ident, &[("s2", 1, Some("fw"))], Some((s1, s1)))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("not in the current snapshot"),
        "{err}"
    );

    // A partition that is not the file's.
    let err = pruned_rewrite(&catalog, &ident, &[("s2", 7, Some("fw"))], None)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("not in the current snapshot"),
        "{err}"
    );

    let table = catalog.load_table(&ident).await.unwrap();
    assert_eq!(table.metadata_location().map(str::to_string), location);
    assert_eq!(live_paths(&table).await, names(&["s1", "s2"]));
}

/// A rewrite's delete-only manifest belongs to that rewrite's snapshot. The
/// next rewrite must not carry it forward, or consecutive rewrites on a table
/// with no appends between them pile up dead manifests.
#[tokio::test]
async fn consecutive_rewrites_do_not_keep_old_delete_only_manifests() {
    let (catalog, ident) = memory_table("delete-only").await;
    append(&catalog, &ident, &[("f0", 1, Some("fw"))]).await;

    const ROUNDS: usize = 8;
    for i in 0..ROUNDS {
        let table = catalog.load_table(&ident).await.unwrap();
        let tx = Transaction::new(&table);
        let tx = tx
            .rewrite_files()
            .delete_files([file(&table, &format!("f{i}"), 1, Some("fw"))])
            .add_data_files([file(&table, &format!("f{}", i + 1), 1, Some("fw"))])
            .apply(tx)
            .unwrap();
        commit(&catalog, tx).await;
    }

    let table = catalog.load_table(&ident).await.unwrap();
    assert_eq!(live_paths(&table).await, names(&[&format!("f{ROUNDS}")]));
    let snapshot_id = table.metadata().current_snapshot_id().unwrap();
    let delete_only: Vec<ManifestFile> = manifests(&table)
        .await
        .into_iter()
        .filter(|m| !m.has_added_files() && !m.has_existing_files())
        .collect();
    assert_eq!(delete_only.len(), 1, "{delete_only:#?}");
    assert_eq!(delete_only[0].added_snapshot_id, snapshot_id);
}

/// Naming a removed file twice removes it once, and the snapshot summary
/// counts it once.
#[tokio::test]
async fn a_file_named_twice_is_counted_once() {
    let (catalog, ident) = memory_table("named-twice").await;
    append(&catalog, &ident, &[
        ("a", 1, Some("fw")),
        ("b", 1, Some("fw")),
    ])
    .await;

    let table = catalog.load_table(&ident).await.unwrap();
    let tx = Transaction::new(&table);
    let tx = tx
        .rewrite_files()
        .delete_files([
            file(&table, "a", 1, Some("fw")),
            file(&table, "a", 1, Some("fw")),
        ])
        .add_data_files([file(&table, "a2", 1, Some("fw"))])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;

    assert_eq!(live_paths(&table).await, names(&["a2", "b"]));
    let summary = &table
        .metadata()
        .current_snapshot()
        .unwrap()
        .summary()
        .additional_properties;
    assert_eq!(summary["deleted-data-files"], "1");
    assert_eq!(summary["deleted-records"], "10");
    assert_eq!(summary["total-data-files"], "2");
    assert_eq!(summary["total-records"], "20");
}
