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

//! `MergeAppendAction::set_check_duplicate`, the same switch the fast append has.

mod common;

use common::{commit, data_file, live_paths, manifests, memory_table};
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::{Catalog, ErrorKind};

#[tokio::test]
async fn merge_append_rejects_a_live_file_by_default() {
    let (catalog, ident) = memory_table("dup-default").await;
    let table = catalog.load_table(&ident).await.unwrap();
    let file = data_file(&table, "memory:///d/a.parquet", 20_000, Some("fw"));

    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .add_data_files([file.clone()])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;

    let tx = Transaction::new(&table);
    let tx = tx.merge_append().add_data_files([file]).apply(tx).unwrap();
    let err = tx.commit(&catalog).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    assert!(err.to_string().contains("already referenced"), "{err}");
}

/// With the check off the append does not open any existing manifest: it
/// still commits after the only existing manifest has been deleted from
/// storage, while the default append fails reading it.
#[tokio::test]
async fn merge_append_without_check_reads_no_manifest() {
    let (catalog, ident) = memory_table("dup-off").await;
    let table = catalog.load_table(&ident).await.unwrap();
    let a = data_file(&table, "memory:///d/a.parquet", 20_000, Some("fw"));
    let tx = Transaction::new(&table);
    let tx = tx.merge_append().add_data_files([a]).apply(tx).unwrap();
    let table = commit(&catalog, tx).await;

    let existing = manifests(&table).await;
    assert_eq!(existing.len(), 1);
    table
        .file_io()
        .delete(&existing[0].manifest_path)
        .await
        .unwrap();

    let b = data_file(&table, "memory:///d/b.parquet", 20_000, Some("fw"));
    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .set_merge_enabled(false)
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap();
    assert!(
        tx.commit(&catalog).await.is_err(),
        "the default check must read the deleted manifest and fail"
    );

    let table = catalog.load_table(&ident).await.unwrap();
    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .set_merge_enabled(false)
        .set_check_duplicate(false)
        .add_data_files([b])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;
    let snapshot = table.metadata().current_snapshot().unwrap();
    assert_eq!(
        snapshot.summary().additional_properties["total-data-files"],
        "2"
    );
}

/// Turning the check off is the caller's promise; the action does not second
/// guess it. A repeated path is then listed twice, exactly as with the fast
/// append's switch.
#[tokio::test]
async fn merge_append_without_check_trusts_the_caller() {
    let (catalog, ident) = memory_table("dup-trust").await;
    let table = catalog.load_table(&ident).await.unwrap();
    let a = data_file(&table, "memory:///d/a.parquet", 20_000, Some("fw"));
    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .add_data_files([a.clone()])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;

    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .set_check_duplicate(false)
        .add_data_files([a])
        .apply(tx)
        .unwrap();
    let table = commit(&catalog, tx).await;
    assert_eq!(live_paths(&table).await, vec![
        "memory:///d/a.parquet".to_string(),
        "memory:///d/a.parquet".to_string()
    ]);
}

/// The check compares added files with the table, not with each other, so
/// adding one path twice in one action is the caller's mistake. Debug builds
/// catch it.
#[cfg(debug_assertions)]
#[tokio::test]
#[should_panic(expected = "adds the same path more than once")]
async fn merge_append_asserts_unique_paths_in_debug_builds() {
    let (catalog, ident) = memory_table("dup-in-call").await;
    let table = catalog.load_table(&ident).await.unwrap();
    let a = data_file(&table, "memory:///d/a.parquet", 20_000, Some("fw"));
    let tx = Transaction::new(&table);
    let tx = tx
        .merge_append()
        .add_data_files([a.clone(), a])
        .apply(tx)
        .unwrap();
    let _ = tx.commit(&catalog).await;
}
