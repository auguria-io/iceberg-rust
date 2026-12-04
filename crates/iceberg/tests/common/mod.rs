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

//! Shared fixtures for the transaction tests that run against a `MemoryCatalog`.
//!
//! Every table has the same shape: an event timestamp partitioned by day and
//! a nullable `product` column partitioned by identity, so tests can exercise
//! date ranges and null partition values together.

#![allow(dead_code)]

use std::collections::HashMap;

use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalog, MemoryCatalogBuilder};
use iceberg::spec::{
    DataContentType, DataFile, DataFileBuilder, DataFileFormat, Literal, ManifestEntry,
    ManifestFile, NestedField, PrimitiveType, Schema, Struct, Transform, Type,
    UnboundPartitionSpec,
};
use iceberg::table::Table;
use iceberg::transaction::Transaction;
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation, TableIdent};

/// Creates a fresh in-memory catalog holding one empty table called `t`.
pub async fn memory_table(warehouse: &str) -> (MemoryCatalog, TableIdent) {
    let catalog = MemoryCatalogBuilder::default()
        .load(
            "test",
            HashMap::from([(
                MEMORY_CATALOG_WAREHOUSE.to_string(),
                format!("memory:///{warehouse}"),
            )]),
        )
        .await
        .unwrap();
    let namespace = NamespaceIdent::new("ns".to_string());
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();

    let schema = Schema::builder()
        .with_fields([
            NestedField::optional(1, "ts", Type::Primitive(PrimitiveType::Timestamptz)).into(),
            NestedField::optional(2, "product", Type::Primitive(PrimitiveType::String)).into(),
        ])
        .build()
        .unwrap();
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(1, "event_day", Transform::Day)
        .unwrap()
        .add_partition_field(2, "product", Transform::Identity)
        .unwrap()
        .build();
    catalog
        .create_table(
            &namespace,
            TableCreation::builder()
                .name("t".to_string())
                .schema(schema)
                .partition_spec(spec)
                .build(),
        )
        .await
        .unwrap();
    (catalog, TableIdent::new(namespace, "t".to_string()))
}

/// A data file in partition (`day`, `product`). `size` sets the file size so
/// that file statistics differ between files.
pub fn data_file(table: &Table, path: &str, day: i32, product: Option<&str>) -> DataFile {
    DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(path.to_string())
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(1_000)
        .record_count(10)
        .partition_spec_id(table.metadata().default_partition_spec_id())
        .partition(Struct::from_iter([
            Some(Literal::date(day)),
            product.map(Literal::string),
        ]))
        .build()
        .unwrap()
}

/// Commits `tx` with the catalog's ordinary optimistic commit.
pub async fn commit(catalog: &MemoryCatalog, tx: Transaction) -> Table {
    tx.commit(catalog).await.unwrap()
}

/// The manifests of the table's current snapshot.
pub async fn manifests(table: &Table) -> Vec<ManifestFile> {
    let Some(snapshot) = table.metadata().current_snapshot() else {
        return vec![];
    };
    snapshot
        .load_manifest_list(table.file_io(), table.metadata())
        .await
        .unwrap()
        .entries()
        .to_vec()
}

/// Every entry of every manifest of the current snapshot, dead ones included.
pub async fn entries(table: &Table) -> Vec<ManifestEntry> {
    let mut out = vec![];
    for manifest in manifests(table).await {
        let loaded = manifest.load_manifest(table.file_io()).await.unwrap();
        out.extend(loaded.entries().iter().map(|e| e.as_ref().clone()));
    }
    out
}

/// Paths of the live (added or existing) files of the current snapshot,
/// sorted, with repeats kept so a caller can detect a file listed twice.
pub async fn live_paths(table: &Table) -> Vec<String> {
    let mut out: Vec<String> = entries(table)
        .await
        .into_iter()
        .filter(|e| e.is_alive())
        .map(|e| e.file_path().to_string())
        .collect();
    out.sort();
    out
}
