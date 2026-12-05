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

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use futures::{StreamExt, TryStreamExt};
use uuid::Uuid;

use super::snapshot::{DefaultManifestProcess, MergeManifestProcess, SnapshotProducer};
use super::{
    MANIFEST_MERGE_ENABLED, MANIFEST_MERGE_ENABLED_DEFAULT, MANIFEST_MIN_MERGE_COUNT,
    MANIFEST_MIN_MERGE_COUNT_DEFAULT, MANIFEST_TARGET_SIZE_BYTES,
    MANIFEST_TARGET_SIZE_BYTES_DEFAULT,
};
use crate::error::Result;
use crate::spec::{
    DataContentType, DataFile, Datum, FieldSummary, Literal, ManifestContentType, ManifestEntry,
    ManifestFile, ManifestStatus, Operation, PrimitiveType,
};
use crate::table::Table;
use crate::transaction::snapshot::SnapshotProduceOperation;
use crate::transaction::{ActionCommit, TransactionAction};
use crate::utils::DEFAULT_LOAD_CONCURRENCY_LIMIT;
use crate::{Error, ErrorKind};

/// Transaction action for rewriting files.
///
/// Every removed data file must be live in the snapshot being replaced, or
/// the commit fails before it reaches the catalog. Manifests that held a
/// removed file are written again with their other live entries kept as
/// `Existing`, with their own snapshot ids and sequence numbers.
pub struct RewriteFilesAction {
    // snapshot_produce_action: SnapshotProduceAction<'a>,
    target_size_bytes: u32,
    min_count_to_merge: u32,
    merge_enabled: bool,

    // below are properties used to create SnapshotProducer when commit
    commit_uuid: Option<Uuid>,
    key_metadata: Option<Vec<u8>>,
    snapshot_properties: HashMap<String, String>,
    added_data_files: Vec<DataFile>,
    added_delete_files: Vec<DataFile>,
    removed_data_files: Vec<DataFile>,
    removed_delete_files: Vec<DataFile>,
    snapshot_id: Option<i64>,
    new_data_file_sequence_number: Option<i64>,
    target_branch: Option<String>,
    enable_delete_filter_manager: bool,
    check_file_existence: bool,
    partition_pruning: bool,
    removed_sequence_range: Option<(i64, i64)>,
}

/// Produces the snapshot of a [`RewriteFilesAction`].
#[derive(Default)]
pub(crate) struct RewriteFilesOperation {
    pruner: ManifestPruner,
    /// Entries marking the removed files deleted. `existing_manifest` finds
    /// them while it rewrites manifests and `delete_entries` hands them on, so
    /// each manifest is read once.
    deleted_entries: Mutex<Option<Vec<ManifestEntry>>>,
}

impl RewriteFilesAction {
    pub fn new() -> Self {
        Self {
            target_size_bytes: MANIFEST_TARGET_SIZE_BYTES_DEFAULT,
            min_count_to_merge: MANIFEST_MIN_MERGE_COUNT_DEFAULT,
            merge_enabled: MANIFEST_MERGE_ENABLED_DEFAULT,
            commit_uuid: None,
            key_metadata: None,
            snapshot_properties: HashMap::new(),
            added_data_files: Vec::new(),
            added_delete_files: Vec::new(),
            removed_data_files: Vec::new(),
            removed_delete_files: Vec::new(),
            snapshot_id: None,
            new_data_file_sequence_number: None,
            target_branch: None,
            enable_delete_filter_manager: false,
            check_file_existence: false,
            partition_pruning: false,
            removed_sequence_range: None,
        }
    }

    /// Add data files to the snapshot.
    pub fn add_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        for file in data_files {
            match file.content_type() {
                DataContentType::Data => self.added_data_files.push(file),
                DataContentType::PositionDeletes | DataContentType::EqualityDeletes => {
                    self.added_delete_files.push(file)
                }
            }
        }

        self
    }

    /// Add remove files to the snapshot.
    pub fn delete_files(mut self, remove_data_files: impl IntoIterator<Item = DataFile>) -> Self {
        for file in remove_data_files {
            match file.content_type() {
                DataContentType::Data => self.removed_data_files.push(file),
                DataContentType::PositionDeletes | DataContentType::EqualityDeletes => {
                    self.removed_delete_files.push(file)
                }
            }
        }

        self
    }

    pub fn set_snapshot_properties(&mut self, properties: HashMap<String, String>) -> &mut Self {
        let target_size_bytes: u32 = properties
            .get(MANIFEST_TARGET_SIZE_BYTES)
            .and_then(|s| s.parse().ok())
            .unwrap_or(MANIFEST_TARGET_SIZE_BYTES_DEFAULT);
        let min_count_to_merge: u32 = properties
            .get(MANIFEST_MIN_MERGE_COUNT)
            .and_then(|s| s.parse().ok())
            .unwrap_or(MANIFEST_MIN_MERGE_COUNT_DEFAULT);
        let merge_enabled = properties
            .get(MANIFEST_MERGE_ENABLED)
            .and_then(|s| s.parse().ok())
            .unwrap_or(MANIFEST_MERGE_ENABLED_DEFAULT);

        self.target_size_bytes = target_size_bytes;
        self.min_count_to_merge = min_count_to_merge;
        self.merge_enabled = merge_enabled;
        self.snapshot_properties = properties;

        self
    }

    /// Set commit UUID for the snapshot.
    pub fn set_commit_uuid(&mut self, commit_uuid: Uuid) -> &mut Self {
        self.commit_uuid = Some(commit_uuid);
        self
    }

    /// Enable delete filter manager for this snapshot.
    /// By default, delete filter manager is disabled.
    pub fn set_enable_delete_filter_manager(mut self, enable_delete_filter_manager: bool) -> Self {
        self.enable_delete_filter_manager = enable_delete_filter_manager;
        self
    }

    /// Set key metadata for manifest files.
    pub fn set_key_metadata(mut self, key_metadata: Vec<u8>) -> Self {
        self.key_metadata = Some(key_metadata);
        self
    }

    /// Set snapshot id
    pub fn set_snapshot_id(mut self, snapshot_id: i64) -> Self {
        self.snapshot_id = Some(snapshot_id);
        self
    }

    pub fn set_target_branch(mut self, target_branch: String) -> Self {
        self.target_branch = Some(target_branch);
        self
    }

    // If the compaction should use the sequence number of the snapshot at compaction start time for
    // new data files, instead of using the sequence number of the newly produced snapshot.
    // This avoids commit conflicts with updates that add newer equality deletes at a higher sequence number.
    pub fn set_new_data_file_sequence_number(mut self, seq: i64) -> Self {
        self.new_data_file_sequence_number = Some(seq);
        self
    }

    /// Also check, in a separate pass over every manifest, that no added file
    /// is already live. The rewrite itself always checks that every removed
    /// data file is live.
    pub fn set_check_file_existence(mut self, check: bool) -> Self {
        self.check_file_existence = check;
        self
    }

    /// Skip manifests whose partition summaries show they cannot hold any of
    /// the removed files, instead of reading every manifest of the snapshot.
    ///
    /// The ranges come from the partition values and spec ids of the files
    /// given to [`Self::delete_files`], so those must be the files as the
    /// table lists them. A file given with the wrong partition is not found,
    /// and the commit fails before it reaches the catalog.
    pub fn set_partition_pruning(mut self, enabled: bool) -> Self {
        self.partition_pruning = enabled;
        self
    }

    /// Skip manifests that cannot hold a removed file because of when they
    /// were written: a manifest added before the oldest removed file existed,
    /// or whose live entries are all newer than the newest removed file.
    ///
    /// `oldest` and `newest` bound the data sequence numbers of the removed
    /// files, as the plan that chose them read them from the manifests. A
    /// range that misses a removed file makes the commit fail before it
    /// reaches the catalog.
    pub fn set_removed_sequence_range(mut self, oldest: i64, newest: i64) -> Self {
        self.removed_sequence_range = Some((oldest, newest));
        self
    }
}

impl RewriteFilesOperation {
    fn take_deleted_entries(&self) -> Result<Option<Vec<ManifestEntry>>> {
        let mut slot = self.deleted_entries.lock().map_err(|_| {
            Error::new(
                ErrorKind::Unexpected,
                "Rewrite deleted entries lock poisoned",
            )
        })?;
        Ok(slot.take())
    }

    fn put_deleted_entries(&self, entries: Vec<ManifestEntry>) -> Result<()> {
        let mut slot = self.deleted_entries.lock().map_err(|_| {
            Error::new(
                ErrorKind::Unexpected,
                "Rewrite deleted entries lock poisoned",
            )
        })?;
        *slot = Some(entries);
        Ok(())
    }
}

/// The entry that marks `live` deleted, keeping its snapshot id and sequence
/// numbers.
fn deleted_entry(live: &ManifestEntry) -> Result<ManifestEntry> {
    let missing = |what: &str| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Manifest entry for {} has no {what}", live.file_path()),
        )
    };
    Ok(ManifestEntry::builder()
        .status(ManifestStatus::Deleted)
        .snapshot_id(live.snapshot_id().ok_or_else(|| missing("snapshot id"))?)
        .sequence_number(
            live.sequence_number()
                .ok_or_else(|| missing("sequence number"))?,
        )
        .file_sequence_number(
            live.file_sequence_number()
                .ok_or_else(|| missing("file sequence number"))?,
        )
        .data_file(live.data_file().clone())
        .build())
}

fn not_in_snapshot<'a>(paths: impl IntoIterator<Item = &'a String>) -> Error {
    let mut paths: Vec<&str> = paths.into_iter().map(String::as_str).collect();
    paths.sort_unstable();
    Error::new(
        ErrorKind::DataInvalid,
        format!(
            "Cannot delete files that are not in the current snapshot, files: {}",
            paths.join(", ")
        ),
    )
}

impl SnapshotProduceOperation for RewriteFilesOperation {
    fn operation(&self) -> Operation {
        Operation::Replace
    }

    async fn delete_entries(
        &self,
        _snapshot_produce: &SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestEntry>> {
        self.take_deleted_entries()?.ok_or_else(|| {
            Error::new(
                ErrorKind::Unexpected,
                "Rewrite delete entries requested before its manifests were read",
            )
        })
    }

    /// Carries every manifest of the snapshot that has live entries forward,
    /// except that one holding a live removed file is written again with its
    /// other live entries as `Existing`. Dead entries of a touched manifest are dropped: carrying
    /// them would list a removed file again, and a later rewrite of the same
    /// manifest would bring it back to life.
    async fn existing_manifest(
        &self,
        snapshot_produce: &mut SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestFile>> {
        let removed_data = snapshot_produce.removed_data_file_paths.clone();
        let removed_deletes = snapshot_produce.removed_delete_file_paths.clone();
        let is_removed = |entry: &ManifestEntry| {
            entry.is_alive()
                && match entry.content_type() {
                    DataContentType::Data => removed_data.contains(entry.file_path()),
                    DataContentType::PositionDeletes | DataContentType::EqualityDeletes => {
                        removed_deletes.contains(entry.file_path())
                    }
                }
        };

        let Some(snapshot) = snapshot_produce
            .table
            .metadata()
            .snapshot_for_ref(snapshot_produce.target_branch())
        else {
            if !removed_data.is_empty() {
                return Err(not_in_snapshot(&removed_data));
            }
            self.put_deleted_entries(vec![])?;
            return Ok(vec![]);
        };

        let file_io = snapshot_produce.table.file_io().clone();
        let manifest_list = snapshot
            .load_manifest_list(&file_io, snapshot_produce.table.metadata())
            .await?;

        // Drop manifests with no live entries: a delete-only manifest belongs
        // to the snapshot that wrote it, as in the append path. Read the
        // manifests that may hold a removed file, a bounded number at a time
        // and in list order; carry the others forward unread.
        let live_manifests: Vec<ManifestFile> = manifest_list
            .entries()
            .iter()
            .filter(|m| m.has_added_files() || m.has_existing_files())
            .cloned()
            .collect();
        let mut manifests = futures::stream::iter(live_manifests)
            .map(|manifest_file| {
                let file_io = file_io.clone();
                let may_hold = self.pruner.may_hold(&manifest_file);
                async move {
                    let manifest = if may_hold {
                        Some(manifest_file.load_manifest(&file_io).await?)
                    } else {
                        None
                    };
                    Ok::<_, Error>((manifest_file, manifest))
                }
            })
            .buffered(DEFAULT_LOAD_CONCURRENCY_LIMIT);

        let mut existing_files = Vec::new();
        let mut deleted_entries = Vec::new();
        let mut found_data = HashSet::new();

        while let Some((manifest_file, manifest)) = manifests.try_next().await? {
            let Some(manifest) = manifest else {
                existing_files.push(manifest_file);
                continue;
            };

            let (removed, kept): (Vec<_>, Vec<_>) = manifest
                .entries()
                .iter()
                .filter(|entry| entry.is_alive())
                .partition(|entry| is_removed(entry));
            if removed.is_empty() {
                existing_files.push(manifest_file);
                continue;
            }

            for entry in removed {
                if entry.content_type() == DataContentType::Data {
                    found_data.insert(entry.file_path().to_string());
                }
                deleted_entries.push(deleted_entry(entry)?);
            }

            if !kept.is_empty() {
                let mut writer = snapshot_produce
                    .new_manifest_writer(manifest_file.content, manifest_file.partition_spec_id)?;
                for entry in kept {
                    writer.add_existing_entry(entry.as_ref().clone())?;
                }
                existing_files.push(writer.write_manifest_file().await?);
            }
        }

        if found_data.len() != removed_data.len() {
            return Err(not_in_snapshot(removed_data.difference(&found_data)));
        }
        self.put_deleted_entries(deleted_entries)?;
        Ok(existing_files)
    }
}

/// Per manifest content and partition spec: the ranges of the removed files'
/// partition values, or `None` where they cannot be compared.
type PartitionRanges = HashMap<(ManifestContentType, i32), Option<Vec<FieldRange>>>;

/// Decides from the manifest list alone whether a manifest may hold one of
/// the removed files. It only ever answers "no" when that is certain from the
/// manifest's sequence numbers or partition summaries.
#[derive(Default)]
struct ManifestPruner {
    /// Oldest and newest data sequence number of the removed files.
    sequence_range: Option<(i64, i64)>,
    /// Set when partition pruning is on.
    partitions: Option<PartitionRanges>,
}

impl ManifestPruner {
    fn new<'a>(
        table: &Table,
        removed: impl IntoIterator<Item = &'a DataFile>,
        partition_pruning: bool,
        sequence_range: Option<(i64, i64)>,
    ) -> Self {
        let partitions = partition_pruning.then(|| {
            let mut ranges = PartitionRanges::new();
            for file in removed {
                let content = match file.content_type() {
                    DataContentType::Data => ManifestContentType::Data,
                    DataContentType::PositionDeletes | DataContentType::EqualityDeletes => {
                        ManifestContentType::Deletes
                    }
                };
                let spec_id = file.partition_spec_id();
                let slot = ranges
                    .entry((content, spec_id))
                    .or_insert_with(|| FieldRange::for_spec(table, spec_id));
                let fits = slot
                    .as_ref()
                    .is_some_and(|fields| fields.len() == file.partition().fields().len());
                match slot {
                    Some(fields) if fits => {
                        for (field, value) in fields.iter_mut().zip(file.partition().iter()) {
                            field.add(value);
                        }
                    }
                    _ => *slot = None,
                }
            }
            ranges
        });
        Self {
            sequence_range,
            partitions,
        }
    }

    fn may_hold(&self, manifest: &ManifestFile) -> bool {
        if let Some((oldest, newest)) = self.sequence_range {
            // A manifest never changes: one added before the oldest removed
            // file existed cannot list it, and every live entry of one whose
            // smallest data sequence number is above the newest is newer
            // than all of them.
            if manifest.sequence_number < oldest || manifest.min_sequence_number > newest {
                return false;
            }
        }
        let Some(partitions) = &self.partitions else {
            return true;
        };
        // Every entry of a manifest has the manifest's content and spec.
        let Some(ranges) = partitions.get(&(manifest.content, manifest.partition_spec_id)) else {
            return false;
        };
        let (Some(ranges), Some(summaries)) = (ranges, &manifest.partitions) else {
            return true;
        };
        ranges.len() != summaries.len()
            || ranges
                .iter()
                .zip(summaries)
                .all(|(range, summary)| range.may_overlap(summary))
    }
}

/// The values of one partition field over the removed files.
struct FieldRange {
    /// `None` when the values cannot be ordered: a non-primitive field, a
    /// float field (NaN), or a value of the wrong type.
    field_type: Option<PrimitiveType>,
    has_null: bool,
    bounds: Option<(Datum, Datum)>,
}

impl FieldRange {
    fn for_spec(table: &Table, spec_id: i32) -> Option<Vec<Self>> {
        let metadata = table.metadata();
        let partition_type = metadata
            .partition_spec_by_id(spec_id)?
            .partition_type(metadata.current_schema())
            .ok()?;
        Some(
            partition_type
                .fields()
                .iter()
                .map(|field| FieldRange {
                    field_type: field
                        .field_type
                        .as_primitive_type()
                        .filter(|t| !matches!(t, PrimitiveType::Float | PrimitiveType::Double))
                        .cloned(),
                    has_null: false,
                    bounds: None,
                })
                .collect(),
        )
    }

    fn add(&mut self, value: Option<&Literal>) {
        let Some(field_type) = &self.field_type else {
            return;
        };
        let value = match value {
            None => {
                self.has_null = true;
                return;
            }
            Some(Literal::Primitive(literal)) => Datum::new(field_type.clone(), literal.clone()),
            Some(_) => {
                self.field_type = None;
                return;
            }
        };
        let bounds = match self.bounds.take() {
            None => Some((value.clone(), value)),
            Some((lower, upper)) => match (value.partial_cmp(&lower), value.partial_cmp(&upper)) {
                (Some(below), Some(above)) => Some((
                    if below == Ordering::Less {
                        value.clone()
                    } else {
                        lower
                    },
                    if above == Ordering::Greater {
                        value
                    } else {
                        upper
                    },
                )),
                _ => None,
            },
        };
        match bounds {
            Some(bounds) => self.bounds = Some(bounds),
            None => self.field_type = None,
        }
    }

    /// Whether a manifest with this field summary may hold a removed value.
    fn may_overlap(&self, summary: &FieldSummary) -> bool {
        let Some(field_type) = &self.field_type else {
            return true;
        };
        if self.has_null && summary.contains_null {
            return true;
        }
        let Some((lower, upper)) = &self.bounds else {
            // Only nulls were removed, and the manifest holds none.
            return false;
        };
        let decode =
            |bytes: &serde_bytes::ByteBuf| Datum::try_from_bytes(bytes, field_type.clone());
        match (&summary.lower_bound, &summary.upper_bound) {
            (Some(min), Some(max)) => match (decode(min), decode(max)) {
                (Ok(min), Ok(max)) => {
                    upper.partial_cmp(&min) != Some(Ordering::Less)
                        && lower.partial_cmp(&max) != Some(Ordering::Greater)
                }
                _ => true,
            },
            // No bounds with nulls present: every value in the manifest is null.
            (None, None) => !summary.contains_null,
            _ => true,
        }
    }
}

/// `files` with each path once, in first-seen order.
fn distinct_by_path(files: &[DataFile]) -> Vec<DataFile> {
    let mut seen = HashSet::new();
    files
        .iter()
        .filter(|file| seen.insert(file.file_path()))
        .cloned()
        .collect()
}

#[async_trait::async_trait]
impl TransactionAction for RewriteFilesAction {
    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        let mut snapshot_producer = SnapshotProducer::new(
            table,
            self.commit_uuid.unwrap_or_else(Uuid::now_v7),
            self.key_metadata.clone(),
            self.snapshot_id,
            self.snapshot_properties.clone(),
            self.added_data_files.clone(),
            self.added_delete_files.clone(),
            // The summary counts removed files and records from these lists,
            // so a file named twice must count once.
            distinct_by_path(&self.removed_data_files),
            distinct_by_path(&self.removed_delete_files),
        );

        if let Some(seq) = self.new_data_file_sequence_number {
            snapshot_producer.set_new_data_file_sequence_number(seq);
        }

        if let Some(branch) = &self.target_branch {
            snapshot_producer.set_target_branch(branch.clone());
        }

        if self.enable_delete_filter_manager {
            snapshot_producer.enable_delete_filter_manager();
        }

        if self.check_file_existence {
            snapshot_producer.validate_data_file_changes().await?;
        }

        let operation = RewriteFilesOperation {
            pruner: ManifestPruner::new(
                table,
                self.removed_data_files
                    .iter()
                    .chain(&self.removed_delete_files),
                self.partition_pruning,
                self.removed_sequence_range,
            ),
            deleted_entries: Mutex::default(),
        };

        if self.merge_enabled {
            let process =
                MergeManifestProcess::new(self.target_size_bytes, self.min_count_to_merge);
            snapshot_producer.commit(operation, process).await
        } else {
            snapshot_producer
                .commit(operation, DefaultManifestProcess)
                .await
        }
    }
}

impl Default for RewriteFilesAction {
    fn default() -> Self {
        Self::new()
    }
}
