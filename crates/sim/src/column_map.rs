use std::collections::HashMap;
use std::sync::Arc;

use markward_core::ColumnCoord;
use markward_worldgen::ColumnMeta;

#[derive(Debug, Clone)]
pub struct ColumnEntry {
    pub meta: Arc<ColumnMeta>,
    loaded_chunk_ys: Vec<i32>,
}

impl ColumnEntry {
    pub fn new(meta: Arc<ColumnMeta>, mut loaded_chunk_ys: Vec<i32>) -> Self {
        loaded_chunk_ys.sort_unstable();
        loaded_chunk_ys.dedup();
        Self {
            meta,
            loaded_chunk_ys,
        }
    }

    pub fn meta(&self) -> &ColumnMeta {
        &self.meta
    }

    pub fn loaded_chunk_ys(&self) -> &[i32] {
        &self.loaded_chunk_ys
    }
}

#[derive(Debug, Default)]
pub struct ColumnMap {
    columns: HashMap<ColumnCoord, ColumnEntry>,
}

impl ColumnMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    pub fn contains(&self, coord: ColumnCoord) -> bool {
        self.columns.contains_key(&coord)
    }

    pub fn get(&self, coord: ColumnCoord) -> Option<&ColumnEntry> {
        self.columns.get(&coord)
    }

    pub fn coords(&self) -> impl Iterator<Item = ColumnCoord> + '_ {
        self.columns.keys().copied()
    }

    pub fn insert(&mut self, coord: ColumnCoord, entry: ColumnEntry) -> Option<ColumnEntry> {
        self.columns.insert(coord, entry)
    }

    pub fn remove(&mut self, coord: ColumnCoord) -> Option<ColumnEntry> {
        self.columns.remove(&coord)
    }
}
