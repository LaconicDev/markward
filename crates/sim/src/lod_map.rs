use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use markward_core::{Chunk, LodChunkCoord, LodColumnCoord, LodLevel};

#[derive(Debug, Clone)]
struct LodChunkEntry {
    chunk: Arc<Chunk>,
    generation: u64,
}

#[derive(Debug, Default)]
pub struct LodChunkMap {
    chunks: HashMap<LodChunkCoord, LodChunkEntry>,
    columns: HashMap<LodColumnCoord, Vec<i32>>,
    dirty: HashSet<LodChunkCoord>,
    removed: HashSet<LodChunkCoord>,
    next_generation: u64,
    chunk_counts: [usize; LodLevel::COUNT],
    column_counts: [usize; LodLevel::COUNT],
}

impl LodChunkMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    pub fn chunk_counts_by_lod(&self) -> [usize; LodLevel::COUNT] {
        self.chunk_counts
    }

    pub fn column_counts_by_lod(&self) -> [usize; LodLevel::COUNT] {
        self.column_counts
    }

    pub fn contains_column(&self, col: LodColumnCoord) -> bool {
        self.columns.contains_key(&col)
    }

    pub fn column_chunk_ys(&self, col: LodColumnCoord) -> Option<&[i32]> {
        self.columns.get(&col).map(Vec::as_slice)
    }

    pub fn column_coords(&self, level: LodLevel) -> impl Iterator<Item = LodColumnCoord> + '_ {
        self.columns
            .keys()
            .copied()
            .filter(move |col| col.level == level)
    }

    pub fn get_chunk(&self, coord: LodChunkCoord) -> Option<&Arc<Chunk>> {
        self.chunks.get(&coord).map(|entry| &entry.chunk)
    }

    pub fn snapshot_neighborhood(
        &self,
        center: LodChunkCoord,
    ) -> [[[Option<Arc<Chunk>>; 3]; 3]; 3] {
        std::array::from_fn(|ix| {
            let dx = ix as i32 - 1;
            std::array::from_fn(|iy| {
                let dy = iy as i32 - 1;
                std::array::from_fn(|iz| {
                    let dz = iz as i32 - 1;
                    let coord = LodChunkCoord::new(
                        center.level,
                        center.coord.x + dx,
                        center.coord.y + dy,
                        center.coord.z + dz,
                    );
                    self.get_chunk(coord).map(Arc::clone)
                })
            })
        })
    }

    pub fn insert_column(
        &mut self,
        col: LodColumnCoord,
        chunks: Vec<(LodChunkCoord, Chunk)>,
    ) -> Vec<i32> {
        if self.columns.contains_key(&col) {
            self.unload_column(col);
        }

        let level_idx = col.level.index();
        let mut ys = Vec::with_capacity(chunks.len());

        for (coord, chunk) in chunks {
            ys.push(coord.coord.y);
            let prev = self.chunks.insert(
                coord,
                LodChunkEntry {
                    chunk: Arc::new(chunk),
                    generation: 0,
                },
            );
            if prev.is_none() {
                self.chunk_counts[level_idx] += 1;
            }
            self.removed.remove(&coord);
            self.dirty.insert(coord);
            self.mark_neighbors_dirty(coord);
        }

        ys.sort_unstable();
        ys.dedup();
        self.columns.insert(col, ys.clone());
        self.column_counts[level_idx] += 1;
        ys
    }

    pub fn unload_column(&mut self, col: LodColumnCoord) -> Vec<LodChunkCoord> {
        let Some(ys) = self.columns.remove(&col) else {
            return Vec::new();
        };
        let level_idx = col.level.index();
        self.column_counts[level_idx] -= 1;

        let mut removed_coords = Vec::with_capacity(ys.len());
        for cy in ys {
            let coord = col.with_y(cy);
            if self.chunks.remove(&coord).is_some() {
                self.chunk_counts[level_idx] -= 1;
                self.dirty.remove(&coord);
                self.removed.insert(coord);
                removed_coords.push(coord);
            }
        }
        removed_coords
    }

    pub fn drain_dirty(&mut self) -> Vec<(LodChunkCoord, u64)> {
        let coords: Vec<LodChunkCoord> = self.dirty.drain().collect();
        let mut drained = Vec::with_capacity(coords.len());
        for coord in coords {
            if let Some(entry) = self.chunks.get_mut(&coord) {
                self.next_generation = self.next_generation.saturating_add(1);
                let generation = self.next_generation;
                entry.generation = generation;
                drained.push((coord, generation));
            }
        }
        drained
    }

    pub fn drain_removed(&mut self) -> Vec<LodChunkCoord> {
        self.removed.drain().collect()
    }

    fn mark_neighbors_dirty(&mut self, center: LodChunkCoord) {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbor = LodChunkCoord::new(
                        center.level,
                        center.coord.x + dx,
                        center.coord.y + dy,
                        center.coord.z + dz,
                    );
                    if self.chunks.contains_key(&neighbor) {
                        self.dirty.insert(neighbor);
                    }
                }
            }
        }
    }
}
