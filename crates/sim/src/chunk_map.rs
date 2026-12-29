use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use markward_core::{Chunk, ChunkCoord, Face, VoxelCoord, VoxelId, VoxelRegistry};

#[derive(Debug, Clone)]
struct ChunkEntry {
    chunk: Arc<Chunk>,
    generation: u64,
}

#[derive(Debug, Default)]
pub struct ChunkMap {
    chunks: HashMap<ChunkCoord, ChunkEntry>,
    dirty: HashSet<ChunkCoord>,
    removed: HashSet<ChunkCoord>,
    next_generation: u64,
}

impl ChunkMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn contains_chunk(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }

    pub fn get_chunk(&self, coord: ChunkCoord) -> Option<&Arc<Chunk>> {
        self.chunks.get(&coord).map(|entry| &entry.chunk)
    }

    pub fn chunk_coords(&self) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.chunks.keys().copied()
    }

    pub fn get_voxel(&self, coord: VoxelCoord) -> VoxelId {
        let (chunk_coord, local) = coord.to_chunk_and_local();
        let Some(entry) = self.chunks.get(&chunk_coord) else {
            return VoxelId::AIR;
        };
        entry.chunk.get_voxel(local)
    }

    pub fn get_neighbor_voxel(&self, coord: VoxelCoord, face: Face) -> VoxelId {
        self.get_voxel(coord.offset(face))
    }

    pub fn is_solid(&self, coord: VoxelCoord, registry: &VoxelRegistry) -> bool {
        registry.is_solid(self.get_voxel(coord))
    }

    pub fn has_fluid(&self, coord: VoxelCoord) -> bool {
        let (chunk_coord, local) = coord.to_chunk_and_local();
        let Some(entry) = self.chunks.get(&chunk_coord) else {
            return false;
        };
        entry.chunk.has_fluid(local)
    }

    pub fn snapshot_neighborhood(&self, center: ChunkCoord) -> [[[Option<Arc<Chunk>>; 3]; 3]; 3] {
        std::array::from_fn(|ix| {
            let dx = ix as i32 - 1;
            std::array::from_fn(|iy| {
                let dy = iy as i32 - 1;
                std::array::from_fn(|iz| {
                    let dz = iz as i32 - 1;
                    let coord = ChunkCoord::new(center.0.x + dx, center.0.y + dy, center.0.z + dz);
                    self.get_chunk(coord).map(Arc::clone)
                })
            })
        })
    }

    pub fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Chunk) {
        self.chunks.insert(
            coord,
            ChunkEntry {
                chunk: Arc::new(chunk),
                generation: 0,
            },
        );
        self.removed.remove(&coord);
        self.dirty.insert(coord);
        self.mark_neighbors_dirty(coord);
    }

    pub fn insert_chunk_bulk(&mut self, coord: ChunkCoord, chunk: Chunk) {
        self.chunks.insert(
            coord,
            ChunkEntry {
                chunk: Arc::new(chunk),
                generation: 0,
            },
        );
        self.removed.remove(&coord);
    }

    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<Chunk>> {
        let entry = self.chunks.remove(&coord)?;
        self.dirty.remove(&coord);
        self.removed.insert(coord);
        self.mark_neighbors_dirty(coord);
        Some(entry.chunk)
    }

    pub fn unload_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<Chunk>> {
        let entry = self.chunks.remove(&coord)?;
        self.dirty.remove(&coord);
        self.removed.insert(coord);
        Some(entry.chunk)
    }

    pub fn set_voxel(&mut self, coord: VoxelCoord, id: VoxelId) {
        let (chunk_coord, local) = coord.to_chunk_and_local();
        if let Entry::Vacant(vacant) = self.chunks.entry(chunk_coord) {
            if id == VoxelId::AIR {
                return;
            }
            vacant.insert(ChunkEntry {
                chunk: Arc::new(Chunk::new_empty()),
                generation: 0,
            });
            self.removed.remove(&chunk_coord);
        }

        let Some(entry) = self.chunks.get_mut(&chunk_coord) else {
            return;
        };
        if entry.chunk.get_voxel(local) == id {
            return;
        }
        Arc::make_mut(&mut entry.chunk).set_voxel(local, id);
        self.dirty.insert(chunk_coord);

        for &dx in axis_neighbor_offsets(local.x) {
            for &dy in axis_neighbor_offsets(local.y) {
                for &dz in axis_neighbor_offsets(local.z) {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbor = ChunkCoord::new(
                        chunk_coord.0.x + dx,
                        chunk_coord.0.y + dy,
                        chunk_coord.0.z + dz,
                    );
                    if self.chunks.contains_key(&neighbor) {
                        self.dirty.insert(neighbor);
                    }
                }
            }
        }
    }

    pub fn mark_dirty(&mut self, coord: ChunkCoord) {
        if self.chunks.contains_key(&coord) {
            self.dirty.insert(coord);
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty.extend(self.chunks.keys().copied());
    }

    pub fn compact_all(&mut self) {
        for entry in self.chunks.values_mut() {
            Arc::make_mut(&mut entry.chunk).compact();
        }
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    pub fn removed_count(&self) -> usize {
        self.removed.len()
    }

    pub fn has_pending_mesh_updates(&self) -> bool {
        !self.dirty.is_empty() || !self.removed.is_empty()
    }

    pub fn drain_dirty(&mut self) -> Vec<(ChunkCoord, u64)> {
        let coords: Vec<ChunkCoord> = self.dirty.drain().collect();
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

    pub fn drain_removed(&mut self) -> Vec<ChunkCoord> {
        self.removed.drain().collect()
    }

    fn mark_neighbors_dirty(&mut self, center: ChunkCoord) {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbor =
                        ChunkCoord::new(center.0.x + dx, center.0.y + dy, center.0.z + dz);
                    if self.chunks.contains_key(&neighbor) {
                        self.dirty.insert(neighbor);
                    }
                }
            }
        }
    }
}

const fn axis_neighbor_offsets(local: u8) -> &'static [i32] {
    match local {
        0 => &[-1, 0],
        31 => &[0, 1],
        _ => &[0],
    }
}
