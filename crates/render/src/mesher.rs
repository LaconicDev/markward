use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender};
use markward_core::{
    CHUNK_SIZE, CHUNK_SIZE_I32, Chunk, ChunkStorage, Face, LocalVoxelCoord, LodChunkCoord,
    LodLevel, RenderKind, TextureLayer, VoxelId, VoxelRegistry,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::vertex::PackedVoxelFace;

const PAD_SIZE: usize = CHUNK_SIZE + 2;
const PAD_VOLUME: usize = PAD_SIZE * PAD_SIZE * PAD_SIZE;

#[derive(Debug, Clone)]
pub struct ChunkNeighborhood {
    chunks: [[[Option<Arc<Chunk>>; 3]; 3]; 3],
}

impl ChunkNeighborhood {
    pub fn new(chunks: [[[Option<Arc<Chunk>>; 3]; 3]; 3]) -> Self {
        Self { chunks }
    }

    pub fn single(center: Arc<Chunk>) -> Self {
        let mut chunks: [[[Option<Arc<Chunk>>; 3]; 3]; 3] = Default::default();
        chunks[1][1][1] = Some(center);
        Self { chunks }
    }

    pub fn center(&self) -> Option<&Arc<Chunk>> {
        self.chunks[1][1][1].as_ref()
    }

    fn sample(&self, px: usize, py: usize, pz: usize) -> VoxelId {
        let (cx, lx) = split_padded(px);
        let (cy, ly) = split_padded(py);
        let (cz, lz) = split_padded(pz);
        let Some(chunk) = self.chunks[cx][cy][cz].as_ref() else {
            return VoxelId::AIR;
        };
        chunk.get_voxel(LocalVoxelCoord::new_unchecked(lx, ly, lz))
    }

    fn sample_fluid(&self, px: usize, py: usize, pz: usize) -> bool {
        let (cx, lx) = split_padded(px);
        let (cy, ly) = split_padded(py);
        let (cz, lz) = split_padded(pz);
        let Some(chunk) = self.chunks[cx][cy][cz].as_ref() else {
            return false;
        };
        chunk.has_fluid(LocalVoxelCoord::new_unchecked(lx, ly, lz))
    }
}

const fn split_padded(p: usize) -> (usize, u8) {
    if p == 0 {
        (0, 31)
    } else if p <= CHUNK_SIZE {
        (1, (p - 1) as u8)
    } else {
        (2, 0)
    }
}

#[derive(Debug, Clone)]
pub struct MeshBucketData {
    pub faces: Vec<PackedVoxelFace>,
    pub dir_ranges: [Range<u32>; 6],
}

impl Default for MeshBucketData {
    fn default() -> Self {
        Self {
            faces: Vec::new(),
            dir_ranges: std::array::from_fn(|_| 0..0),
        }
    }
}

impl MeshBucketData {
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    pub fn from_directional(dir_faces: [Vec<PackedVoxelFace>; 6]) -> Self {
        let total_len = dir_faces.iter().map(Vec::len).sum();
        let mut faces = Vec::with_capacity(total_len);
        let mut dir_ranges = std::array::from_fn(|_| 0..0);
        for (dir_idx, mut dir_vec) in dir_faces.into_iter().enumerate() {
            let start = faces.len() as u32;
            faces.append(&mut dir_vec);
            let end = faces.len() as u32;
            dir_ranges[dir_idx] = start..end;
        }
        Self { faces, dir_ranges }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ChunkMeshData {
    pub opaque: MeshBucketData,
    pub cutout: MeshBucketData,
    pub transparent: MeshBucketData,
}

impl ChunkMeshData {
    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.cutout.is_empty() && self.transparent.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct MeshedChunk {
    pub coord: LodChunkCoord,
    pub generation: u64,
    pub data: ChunkMeshData,
}

struct PaddedGrid {
    voxels: Vec<VoxelId>,
    opaque: Vec<bool>,
    axis_x: [[u64; PAD_SIZE]; PAD_SIZE],
    axis_y: [[u64; PAD_SIZE]; PAD_SIZE],
    axis_z: [[u64; PAD_SIZE]; PAD_SIZE],
}

impl PaddedGrid {
    fn from_neighborhood(neighborhood: &ChunkNeighborhood, registry: &VoxelRegistry) -> Self {
        let mut voxels = vec![VoxelId::AIR; PAD_VOLUME];
        let mut opaque = vec![false; PAD_VOLUME];
        let mut axis_x = [[0u64; PAD_SIZE]; PAD_SIZE];
        let mut axis_y = [[0u64; PAD_SIZE]; PAD_SIZE];
        let mut axis_z = [[0u64; PAD_SIZE]; PAD_SIZE];

        for py in 0..PAD_SIZE {
            for pz in 0..PAD_SIZE {
                for px in 0..PAD_SIZE {
                    let id = neighborhood.sample(px, py, pz);
                    let idx = pad_idx(px, py, pz);
                    voxels[idx] = id;
                    if registry.render_kind(id) == RenderKind::Opaque {
                        opaque[idx] = true;
                        axis_x[py][pz] |= 1u64 << px;
                        axis_y[pz][px] |= 1u64 << py;
                        axis_z[px][py] |= 1u64 << pz;
                    }
                }
            }
        }

        Self {
            voxels,
            opaque,
            axis_x,
            axis_y,
            axis_z,
        }
    }

    fn voxel_at(&self, px: usize, py: usize, pz: usize) -> VoxelId {
        self.voxels[pad_idx(px, py, pz)]
    }

    fn is_opaque_at(&self, px: usize, py: usize, pz: usize) -> bool {
        self.opaque[pad_idx(px, py, pz)]
    }
}

const fn pad_idx(px: usize, py: usize, pz: usize) -> usize {
    (py * PAD_SIZE + pz) * PAD_SIZE + px
}

const fn corner_ao(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u8 + side2 as u8 + corner as u8)
    }
}

fn pad_coords_for_plane(face: Face, plane: usize, pu: usize, pv: usize) -> (usize, usize, usize) {
    match face {
        Face::PosX | Face::NegX => (plane, pu, pv),
        Face::PosY | Face::NegY => (pv, plane, pu),
        Face::PosZ | Face::NegZ => (pu, pv, plane),
    }
}

fn compute_face_ao(
    grid: &PaddedGrid,
    face: Face,
    neighbor_plane: usize,
    su: usize,
    sv: usize,
) -> u8 {
    let pu = su + 1;
    let pv = sv + 1;

    let (u, v) = match face {
        Face::PosX | Face::PosY | Face::PosZ => (pu, pv),
        Face::NegX | Face::NegY | Face::NegZ => (pv, pu),
    };

    let sample = |du: isize, dv: isize| -> bool {
        let cu = (u as isize + du) as usize;
        let cv = (v as isize + dv) as usize;
        let (px, py, pz) = pad_coords_for_plane(face, neighbor_plane, cu, cv);
        grid.is_opaque_at(px, py, pz)
    };

    let s_neg_u = sample(-1, 0);
    let s_pos_u = sample(1, 0);
    let s_neg_v = sample(0, -1);
    let s_pos_v = sample(0, 1);

    let c0 = sample(-1, -1);
    let c1 = sample(1, -1);
    let c2 = sample(1, 1);
    let c3 = sample(-1, 1);

    let (ao0, ao1, ao2, ao3) = match face {
        Face::PosX | Face::PosY | Face::PosZ => (
            corner_ao(s_neg_u, s_neg_v, c0),
            corner_ao(s_pos_u, s_neg_v, c1),
            corner_ao(s_pos_u, s_pos_v, c2),
            corner_ao(s_neg_u, s_pos_v, c3),
        ),
        Face::NegX | Face::NegY | Face::NegZ => (
            corner_ao(s_neg_v, s_neg_u, c0),
            corner_ao(s_pos_v, s_neg_u, c3),
            corner_ao(s_pos_v, s_pos_u, c2),
            corner_ao(s_neg_v, s_pos_u, c1),
        ),
    };

    ao0 | (ao1 << 2) | (ao2 << 4) | (ao3 << 6)
}

const fn needs_diag_flip(ao_packed: u8) -> bool {
    let ao0 = ao_packed & 0b11;
    let ao1 = (ao_packed >> 2) & 0b11;
    let ao2 = (ao_packed >> 4) & 0b11;
    let ao3 = (ao_packed >> 6) & 0b11;
    ao0 + ao2 < ao1 + ao3
}

fn mesh_axis(
    grid: &PaddedGrid,
    registry: &VoxelRegistry,
    rows: &[[u64; PAD_SIZE]; PAD_SIZE],
    pos_face: Face,
    neg_face: Face,
    dir_faces: &mut [Vec<PackedVoxelFace>; 6],
) {
    let pos_idx = pos_face.index();
    let neg_idx = neg_face.index();

    for (pu, row) in rows.iter().enumerate().take(CHUNK_SIZE + 1).skip(1) {
        let su = pu - 1;
        for (pv, &col) in row.iter().enumerate().take(CHUNK_SIZE + 1).skip(1) {
            let sv = pv - 1;

            let mut pos_mask = (((col & !(col >> 1)) >> 1) & 0xFFFF_FFFF) as u32;
            while pos_mask != 0 {
                let d = pos_mask.trailing_zeros() as usize;
                pos_mask &= pos_mask - 1;
                let (px, py, pz) = match pos_face {
                    Face::PosX => (d + 1, pu, pv),
                    Face::PosY => (pv, d + 1, pu),
                    Face::PosZ => (pu, pv, d + 1),
                    _ => unreachable!(),
                };
                let voxel = grid.voxel_at(px, py, pz);
                let texture = registry.get(voxel).textures.for_face(pos_face);
                let ao_packed = compute_face_ao(grid, pos_face, d + 2, su, sv);
                let (lx, ly, lz) = ((px - 1) as u8, (py - 1) as u8, (pz - 1) as u8);
                dir_faces[pos_idx].push(PackedVoxelFace::pack(
                    LocalVoxelCoord::new_unchecked(lx, ly, lz),
                    pos_face,
                    ao_packed,
                    needs_diag_flip(ao_packed),
                    texture,
                ));
            }

            let mut neg_mask = (((col & !(col << 1)) >> 1) & 0xFFFF_FFFF) as u32;
            while neg_mask != 0 {
                let d = neg_mask.trailing_zeros() as usize;
                neg_mask &= neg_mask - 1;
                let (px, py, pz) = match neg_face {
                    Face::NegX => (d + 1, pu, pv),
                    Face::NegY => (pv, d + 1, pu),
                    Face::NegZ => (pu, pv, d + 1),
                    _ => unreachable!(),
                };
                let voxel = grid.voxel_at(px, py, pz);
                let texture = registry.get(voxel).textures.for_face(neg_face);
                let ao_packed = compute_face_ao(grid, neg_face, d, sv, su);
                let (lx, ly, lz) = ((px - 1) as u8, (py - 1) as u8, (pz - 1) as u8);
                dir_faces[neg_idx].push(PackedVoxelFace::pack(
                    LocalVoxelCoord::new_unchecked(lx, ly, lz),
                    neg_face,
                    ao_packed,
                    needs_diag_flip(ao_packed),
                    texture,
                ));
            }
        }
    }
}

pub fn mesh_chunk(neighborhood: &ChunkNeighborhood, registry: &VoxelRegistry) -> ChunkMeshData {
    mesh_chunk_lod(neighborhood, registry, LodLevel::Lod0)
}

pub fn mesh_chunk_lod(
    neighborhood: &ChunkNeighborhood,
    registry: &VoxelRegistry,
    lod_level: LodLevel,
) -> ChunkMeshData {
    let Some(center) = neighborhood.center() else {
        return ChunkMeshData::default();
    };
    if let ChunkStorage::Uniform(id) = center.voxels
        && registry.render_kind(id) == RenderKind::Empty
        && center.fluids.is_none()
    {
        return ChunkMeshData::default();
    }

    let grid = PaddedGrid::from_neighborhood(neighborhood, registry);
    let mut opaque_dirs: [Vec<PackedVoxelFace>; 6] = Default::default();

    mesh_axis(
        &grid,
        registry,
        &grid.axis_x,
        Face::PosX,
        Face::NegX,
        &mut opaque_dirs,
    );
    mesh_axis(
        &grid,
        registry,
        &grid.axis_y,
        Face::PosY,
        Face::NegY,
        &mut opaque_dirs,
    );
    mesh_axis(
        &grid,
        registry,
        &grid.axis_z,
        Face::PosZ,
        Face::NegZ,
        &mut opaque_dirs,
    );

    if lod_level != LodLevel::Lod0 {
        emit_lod_skirts(&grid, registry, &mut opaque_dirs);
    }

    let transparent = if center.fluids.is_some() {
        mesh_fluids(neighborhood, &grid)
    } else {
        MeshBucketData::default()
    };

    ChunkMeshData {
        opaque: MeshBucketData::from_directional(opaque_dirs),
        cutout: MeshBucketData::default(),
        transparent,
    }
}

fn emit_lod_skirts(
    grid: &PaddedGrid,
    registry: &VoxelRegistry,
    dir_faces: &mut [Vec<PackedVoxelFace>; 6],
) {
    const BOUNDARY_FACES: [Face; 4] = [Face::PosX, Face::NegX, Face::PosZ, Face::NegZ];

    for face in BOUNDARY_FACES {
        let face_idx = face.index();
        for along in 0..CHUNK_SIZE {
            let (lx, lz, outer_px, outer_pz) = match face {
                Face::PosX => (CHUNK_SIZE - 1, along, CHUNK_SIZE + 1, along + 1),
                Face::NegX => (0, along, 0, along + 1),
                Face::PosZ => (along, CHUNK_SIZE - 1, along + 1, CHUNK_SIZE + 1),
                Face::NegZ => (along, 0, along + 1, 0),
                _ => unreachable!(),
            };
            let px = lx + 1;
            let pz = lz + 1;

            for ly in 0..CHUNK_SIZE {
                let py = ly + 1;
                if !grid.is_opaque_at(px, py, pz) || grid.is_opaque_at(px, py + 1, pz) {
                    continue;
                }

                let voxel = grid.voxel_at(px, py, pz);
                let local = LocalVoxelCoord::new_unchecked(lx as u8, ly as u8, lz as u8);

                if grid.is_opaque_at(outer_px, py, outer_pz) {
                    let seam_tex = registry.get(voxel).textures.for_face(face);
                    dir_faces[face_idx]
                        .push(PackedVoxelFace::pack(local, face, 0xFF, false, seam_tex));
                }

                let below_opaque = grid.is_opaque_at(px, py - 1, pz);
                let below_outer_opaque = grid.is_opaque_at(outer_px, py - 1, outer_pz);
                if !below_opaque || below_outer_opaque {
                    let skirt_tex = if below_opaque {
                        registry
                            .get(grid.voxel_at(px, py - 1, pz))
                            .textures
                            .for_face(face)
                    } else {
                        registry.get(voxel).textures.for_face(Face::NegY)
                    };
                    dir_faces[face_idx].push(PackedVoxelFace::pack_with_skirt(
                        local, face, 0xFF, false, true, skirt_tex,
                    ));
                }
            }
        }
    }
}

fn mesh_fluids(neighborhood: &ChunkNeighborhood, grid: &PaddedGrid) -> MeshBucketData {
    let mut fluid_x = [[0u64; PAD_SIZE]; PAD_SIZE];
    let mut fluid_y = [[0u64; PAD_SIZE]; PAD_SIZE];
    let mut fluid_z = [[0u64; PAD_SIZE]; PAD_SIZE];

    let mut block_x = grid.axis_x;
    let mut block_y = grid.axis_y;
    let mut block_z = grid.axis_z;

    for py in 0..PAD_SIZE {
        for pz in 0..PAD_SIZE {
            for px in 0..PAD_SIZE {
                if neighborhood.sample_fluid(px, py, pz) {
                    fluid_x[py][pz] |= 1u64 << px;
                    fluid_y[pz][px] |= 1u64 << py;
                    fluid_z[px][py] |= 1u64 << pz;
                    block_x[py][pz] |= 1u64 << px;
                    block_y[pz][px] |= 1u64 << py;
                    block_z[px][py] |= 1u64 << pz;
                }
            }
        }
    }

    let mut transparent_dirs: [Vec<PackedVoxelFace>; 6] = Default::default();
    mesh_fluid_axis(
        &fluid_x,
        &block_x,
        Face::PosX,
        Face::NegX,
        &mut transparent_dirs,
    );
    mesh_fluid_axis(
        &fluid_y,
        &block_y,
        Face::PosY,
        Face::NegY,
        &mut transparent_dirs,
    );
    mesh_fluid_axis(
        &fluid_z,
        &block_z,
        Face::PosZ,
        Face::NegZ,
        &mut transparent_dirs,
    );
    MeshBucketData::from_directional(transparent_dirs)
}

fn mesh_fluid_axis(
    fluid_rows: &[[u64; PAD_SIZE]; PAD_SIZE],
    block_rows: &[[u64; PAD_SIZE]; PAD_SIZE],
    pos_face: Face,
    neg_face: Face,
    dir_faces: &mut [Vec<PackedVoxelFace>; 6],
) {
    let pos_idx = pos_face.index();
    let neg_idx = neg_face.index();

    for pu in 1..=CHUNK_SIZE {
        for pv in 1..=CHUNK_SIZE {
            let f_col = fluid_rows[pu][pv];
            if f_col == 0 {
                continue;
            }
            let b_col = block_rows[pu][pv];

            let mut pos_mask = (((f_col & !(b_col >> 1)) >> 1) & 0xFFFF_FFFF) as u32;
            while pos_mask != 0 {
                let d = pos_mask.trailing_zeros() as usize;
                pos_mask &= pos_mask - 1;
                let (px, py, pz) = match pos_face {
                    Face::PosX => (d + 1, pu, pv),
                    Face::PosY => (pv, d + 1, pu),
                    Face::PosZ => (pu, pv, d + 1),
                    _ => unreachable!(),
                };
                let (lx, ly, lz) = ((px - 1) as u8, (py - 1) as u8, (pz - 1) as u8);
                dir_faces[pos_idx].push(PackedVoxelFace::pack(
                    LocalVoxelCoord::new_unchecked(lx, ly, lz),
                    pos_face,
                    0xFF,
                    false,
                    TextureLayer(0),
                ));
            }

            let mut neg_mask = (((f_col & !(b_col << 1)) >> 1) & 0xFFFF_FFFF) as u32;
            while neg_mask != 0 {
                let d = neg_mask.trailing_zeros() as usize;
                neg_mask &= neg_mask - 1;
                let (px, py, pz) = match neg_face {
                    Face::NegX => (d + 1, pu, pv),
                    Face::NegY => (pv, d + 1, pu),
                    Face::NegZ => (pu, pv, d + 1),
                    _ => unreachable!(),
                };
                let (lx, ly, lz) = ((px - 1) as u8, (py - 1) as u8, (pz - 1) as u8);
                dir_faces[neg_idx].push(PackedVoxelFace::pack(
                    LocalVoxelCoord::new_unchecked(lx, ly, lz),
                    neg_face,
                    0xFF,
                    false,
                    TextureLayer(0),
                ));
            }
        }
    }
}

pub struct MesherPool {
    pool: ThreadPool,
    sender: Sender<MeshedChunk>,
    receiver: Receiver<MeshedChunk>,
}

impl Default for MesherPool {
    fn default() -> Self {
        Self::new()
    }
}

impl MesherPool {
    pub fn new() -> Self {
        let total_cpus = std::thread::available_parallelism().map_or(2, NonZeroUsize::get);
        let worker_count = total_cpus.saturating_sub(2).clamp(1, 8);
        let pool = ThreadPoolBuilder::new()
            .num_threads(worker_count)
            .thread_name(|idx| format!("markward-mesher-{idx}"))
            .build()
            .expect("failed to build rayon mesher thread pool");
        let (sender, receiver) = crossbeam_channel::unbounded();
        Self {
            pool,
            sender,
            receiver,
        }
    }

    pub fn submit(
        &self,
        coord: LodChunkCoord,
        generation: u64,
        neighborhood: ChunkNeighborhood,
        registry: Arc<VoxelRegistry>,
    ) {
        let sender = self.sender.clone();
        self.pool.spawn(move || {
            let data = mesh_chunk_lod(&neighborhood, &registry, coord.level);
            let _ = sender.send(MeshedChunk {
                coord,
                generation,
                data,
            });
        });
    }

    pub fn try_recv(&self) -> Option<MeshedChunk> {
        self.receiver.try_recv().ok()
    }

    pub fn drain_completed(&self) -> Vec<MeshedChunk> {
        let mut completed = Vec::new();
        while let Ok(chunk) = self.receiver.try_recv() {
            completed.push(chunk);
        }
        completed
    }
}

const _: () = assert!(CHUNK_SIZE_I32 == 32);
