use glam::{DVec2, DVec3, IVec2, IVec3};
use serde::{Deserialize, Serialize};

use crate::chunk::{Chunk, ChunkStorage, FluidLayer};
use crate::coords::{
    CHUNK_SIZE_METERS, CHUNK_SIZE_METERS_F32, CHUNK_VOLUME, ChunkCoord, ColumnCoord, Face,
    LocalVoxelCoord, VOXEL_SIZE_METERS, VOXEL_SIZE_METERS_F32, WorldPos,
};
use crate::voxel::{VoxelId, VoxelRegistry};

pub const DEFAULT_LOD0_RADIUS_METERS: f32 = 128.0;
pub const DEFAULT_LOD1_RADIUS_METERS: f32 = 320.0;
pub const DEFAULT_LOD2_RADIUS_METERS: f32 = 1024.0;
pub const DEFAULT_FAR_HORIZON_RADIUS_METERS: f32 = 5120.0;
pub const DEFAULT_LOD0_HYSTERESIS_METERS: f32 = 32.0;
pub const DEFAULT_LOD1_HYSTERESIS_METERS: f32 = 64.0;
pub const DEFAULT_LOD2_HYSTERESIS_METERS: f32 = 64.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum LodLevel {
    #[default]
    Lod0 = 0,
    Lod1 = 1,
    Lod2 = 2,
}

impl LodLevel {
    pub const ALL: [Self; 3] = [Self::Lod0, Self::Lod1, Self::Lod2];
    pub const COUNT: usize = 3;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Lod0),
            1 => Some(Self::Lod1),
            2 => Some(Self::Lod2),
            _ => None,
        }
    }

    pub const fn scale_shift(self) -> u32 {
        self as u32
    }

    pub const fn scale_factor(self) -> i32 {
        1 << self.scale_shift()
    }

    pub const fn voxel_size_meters(self) -> f64 {
        VOXEL_SIZE_METERS * self.scale_factor() as f64
    }

    pub const fn voxel_size_meters_f32(self) -> f32 {
        VOXEL_SIZE_METERS_F32 * self.scale_factor() as f32
    }

    pub const fn chunk_size_meters(self) -> f64 {
        CHUNK_SIZE_METERS * self.scale_factor() as f64
    }

    pub const fn chunk_size_meters_f32(self) -> f32 {
        CHUNK_SIZE_METERS_F32 * self.scale_factor() as f32
    }

    pub const fn coarser(self) -> Option<Self> {
        match self {
            Self::Lod0 => Some(Self::Lod1),
            Self::Lod1 => Some(Self::Lod2),
            Self::Lod2 => None,
        }
    }

    pub const fn finer(self) -> Option<Self> {
        match self {
            Self::Lod0 => None,
            Self::Lod1 => Some(Self::Lod0),
            Self::Lod2 => Some(Self::Lod1),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LodChunkCoord {
    pub level: LodLevel,
    pub coord: IVec3,
}

impl LodChunkCoord {
    pub const fn new(level: LodLevel, x: i32, y: i32, z: i32) -> Self {
        Self {
            level,
            coord: IVec3::new(x, y, z),
        }
    }

    pub const fn from_lod0(coord: ChunkCoord) -> Self {
        Self {
            level: LodLevel::Lod0,
            coord: coord.0,
        }
    }

    pub const fn to_lod0_origin(self) -> ChunkCoord {
        let shift = self.level.scale_shift();
        ChunkCoord(IVec3::new(
            self.coord.x << shift,
            self.coord.y << shift,
            self.coord.z << shift,
        ))
    }

    pub const fn to_column(self) -> LodColumnCoord {
        LodColumnCoord::new(self.level, self.coord.x, self.coord.z)
    }

    pub fn to_world_origin(self) -> WorldPos {
        WorldPos(self.coord.as_dvec3() * self.level.chunk_size_meters())
    }

    pub fn to_world_center(self) -> WorldPos {
        WorldPos((self.coord.as_dvec3() + DVec3::splat(0.5)) * self.level.chunk_size_meters())
    }

    pub fn from_world_pos(level: LodLevel, pos: WorldPos) -> Self {
        Self {
            level,
            coord: (pos.0 / level.chunk_size_meters()).floor().as_ivec3(),
        }
    }

    pub fn parent(self) -> Option<Self> {
        self.level.coarser().map(|parent_level| Self {
            level: parent_level,
            coord: IVec3::new(
                self.coord.x.div_euclid(2),
                self.coord.y.div_euclid(2),
                self.coord.z.div_euclid(2),
            ),
        })
    }

    pub fn children(self) -> Option<[Self; 8]> {
        self.level.finer().map(|child_level| {
            let bx = self.coord.x * 2;
            let by = self.coord.y * 2;
            let bz = self.coord.z * 2;
            [
                Self::new(child_level, bx, by, bz),
                Self::new(child_level, bx + 1, by, bz),
                Self::new(child_level, bx, by, bz + 1),
                Self::new(child_level, bx + 1, by, bz + 1),
                Self::new(child_level, bx, by + 1, bz),
                Self::new(child_level, bx + 1, by + 1, bz),
                Self::new(child_level, bx, by + 1, bz + 1),
                Self::new(child_level, bx + 1, by + 1, bz + 1),
            ]
        })
    }

    pub fn offset(self, face: Face) -> Self {
        Self {
            level: self.level,
            coord: self.coord + face.normal(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LodColumnCoord {
    pub level: LodLevel,
    pub coord: IVec2,
}

impl LodColumnCoord {
    pub const fn new(level: LodLevel, x: i32, z: i32) -> Self {
        Self {
            level,
            coord: IVec2::new(x, z),
        }
    }

    pub const fn from_lod0(coord: ColumnCoord) -> Self {
        Self {
            level: LodLevel::Lod0,
            coord: coord.0,
        }
    }

    pub const fn with_y(self, y: i32) -> LodChunkCoord {
        LodChunkCoord::new(self.level, self.coord.x, y, self.coord.y)
    }

    pub const fn to_lod0_origin(self) -> ColumnCoord {
        let shift = self.level.scale_shift();
        ColumnCoord(IVec2::new(self.coord.x << shift, self.coord.y << shift))
    }

    pub fn to_world_origin_xz(self) -> DVec2 {
        self.coord.as_dvec2() * self.level.chunk_size_meters()
    }

    pub fn to_world_center_xz(self) -> DVec2 {
        (self.coord.as_dvec2() + DVec2::splat(0.5)) * self.level.chunk_size_meters()
    }

    pub fn from_world_xz(level: LodLevel, x: f64, z: f64) -> Self {
        let size = level.chunk_size_meters();
        Self::new(level, (x / size).floor() as i32, (z / size).floor() as i32)
    }

    pub fn parent(self) -> Option<Self> {
        self.level.coarser().map(|parent_level| {
            Self::new(
                parent_level,
                self.coord.x.div_euclid(2),
                self.coord.y.div_euclid(2),
            )
        })
    }

    pub fn children(self) -> Option<[Self; 4]> {
        self.level.finer().map(|child_level| {
            let bx = self.coord.x * 2;
            let bz = self.coord.y * 2;
            [
                Self::new(child_level, bx, bz),
                Self::new(child_level, bx + 1, bz),
                Self::new(child_level, bx, bz + 1),
                Self::new(child_level, bx + 1, bz + 1),
            ]
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LodConfig {
    pub lod0_radius_meters: f32,
    pub lod1_radius_meters: f32,
    pub lod2_radius_meters: f32,
    pub far_horizon_radius_meters: f32,
    pub lod0_hysteresis_meters: f32,
    pub lod1_hysteresis_meters: f32,
    pub lod2_hysteresis_meters: f32,
}

impl Default for LodConfig {
    fn default() -> Self {
        Self {
            lod0_radius_meters: DEFAULT_LOD0_RADIUS_METERS,
            lod1_radius_meters: DEFAULT_LOD1_RADIUS_METERS,
            lod2_radius_meters: DEFAULT_LOD2_RADIUS_METERS,
            far_horizon_radius_meters: DEFAULT_FAR_HORIZON_RADIUS_METERS,
            lod0_hysteresis_meters: DEFAULT_LOD0_HYSTERESIS_METERS,
            lod1_hysteresis_meters: DEFAULT_LOD1_HYSTERESIS_METERS,
            lod2_hysteresis_meters: DEFAULT_LOD2_HYSTERESIS_METERS,
        }
    }
}

impl LodConfig {
    pub fn sanitized(self) -> Self {
        let lod0 = self.lod0_radius_meters.max(32.0);
        let lod1 = self.lod1_radius_meters.max(lod0 + 32.0);
        let lod2 = self.lod2_radius_meters.max(lod1 + 64.0);
        let far = self.far_horizon_radius_meters.max(lod2 + 128.0);
        Self {
            lod0_radius_meters: lod0,
            lod1_radius_meters: lod1,
            lod2_radius_meters: lod2,
            far_horizon_radius_meters: far,
            lod0_hysteresis_meters: self.lod0_hysteresis_meters.max(0.0),
            lod1_hysteresis_meters: self.lod1_hysteresis_meters.max(0.0),
            lod2_hysteresis_meters: self.lod2_hysteresis_meters.max(0.0),
        }
    }

    pub const fn load_radius_meters(self, level: LodLevel) -> f32 {
        match level {
            LodLevel::Lod0 => self.lod0_radius_meters,
            LodLevel::Lod1 => self.lod1_radius_meters,
            LodLevel::Lod2 => self.lod2_radius_meters,
        }
    }

    pub const fn hysteresis_meters(self, level: LodLevel) -> f32 {
        match level {
            LodLevel::Lod0 => self.lod0_hysteresis_meters,
            LodLevel::Lod1 => self.lod1_hysteresis_meters,
            LodLevel::Lod2 => self.lod2_hysteresis_meters,
        }
    }

    pub fn unload_radius_meters(self, level: LodLevel) -> f32 {
        self.load_radius_meters(level) + self.hysteresis_meters(level).max(0.0)
    }

    pub fn load_radius_chunks(self, level: LodLevel) -> i32 {
        (self.load_radius_meters(level) / level.chunk_size_meters_f32())
            .ceil()
            .max(1.0) as i32
    }

    pub fn unload_radius_chunks(self, level: LodLevel) -> i32 {
        (self.unload_radius_meters(level) / level.chunk_size_meters_f32())
            .ceil()
            .max(1.0) as i32
    }
}

pub fn downsample_2x2x2(
    children: &[[[Option<&Chunk>; 2]; 2]; 2],
    registry: &VoxelRegistry,
) -> Option<Chunk> {
    let any_non_empty = children.iter().flatten().flatten().any(|slot| {
        slot.is_some_and(|chunk| {
            chunk.fluids.is_some()
                || !matches!(chunk.voxels, ChunkStorage::Uniform(id) if !registry.is_solid(id))
        })
    });
    if !any_non_empty {
        return None;
    }

    let mut voxels = vec![VoxelId::AIR; CHUNK_VOLUME];
    let mut has_solid = false;
    let mut fluid_layer: Option<Box<FluidLayer>> = None;

    for (cx, x_slice) in children.iter().enumerate() {
        let base_x = cx * 16;
        for (cy, y_slice) in x_slice.iter().enumerate() {
            let base_y = cy * 16;
            for (cz, &child) in y_slice.iter().enumerate() {
                let Some(child) = child else {
                    continue;
                };
                let base_z = cz * 16;

                if let ChunkStorage::Uniform(id) = child.voxels
                    && child.fluids.is_none()
                {
                    if !registry.is_solid(id) {
                        continue;
                    }
                    has_solid = true;
                    for oy in 0..16 {
                        let ly = (base_y + oy) as u8;
                        for oz in 0..16 {
                            let lz = (base_z + oz) as u8;
                            for ox in 0..16 {
                                let lx = (base_x + ox) as u8;
                                let idx = usize::from(
                                    LocalVoxelCoord::new_unchecked(lx, ly, lz).to_index(),
                                );
                                voxels[idx] = id;
                            }
                        }
                    }
                    continue;
                }

                for oy in 0..16 {
                    let ly = (base_y + oy) as u8;
                    let fy = (oy * 2) as u8;
                    for oz in 0..16 {
                        let lz = (base_z + oz) as u8;
                        let fz = (oz * 2) as u8;
                        for ox in 0..16 {
                            let lx = (base_x + ox) as u8;
                            let fx = (ox * 2) as u8;
                            let (voxel, is_fluid) =
                                downsample_cell_2x2x2(child, fx, fy, fz, registry);
                            let idx =
                                usize::from(LocalVoxelCoord::new_unchecked(lx, ly, lz).to_index());
                            if !voxel.is_air() {
                                voxels[idx] = voxel;
                                has_solid = true;
                            } else if is_fluid {
                                fluid_layer
                                    .get_or_insert_with(|| Box::new(FluidLayer::new()))
                                    .set_index(idx, true);
                            }
                        }
                    }
                }
            }
        }
    }

    if !has_solid && fluid_layer.is_none() {
        return None;
    }

    let mut chunk = if has_solid {
        Chunk::from_voxels(&voxels)
    } else {
        Chunk::new_empty()
    };
    chunk.fluids = fluid_layer;
    Some(chunk)
}

fn downsample_cell_2x2x2(
    child: &Chunk,
    fx: u8,
    fy: u8,
    fz: u8,
    registry: &VoxelRegistry,
) -> (VoxelId, bool) {
    let mut counts: [(VoxelId, u8, u8); 8] = [(VoxelId::AIR, 0, 0); 8];
    let mut unique = 0usize;
    let mut any_fluid = false;

    for dy in 0..2u8 {
        let is_top = u8::from(dy == 1);
        for dz in 0..2u8 {
            for dx in 0..2u8 {
                let fine = LocalVoxelCoord::new_unchecked(fx + dx, fy + dy, fz + dz);
                let id = child.get_voxel(fine);
                if registry.is_solid(id) {
                    if let Some(entry) = counts[..unique].iter_mut().find(|(vid, _, _)| *vid == id)
                    {
                        entry.1 += 1;
                        entry.2 += is_top;
                    } else {
                        counts[unique] = (id, 1, is_top);
                        unique += 1;
                    }
                } else if child.has_fluid(fine) {
                    any_fluid = true;
                }
            }
        }
    }

    if unique == 0 {
        return (VoxelId::AIR, any_fluid);
    }

    let mut best = counts[0];
    for &(id, count, top_count) in &counts[1..unique] {
        let better = count > best.1
            || (count == best.1
                && (top_count > best.2 || (top_count == best.2 && id.0 < best.0.0)));
        if better {
            best = (id, count, top_count);
        }
    }

    (best.0, false)
}
