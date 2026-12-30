use std::fmt;

use markward_core::{
    CHUNK_SIZE, CHUNK_SIZE_I32, CHUNK_SIZE_METERS, CHUNK_VOLUME, Chunk, ChunkCoord, ChunkStorage,
    ColumnCoord, FluidLayer, LocalVoxelCoord, LodChunkCoord, LodColumnCoord, LodLevel,
    VOXEL_SIZE_METERS, VOXEL_SIZE_METERS_F32, VoxelId, VoxelRegistry,
};

use crate::cache::{ColumnMeta, DEFAULT_SUBSURFACE_MARGIN_VOXELS, MIN_SURFACE_CRUST_VOXELS};
use crate::config::WorldGenConfig;
use crate::geology::{BedrockKind, Geology};
use crate::heatmaps::{HeatmapGrid, SampledHeatmapTraits};
use crate::hydrology::{Hydrology, RiverCarveSample};
use crate::push_array::PushArray;
use crate::water_table::WaterTable;

const SHORE_GRAVEL_SLOPE: f32 = 0.22;
const SCREE_APRON_MIN_SLOPE: f32 = 0.26;
const SCREE_APRON_MAX_THICKNESS: f32 = 1.5;
const SCREE_PROBE_DIST_NEAR: f32 = 10.0;
const SCREE_PROBE_DIST_FAR: f32 = 24.0;
const SCREE_BARE_ROCK_EPS: f32 = 0.05;
const SANDY_FLAT_MAX_Y: f32 = 20.0;
const SANDY_FLAT_MAX_SLOPE: f32 = 0.18;
const SANDY_FLAT_MIN_SANDINESS: f32 = 0.68;
const SANDY_FLAT_MAX_PEAT: f32 = 0.35;
const RIVER_GRAVEL_BANK_SLOPE_MIN: f32 = 0.020;
const RIVER_GRAVEL_BANK_SLOPE_FULL: f32 = 0.050;
const RIVER_GRAVEL_BANK_MAX_HEIGHT_ABOVE_WATER: f32 = 0.75;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingMaterialError {
    pub name: &'static str,
}

impl fmt::Display for MissingMaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "missing required worldgen material: {}", self.name)
    }
}

impl std::error::Error for MissingMaterialError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldGenMaterials {
    pub soil: VoxelId,
    pub grass: VoxelId,
    pub sand: VoxelId,
    pub gravel: VoxelId,
    pub granite: VoxelId,
    pub sandstone: VoxelId,
    pub limestone: VoxelId,
    pub slate: VoxelId,
    pub gneiss: VoxelId,
    pub shale: VoxelId,
    pub marble: VoxelId,
    pub porphyry: VoxelId,
}

impl WorldGenMaterials {
    pub fn from_registry(registry: &VoxelRegistry) -> Result<Self, MissingMaterialError> {
        let lookup = |name: &'static str| {
            registry
                .id_by_name(name)
                .ok_or(MissingMaterialError { name })
        };
        Ok(Self {
            soil: lookup("soil")?,
            grass: lookup("grass")?,
            sand: lookup("sand")?,
            gravel: lookup("gravel")?,
            granite: lookup("granite")?,
            sandstone: lookup("sandstone")?,
            limestone: lookup("limestone")?,
            slate: lookup("slate")?,
            gneiss: lookup("gneiss")?,
            shale: lookup("shale")?,
            marble: lookup("marble")?,
            porphyry: lookup("porphyry")?,
        })
    }

    pub const fn bedrock_id(self, kind: BedrockKind) -> VoxelId {
        match kind {
            BedrockKind::Gneiss => self.gneiss,
            BedrockKind::Granite => self.granite,
            BedrockKind::Slate => self.slate,
            BedrockKind::Shale => self.shale,
            BedrockKind::Sandstone => self.sandstone,
            BedrockKind::Limestone => self.limestone,
            BedrockKind::Marble => self.marble,
            BedrockKind::Porphyry => self.porphyry,
        }
    }

    pub const fn surface_voxel_id(self, material: SurfaceMaterial) -> VoxelId {
        match material {
            SurfaceMaterial::Soil => self.soil,
            SurfaceMaterial::Grass => self.grass,
            SurfaceMaterial::Sand => self.sand,
            SurfaceMaterial::Gravel => self.gravel,
            SurfaceMaterial::Bedrock(kind) => self.bedrock_id(kind),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceMaterial {
    Soil,
    Grass,
    Sand,
    Gravel,
    Bedrock(BedrockKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LooseMaterial {
    Soil,
    Grass,
    Sand,
    Gravel,
}

impl LooseMaterial {
    const fn to_voxel_id(self, materials: &WorldGenMaterials) -> VoxelId {
        match self {
            Self::Soil => materials.soil,
            Self::Grass => materials.grass,
            Self::Sand => materials.sand,
            Self::Gravel => materials.gravel,
        }
    }

    const fn to_surface_material(self) -> SurfaceMaterial {
        match self {
            Self::Soil => SurfaceMaterial::Soil,
            Self::Grass => SurfaceMaterial::Grass,
            Self::Sand => SurfaceMaterial::Sand,
            Self::Gravel => SurfaceMaterial::Gravel,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkGenMode {
    ActiveSurface { subsurface_margin_voxels: i32 },
    SubsurfaceOnDemand,
}

impl Default for ChunkGenMode {
    fn default() -> Self {
        Self::ActiveSurface {
            subsurface_margin_voxels: DEFAULT_SUBSURFACE_MARGIN_VOXELS,
        }
    }
}

pub struct ChunkGenContext<'a> {
    pub config: &'a WorldGenConfig,
    pub push_array: &'a PushArray,
    pub geology: &'a Geology,
    pub hydrology: &'a Hydrology,
    pub water_table: &'a WaterTable,
    pub heatmaps: &'a HeatmapGrid,
    pub materials: &'a WorldGenMaterials,
}

pub fn contains_column(config: &WorldGenConfig, column: ColumnCoord) -> bool {
    let x = (f64::from(column.0.x) + 0.5) * CHUNK_SIZE_METERS;
    let z = (f64::from(column.0.y) + 0.5) * CHUNK_SIZE_METERS;
    config.contains_world_xz(x, z)
}

pub fn contains_lod_column(config: &WorldGenConfig, column: LodColumnCoord) -> bool {
    let center = column.to_world_center_xz();
    config.contains_world_xz(center.x, center.y)
}

fn scale_margin_voxels(margin_lod0_voxels: i32, level: LodLevel) -> i32 {
    let scale = level.scale_factor();
    let m = margin_lod0_voxels.max(0);
    (m + scale - 1) / scale
}

fn lod_column_quick_y_bounds(
    column: LodColumnCoord,
    ctx: &ChunkGenContext<'_>,
    mode: ChunkGenMode,
) -> (i32, i32) {
    let origin = column.to_world_origin_xz();
    let chunk_size = column.level.chunk_size_meters();
    let voxel_size = column.level.voxel_size_meters();
    let step = chunk_size / 4.0;

    let mut min_surface_vy = i32::MAX;
    let mut max_top_vy = i32::MIN;
    let mut min_gw_vy = i32::MAX;

    for sz in 0..=4 {
        let z = origin.y + f64::from(sz) * step;
        for sx in 0..=4 {
            let x = origin.x + f64::from(sx) * step;
            let push = ctx.push_array.sample(x, z);
            let carve = ctx.hydrology.sample(x, z, push.surface_y);
            let carved_surface_y = carve.carved_surface_y;
            let gw_y = ctx.water_table.sample_groundwater_y(x, z);

            let surface_vy = (f64::from(carved_surface_y) / voxel_size).floor() as i32;
            let gw_vy = (f64::from(gw_y) / voxel_size).floor() as i32;
            let water_top_vy = column_water_surface_y(carve)
                .map(|wy| water_top_voxel_y_for_scale(wy, voxel_size))
                .filter(|&w_vy| w_vy > surface_vy);

            min_surface_vy = min_surface_vy.min(surface_vy);
            max_top_vy = max_top_vy.max(water_top_vy.map_or(surface_vy, |w| surface_vy.max(w)));
            min_gw_vy = min_gw_vy.min(gw_vy);
        }
    }

    let crust_voxels =
        (MIN_SURFACE_CRUST_VOXELS + column.level.scale_factor() - 1) / column.level.scale_factor();
    let hard_floor_vy = min_gw_vy.min(min_surface_vy - crust_voxels);
    let min_allowed_vy = match mode {
        ChunkGenMode::ActiveSurface {
            subsurface_margin_voxels,
        } => (min_surface_vy - scale_margin_voxels(subsurface_margin_voxels, column.level))
            .max(hard_floor_vy),
        ChunkGenMode::SubsurfaceOnDemand => hard_floor_vy,
    };

    let voxel_size_f32 = column.level.voxel_size_meters_f32();
    let pad = 4 + (ctx.config.micro_detail_amplitude / voxel_size_f32).ceil() as i32;
    (min_allowed_vy - pad, max_top_vy + pad)
}

pub fn generate_lod_chunk(
    coord: LodChunkCoord,
    ctx: &ChunkGenContext<'_>,
    mode: ChunkGenMode,
) -> Option<Chunk> {
    let column = coord.to_column();
    if !contains_lod_column(ctx.config, column) {
        return None;
    }

    let (min_vy, max_vy) = lod_column_quick_y_bounds(column, ctx, mode);
    let chunk_min_vy = coord.coord.y * CHUNK_SIZE_I32;
    let chunk_max_vy = chunk_min_vy + CHUNK_SIZE_I32 - 1;
    if chunk_min_vy > max_vy || chunk_max_vy < min_vy {
        return None;
    }

    let profile = ColumnProfile::compute_for_lod(column, ctx);
    let mut scratch = vec![VoxelId::AIR; CHUNK_VOLUME];
    fill_chunk_from_profile(
        coord.coord.y,
        &profile,
        ctx.geology,
        ctx.materials,
        mode,
        &mut scratch,
    )
}

pub fn generate_lod_column(
    column: LodColumnCoord,
    ctx: &ChunkGenContext<'_>,
    subsurface_margin_voxels: i32,
) -> Vec<(LodChunkCoord, Chunk)> {
    if !contains_lod_column(ctx.config, column) {
        return Vec::new();
    }

    let mode = ChunkGenMode::ActiveSurface {
        subsurface_margin_voxels,
    };
    let profile = ColumnProfile::compute_for_lod(column, ctx);
    let min_cy = profile.min_allowed_vy(mode).div_euclid(CHUNK_SIZE_I32);
    let max_cy = profile.max_top_vy.div_euclid(CHUNK_SIZE_I32).max(min_cy);

    let mut out = Vec::with_capacity((max_cy - min_cy + 1).max(0) as usize);
    let mut scratch = vec![VoxelId::AIR; CHUNK_VOLUME];
    for cy in min_cy..=max_cy {
        if let Some(chunk) =
            fill_chunk_from_profile(cy, &profile, ctx.geology, ctx.materials, mode, &mut scratch)
        {
            out.push((column.with_y(cy), chunk));
        }
    }
    out
}

pub fn generate_chunk(
    coord: ChunkCoord,
    ctx: &ChunkGenContext<'_>,
    column_meta: &ColumnMeta,
    mode: ChunkGenMode,
) -> Option<Chunk> {
    let column = coord.to_column();
    if !contains_column(ctx.config, column) {
        return None;
    }

    let pad = 2 + (ctx.config.micro_detail_amplitude / VOXEL_SIZE_METERS_F32).ceil() as i32;
    let meta_floor = match mode {
        ChunkGenMode::ActiveSurface {
            subsurface_margin_voxels,
        } => (column_meta.min_surface_voxel_y - subsurface_margin_voxels.max(0))
            .max(column_meta.hard_floor_voxel_y()),
        ChunkGenMode::SubsurfaceOnDemand => column_meta.hard_floor_voxel_y(),
    };

    let chunk_min_vy = coord.0.y * CHUNK_SIZE_I32;
    let chunk_max_vy = chunk_min_vy + CHUNK_SIZE_I32 - 1;
    if chunk_min_vy > column_meta.max_active_voxel_y() + pad || chunk_max_vy < meta_floor - pad {
        return None;
    }

    let profile = ColumnProfile::compute(column, ctx);
    let mut scratch = vec![VoxelId::AIR; CHUNK_VOLUME];
    fill_chunk_from_profile(
        coord.0.y,
        &profile,
        ctx.geology,
        ctx.materials,
        mode,
        &mut scratch,
    )
}

pub fn generate_column(
    column: ColumnCoord,
    ctx: &ChunkGenContext<'_>,
    subsurface_margin_voxels: i32,
) -> Vec<(ChunkCoord, Chunk)> {
    if !contains_column(ctx.config, column) {
        return Vec::new();
    }

    let mode = ChunkGenMode::ActiveSurface {
        subsurface_margin_voxels,
    };
    let profile = ColumnProfile::compute(column, ctx);
    let min_cy = profile.min_allowed_vy(mode).div_euclid(CHUNK_SIZE_I32);
    let max_cy = profile.max_top_vy.div_euclid(CHUNK_SIZE_I32).max(min_cy);

    let mut out = Vec::with_capacity((max_cy - min_cy + 1).max(0) as usize);
    let mut scratch = vec![VoxelId::AIR; CHUNK_VOLUME];
    for cy in min_cy..=max_cy {
        if let Some(chunk) =
            fill_chunk_from_profile(cy, &profile, ctx.geology, ctx.materials, mode, &mut scratch)
        {
            out.push((column.with_y(cy), chunk));
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct ColumnSample {
    x: f64,
    z: f64,
    strata_shift: f32,
    province_id: u8,
    surface_vy: i32,
    bedrock_vy: i32,
    water_top_vy: Option<i32>,
    loose_subsurface: VoxelId,
    loose_surface: VoxelId,
}

struct ColumnProfile {
    level: LodLevel,
    samples: Vec<ColumnSample>,
    min_surface_vy: i32,
    max_top_vy: i32,
    min_hard_floor_vy: i32,
}

impl ColumnProfile {
    fn compute(column: ColumnCoord, ctx: &ChunkGenContext<'_>) -> Self {
        Self::compute_for_lod(LodColumnCoord::from_lod0(column), ctx)
    }

    fn compute_for_lod(column: LodColumnCoord, ctx: &ChunkGenContext<'_>) -> Self {
        let mut samples = Vec::with_capacity(CHUNK_SIZE * CHUNK_SIZE);
        let mut min_surface_vy = i32::MAX;
        let mut max_top_vy = i32::MIN;
        let mut min_hard_floor_vy = i32::MAX;

        let voxel_size = column.level.voxel_size_meters();
        let base_vx = column.coord.x * CHUNK_SIZE_I32;
        let base_vz = column.coord.y * CHUNK_SIZE_I32;
        let crust_voxels = (MIN_SURFACE_CRUST_VOXELS + column.level.scale_factor() - 1)
            / column.level.scale_factor();

        for lz in 0..CHUNK_SIZE {
            let vz = base_vz + lz as i32;
            let z = (f64::from(vz) + 0.5) * voxel_size;
            for lx in 0..CHUNK_SIZE {
                let vx = base_vx + lx as i32;
                let x = (f64::from(vx) + 0.5) * voxel_size;

                let push = ctx.push_array.sample(x, z);
                let carve = ctx.hydrology.sample(x, z, push.surface_y);
                let carved_surface_y = carve.carved_surface_y;
                let gw_y = ctx.water_table.sample_groundwater_y(x, z);
                let traits = ctx.heatmaps.sample(x, z, carved_surface_y, gw_y);
                let province_id = ctx.geology.province_at(x, z);

                let effective_bedrock_y = effective_bedrock_y(
                    push.bedrock_y,
                    carved_surface_y,
                    carve.headwall_loose_scale,
                );
                let mut surface_vy = (f64::from(carved_surface_y) / voxel_size).floor() as i32;
                let mut bedrock_vy = (f64::from(effective_bedrock_y) / voxel_size).floor() as i32;
                let gw_vy = (f64::from(gw_y) / voxel_size).floor() as i32;

                let raw_water_top_vy = column_water_surface_y(carve)
                    .map(|wy| (wy, water_top_voxel_y_for_scale(wy, voxel_size)));
                if column.level != LodLevel::Lod0
                    && let Some((wy, w_vy)) = raw_water_top_vy
                    && w_vy <= surface_vy
                    && wy > carved_surface_y
                    && (carve.in_channel || wy - carved_surface_y >= 0.25)
                {
                    surface_vy = w_vy - 1;
                    bedrock_vy = bedrock_vy.min(surface_vy);
                }

                let hard_floor_vy = gw_vy.min(surface_vy - crust_voxels);
                let water_top_vy = raw_water_top_vy
                    .map(|(_, w_vy)| w_vy)
                    .filter(|&w_vy| w_vy > surface_vy);

                min_surface_vy = min_surface_vy.min(surface_vy);
                max_top_vy = max_top_vy.max(water_top_vy.map_or(surface_vy, |w| surface_vy.max(w)));
                min_hard_floor_vy = min_hard_floor_vy.min(hard_floor_vy);

                let loose_thickness = (carved_surface_y - effective_bedrock_y).max(0.0);
                let (loose_subsurface, loose_surface) = classify_column_cover(
                    carve,
                    surface_vy,
                    &mut bedrock_vy,
                    push.slope(),
                    (push.grad_x, push.grad_z),
                    loose_thickness,
                    water_top_vy.is_some(),
                    traits,
                    ctx.push_array,
                    ctx.materials,
                    (x, z),
                );

                samples.push(ColumnSample {
                    x,
                    z,
                    strata_shift: push.strata_shift,
                    province_id,
                    surface_vy,
                    bedrock_vy,
                    water_top_vy,
                    loose_subsurface,
                    loose_surface,
                });
            }
        }

        Self {
            level: column.level,
            samples,
            min_surface_vy,
            max_top_vy,
            min_hard_floor_vy,
        }
    }

    fn min_allowed_vy(&self, mode: ChunkGenMode) -> i32 {
        match mode {
            ChunkGenMode::ActiveSurface {
                subsurface_margin_voxels,
            } => (self.min_surface_vy - scale_margin_voxels(subsurface_margin_voxels, self.level))
                .max(self.min_hard_floor_vy),
            ChunkGenMode::SubsurfaceOnDemand => self.min_hard_floor_vy,
        }
    }
}

pub(crate) fn effective_bedrock_y(
    bedrock_y: f32,
    carved_surface_y: f32,
    headwall_loose_scale: f32,
) -> f32 {
    let base = bedrock_y.min(carved_surface_y);
    let raw_loose = (carved_surface_y - base).max(0.0);
    carved_surface_y - raw_loose * headwall_loose_scale
}

#[allow(clippy::too_many_arguments)]
fn classify_column_cover(
    carve: RiverCarveSample,
    surface_vy: i32,
    bedrock_vy: &mut i32,
    slope: f32,
    grad_xz: (f32, f32),
    loose_thickness: f32,
    is_submerged: bool,
    traits: SampledHeatmapTraits,
    push_array: &PushArray,
    materials: &WorldGenMaterials,
    pos_xz: (f64, f64),
) -> (VoxelId, VoxelId) {
    let (subsurface, top) = classify_column_cover_loose(
        carve,
        surface_vy,
        bedrock_vy,
        slope,
        grad_xz,
        loose_thickness,
        is_submerged,
        traits,
        push_array,
        pos_xz,
    );
    (
        subsurface.to_voxel_id(materials),
        top.to_voxel_id(materials),
    )
}

#[allow(clippy::too_many_arguments)]
fn classify_column_cover_loose(
    carve: RiverCarveSample,
    surface_vy: i32,
    bedrock_vy: &mut i32,
    slope: f32,
    grad_xz: (f32, f32),
    loose_thickness: f32,
    is_submerged: bool,
    traits: SampledHeatmapTraits,
    push_array: &PushArray,
    pos_xz: (f64, f64),
) -> (LooseMaterial, LooseMaterial) {
    if carve.in_channel && carve.carve_depth > 0.1 {
        if carve.river_slope >= 0.12 {
            return (LooseMaterial::Gravel, LooseMaterial::Gravel);
        }
        if carve.river_slope >= 0.025 {
            *bedrock_vy = (*bedrock_vy).min(surface_vy - 1);
            return (LooseMaterial::Gravel, LooseMaterial::Gravel);
        }
        *bedrock_vy = (*bedrock_vy).min(surface_vy - 2);
        return if traits.peat_deposit >= 0.55 {
            (LooseMaterial::Soil, LooseMaterial::Soil)
        } else {
            (LooseMaterial::Sand, LooseMaterial::Sand)
        };
    }

    if carve.on_shore {
        return if slope >= SHORE_GRAVEL_SLOPE {
            (LooseMaterial::Gravel, LooseMaterial::Gravel)
        } else {
            *bedrock_vy = (*bedrock_vy).min(surface_vy - 1);
            (LooseMaterial::Sand, LooseMaterial::Sand)
        };
    }

    if carve.bank_dist.is_finite()
        && carve.bank_water_y.is_finite()
        && carve.river_slope > RIVER_GRAVEL_BANK_SLOPE_MIN
        && carve.carved_surface_y - carve.bank_water_y <= RIVER_GRAVEL_BANK_MAX_HEIGHT_ABOVE_WATER
    {
        let slope_factor = ((carve.river_slope - RIVER_GRAVEL_BANK_SLOPE_MIN)
            / (RIVER_GRAVEL_BANK_SLOPE_FULL - RIVER_GRAVEL_BANK_SLOPE_MIN))
            .clamp(0.0, 1.0);
        let base_width = (0.75 + 0.15 * carve.bank_channel_half_width).clamp(1.0, 2.5);
        let jitter = river_bank_jitter(pos_xz.0, pos_xz.1) * 0.4;
        let gravel_width = ((base_width + jitter) * slope_factor).max(0.0);
        if carve.bank_dist <= gravel_width {
            return (LooseMaterial::Gravel, LooseMaterial::Gravel);
        }
    }

    let (subsurface, top) = classify_loose_cover_kind(
        carve.carved_surface_y,
        slope,
        grad_xz,
        loose_thickness,
        traits,
        push_array,
        pos_xz,
    );
    if is_submerged && top == LooseMaterial::Grass {
        (subsurface, subsurface)
    } else {
        (subsurface, top)
    }
}

fn river_bank_jitter(x: f64, z: f64) -> f32 {
    let n1 = value_noise_2d(x / 4.0, z / 4.0, 0x9E37_79B9);
    let n2 = value_noise_2d(x / 11.0, z / 11.0, 0x85EB_CA6B);
    n1 * 0.6 + n2 * 0.4
}

fn scree_jitter(x: f64, z: f64) -> f32 {
    let n1 = value_noise_2d(x / 6.0, z / 6.0, 0x517C_C1B7);
    let n2 = value_noise_2d(x / 17.0, z / 17.0, 0x27D4_EB2F);
    n1 * 0.6 + n2 * 0.4
}

fn value_noise_2d(x: f64, z: f64, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = (x - f64::from(ix)) as f32;
    let fz = (z - f64::from(iz)) as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let v00 = lattice_hash_2d(ix, iz, seed);
    let v10 = lattice_hash_2d(ix + 1, iz, seed);
    let v01 = lattice_hash_2d(ix, iz + 1, seed);
    let v11 = lattice_hash_2d(ix + 1, iz + 1, seed);

    let a = v00 + (v10 - v00) * ux;
    let b = v01 + (v11 - v01) * ux;
    a + (b - a) * uz
}

fn lattice_hash_2d(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iz as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 32767.5 - 1.0
}

fn classify_loose_cover_kind(
    surface_y: f32,
    slope: f32,
    grad_xz: (f32, f32),
    loose_thickness: f32,
    traits: SampledHeatmapTraits,
    push_array: &PushArray,
    pos_xz: (f64, f64),
) -> (LooseMaterial, LooseMaterial) {
    if loose_thickness > 0.0 && slope >= SCREE_APRON_MIN_SLOPE {
        let patch = scree_jitter(pos_xz.0, pos_xz.1);
        let max_thick = SCREE_APRON_MAX_THICKNESS * (0.55 + 0.55 * patch);
        if max_thick > 0.15 && loose_thickness <= max_thick {
            let ux = grad_xz.0 / slope;
            let uz = grad_xz.1 / slope;
            let p1 = push_array.sample(
                pos_xz.0 + f64::from(ux * SCREE_PROBE_DIST_NEAR),
                pos_xz.1 + f64::from(uz * SCREE_PROBE_DIST_NEAR),
            );
            let p2 = push_array.sample(
                pos_xz.0 + f64::from(ux * SCREE_PROBE_DIST_FAR),
                pos_xz.1 + f64::from(uz * SCREE_PROBE_DIST_FAR),
            );
            if p1.loose_thickness <= SCREE_BARE_ROCK_EPS
                && p2.loose_thickness <= SCREE_BARE_ROCK_EPS
            {
                return (LooseMaterial::Gravel, LooseMaterial::Gravel);
            }
        }
    }

    if surface_y < SANDY_FLAT_MAX_Y
        && slope < SANDY_FLAT_MAX_SLOPE
        && traits.soil_sandiness >= SANDY_FLAT_MIN_SANDINESS
        && traits.peat_deposit < SANDY_FLAT_MAX_PEAT
    {
        return (LooseMaterial::Sand, LooseMaterial::Sand);
    }

    (LooseMaterial::Soil, LooseMaterial::Grass)
}

pub(crate) fn sample_surface_material(
    x: f64,
    z: f64,
    terrain: &crate::TerrainSample,
    traits: SampledHeatmapTraits,
    push_array: &PushArray,
    geology: &Geology,
) -> SurfaceMaterial {
    let carved_surface_y = terrain.carve.carved_surface_y;
    let effective_bedrock_y = terrain.effective_bedrock_y;
    let surface_vy = (f64::from(carved_surface_y) / VOXEL_SIZE_METERS).floor() as i32;
    let mut bedrock_vy = (f64::from(effective_bedrock_y) / VOXEL_SIZE_METERS).floor() as i32;
    let loose_thickness = (carved_surface_y - effective_bedrock_y).max(0.0);
    let is_submerged =
        column_water_surface_y(terrain.carve).is_some_and(|wy| water_top_voxel_y(wy) > surface_vy);
    let (_, top_loose) = classify_column_cover_loose(
        terrain.carve,
        surface_vy,
        &mut bedrock_vy,
        terrain.push.slope(),
        (terrain.push.grad_x, terrain.push.grad_z),
        loose_thickness,
        is_submerged,
        traits,
        push_array,
        (x, z),
    );
    if surface_vy <= bedrock_vy {
        let y_center = (surface_vy as f32 + 0.5) * VOXEL_SIZE_METERS_F32;
        let province_id = geology.province_at(x, z);
        SurfaceMaterial::Bedrock(geology.sample_bedrock(
            x,
            y_center,
            z,
            terrain.push.strata_shift,
            province_id,
        ))
    } else {
        top_loose.to_surface_material()
    }
}

pub(crate) fn column_water_surface_y(carve: RiverCarveSample) -> Option<f32> {
    let mut water_y = carve.lake_water_y;
    if carve.in_channel
        && carve.river_water_y.is_finite()
        && carve.carved_surface_y < carve.river_water_y
    {
        water_y = Some(water_y.map_or(carve.river_water_y, |prev| prev.max(carve.river_water_y)));
    }
    water_y
}

pub(crate) fn water_top_voxel_y(water_y: f32) -> i32 {
    water_top_voxel_y_for_scale(water_y, VOXEL_SIZE_METERS)
}

fn water_top_voxel_y_for_scale(water_y: f32, voxel_size_meters: f64) -> i32 {
    ((f64::from(water_y) / voxel_size_meters).round() as i32) - 1
}

fn fill_chunk_from_profile(
    cy: i32,
    profile: &ColumnProfile,
    geology: &Geology,
    materials: &WorldGenMaterials,
    mode: ChunkGenMode,
    scratch: &mut [VoxelId],
) -> Option<Chunk> {
    let chunk_min_vy = cy * CHUNK_SIZE_I32;
    let chunk_max_vy = chunk_min_vy + CHUNK_SIZE_I32 - 1;
    if chunk_max_vy < profile.min_allowed_vy(mode) || chunk_min_vy > profile.max_top_vy {
        return None;
    }

    scratch.fill(VoxelId::AIR);
    let mut has_solid = false;
    let mut fluid_layer: Option<Box<FluidLayer>> = None;

    for lz in 0..CHUNK_SIZE {
        let row = lz * CHUNK_SIZE;
        for lx in 0..CHUNK_SIZE {
            let col = profile.samples[row + lx];
            if let Some(water_top_vy) = col.water_top_vy {
                let water_start_vy = (col.surface_vy + 1).max(chunk_min_vy);
                let water_end_vy = water_top_vy.min(chunk_max_vy);
                if water_start_vy <= water_end_vy {
                    let layer = fluid_layer.get_or_insert_with(|| Box::new(FluidLayer::new()));
                    for vy in water_start_vy..=water_end_vy {
                        let ly = (vy - chunk_min_vy) as u8;
                        layer.set(LocalVoxelCoord::new_unchecked(lx as u8, ly, lz as u8), true);
                    }
                }
            }

            let top_vy = col.surface_vy.min(chunk_max_vy);
            if top_vy < chunk_min_vy {
                continue;
            }

            let bedrock_top_vy = col.bedrock_vy.min(top_vy);
            if chunk_min_vy <= bedrock_top_vy {
                has_solid = true;
                let voxel_size_f32 = profile.level.voxel_size_meters_f32();
                for vy in chunk_min_vy..=bedrock_top_vy {
                    let y_center = (vy as f32 + 0.5) * voxel_size_f32;
                    let kind = geology.sample_bedrock(
                        col.x,
                        y_center,
                        col.z,
                        col.strata_shift,
                        col.province_id,
                    );
                    let ly = (vy - chunk_min_vy) as u8;
                    let idx = usize::from(
                        LocalVoxelCoord::new_unchecked(lx as u8, ly, lz as u8).to_index(),
                    );
                    scratch[idx] = materials.bedrock_id(kind);
                }
            }

            let loose_start_vy = (col.bedrock_vy + 1).max(chunk_min_vy);
            if loose_start_vy <= top_vy {
                has_solid = true;
                for vy in loose_start_vy..=top_vy {
                    let ly = (vy - chunk_min_vy) as u8;
                    let idx = usize::from(
                        LocalVoxelCoord::new_unchecked(lx as u8, ly, lz as u8).to_index(),
                    );
                    scratch[idx] = if vy == col.surface_vy {
                        col.loose_surface
                    } else {
                        col.loose_subsurface
                    };
                }
            }
        }
    }

    if !has_solid && fluid_layer.is_none() {
        return None;
    }

    let mut chunk = if has_solid {
        Chunk::from_voxels(scratch)
    } else {
        Chunk::new_empty()
    };
    chunk.fluids = fluid_layer;

    if chunk.voxels == ChunkStorage::Uniform(VoxelId::AIR) && chunk.fluids.is_none() {
        return None;
    }
    Some(chunk)
}
