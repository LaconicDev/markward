pub mod cache;
pub mod chunk_gen;
pub mod config;
pub mod geology;
pub mod heatmaps;
pub mod hydrology;
pub mod push_array;
pub mod rng;
pub mod storage;
pub mod water_table;

use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;

use glam::Vec3;
use markward_core::{
    Chunk, ChunkCoord, ClipmapSample, ColumnCoord, LodChunkCoord, LodColumnCoord, LodLevel, VoxelId,
};

pub use cache::{
    ColumnMeta, DEFAULT_SUBSURFACE_MARGIN_VOXELS, HeatmapCache, MIN_SURFACE_CRUST_VOXELS,
};
pub use chunk_gen::{ChunkGenMode, MissingMaterialError, SurfaceMaterial, WorldGenMaterials};
pub use config::{
    CoastEdge, CoastMode, ConfigError, DEFAULT_PUSH_SEGMENT_COUNT, DEFAULT_WORLD_SIZE_METERS,
    MAX_WORLD_SIZE_METERS, WorldGenConfig,
};
pub use geology::{BedrockKind, Geology, GeologyData, RarePocket, RockProvince, StratumLayer};
pub use heatmaps::{HEATMAP_CELL_METERS, HeatmapCell, HeatmapGrid, SampledHeatmapTraits};
pub use hydrology::{
    Hydrology, LAKE_CELL_METERS, LAKE_UNIT_METERS, MACRO_CELL_METERS, NO_LAKE, RiverCarveSample,
    RiverSegment, ShoreSegment,
};
pub use push_array::{PushArray, PushSample, PushSegment};
pub use rng::WorldRng;
pub use storage::{WORLD_FORMAT_VERSION, WorldStorageError};
pub use water_table::{WATER_TABLE_CELL_METERS, WATER_TABLE_UNIT_METERS, WaterTable};

#[derive(Debug, Clone, Copy)]
pub struct TerrainSample {
    pub push: PushSample,
    pub carve: RiverCarveSample,
    pub effective_bedrock_y: f32,
}

#[derive(Debug)]
pub struct WorldGenerator {
    config: WorldGenConfig,
    push_array: PushArray,
    geology: Geology,
    hydrology: Hydrology,
    water_table: WaterTable,
    heatmaps: HeatmapGrid,
    column_cache: HeatmapCache,
}

impl WorldGenerator {
    pub fn create(config: WorldGenConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let push_array = PushArray::generate(&config);
        let geology = Geology::generate(&config, &push_array);
        let hydrology = Hydrology::generate(&config, &push_array, &geology);
        let water_table = WaterTable::generate(&config, &push_array, &hydrology);
        let heatmaps =
            HeatmapGrid::generate(&config, &push_array, &geology, &water_table, &hydrology);

        Ok(Self {
            config,
            push_array,
            geology,
            hydrology,
            water_table,
            heatmaps,
            column_cache: HeatmapCache::new(),
        })
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<(), WorldStorageError> {
        storage::save_world(
            dir,
            &self.config,
            &self.push_array,
            &self.geology,
            &self.hydrology,
            &self.water_table,
            &self.heatmaps,
        )
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, WorldStorageError> {
        let (config, push_array, geology, hydrology, water_table, heatmaps) =
            storage::load_world(dir)?;
        Ok(Self {
            config,
            push_array,
            geology,
            hydrology,
            water_table,
            heatmaps,
            column_cache: HeatmapCache::new(),
        })
    }

    pub fn load_or_create(
        dir: &Path,
        config: WorldGenConfig,
        force_new: bool,
    ) -> Result<Self, WorldStorageError> {
        if !force_new && storage::world_exists(dir) {
            return Self::load_from_dir(dir);
        }
        let generator = Self::create(config)?;
        generator.save_to_dir(dir)?;
        Ok(generator)
    }

    pub fn config(&self) -> &WorldGenConfig {
        &self.config
    }

    pub fn push_array(&self) -> &PushArray {
        &self.push_array
    }

    pub fn geology(&self) -> &Geology {
        &self.geology
    }

    pub fn hydrology(&self) -> &Hydrology {
        &self.hydrology
    }

    pub fn water_table(&self) -> &WaterTable {
        &self.water_table
    }

    pub fn heatmaps(&self) -> &HeatmapGrid {
        &self.heatmaps
    }

    pub fn column_cache(&self) -> &HeatmapCache {
        &self.column_cache
    }

    pub fn sample_push(&self, x: f64, z: f64) -> PushSample {
        self.push_array.sample(x, z)
    }

    pub fn sample_terrain(&self, x: f64, z: f64) -> TerrainSample {
        let push = self.push_array.sample(x, z);
        let carve = self.hydrology.sample(x, z, push.surface_y);
        let effective_bedrock_y = chunk_gen::effective_bedrock_y(
            push.bedrock_y,
            carve.carved_surface_y,
            carve.headwall_loose_scale,
        );
        TerrainSample {
            push,
            carve,
            effective_bedrock_y,
        }
    }

    pub fn sample_groundwater_y(&self, x: f64, z: f64) -> f32 {
        self.water_table.sample_groundwater_y(x, z)
    }

    pub fn sample_traits(
        &self,
        x: f64,
        z: f64,
        surface_y: f32,
        groundwater_y: f32,
    ) -> SampledHeatmapTraits {
        self.heatmaps.sample(x, z, surface_y, groundwater_y)
    }

    pub fn sample_bedrock(
        &self,
        x: f64,
        y: f32,
        z: f64,
        strata_shift: f32,
        province_id: u8,
    ) -> BedrockKind {
        self.geology
            .sample_bedrock(x, y, z, strata_shift, province_id)
    }

    pub fn sample_surface_material(
        &self,
        x: f64,
        z: f64,
        terrain: &TerrainSample,
        traits: SampledHeatmapTraits,
    ) -> SurfaceMaterial {
        chunk_gen::sample_surface_material(x, z, terrain, traits, &self.push_array, &self.geology)
    }

    pub fn sample_horizon(
        &self,
        x: f64,
        z: f64,
        spacing_meters: f64,
        materials: &WorldGenMaterials,
    ) -> ClipmapSample {
        if !self.config.contains_world_xz(x, z) {
            return ClipmapSample {
                height: 0.0,
                normal_unorm: [128, 255, 128, 0],
                sub_voxels: [VoxelId::AIR; 4],
                water_coverage: 0,
                water_depth_dm: 0,
                in_world: false,
            };
        }

        let center_terrain = self.sample_terrain(x, z);
        let center_carved_y = center_terrain.carve.carved_surface_y;
        let center_height = chunk_gen::column_water_surface_y(center_terrain.carve)
            .map_or(center_carved_y, |wy| wy.max(center_carved_y));

        let min_b = f64::from(self.config.min_bound_meters());
        let max_b = f64::from(self.config.max_bound_meters()) - 1e-3;
        let q = spacing_meters * 0.25;
        let offsets = [(-q, -q), (q, -q), (-q, q), (q, q)];

        let mut sub_voxels = [VoxelId::AIR; 4];
        let mut sub_heights = [0.0_f32; 4];
        let mut any_carved = center_terrain.carve.carve_depth > 0.01;
        let mut push_grad_x_sum = 0.0_f32;
        let mut push_grad_z_sum = 0.0_f32;
        let mut water_weight_sum = 0.0_f32;
        let mut weighted_depth_sum = 0.0_f32;

        for (i, (ox, oz)) in offsets.into_iter().enumerate() {
            let sx = (x + ox).clamp(min_b, max_b);
            let sz = (z + oz).clamp(min_b, max_b);
            let t = self.sample_terrain(sx, sz);
            let carved_y = t.carve.carved_surface_y;
            sub_heights[i] = carved_y;
            any_carved |= t.carve.carve_depth > 0.01;
            push_grad_x_sum += t.push.grad_x;
            push_grad_z_sum += t.push.grad_z;

            let gw_y = self.sample_groundwater_y(sx, sz);
            let traits = self.sample_traits(sx, sz, carved_y, gw_y);
            let surface_mat = self.sample_surface_material(sx, sz, &t, traits);
            sub_voxels[i] = materials.surface_voxel_id(surface_mat);

            let lake_depth = t
                .carve
                .lake_water_y
                .map_or(0.0, |wy| (wy - carved_y).max(0.0));
            let river_depth = if t.carve.in_channel
                && t.carve.river_water_y.is_finite()
                && t.carve.river_water_y > carved_y
            {
                t.carve.river_water_y - carved_y
            } else {
                0.0
            };

            let (sub_w, sub_depth) = if lake_depth > 0.0 {
                (1.0_f32, lake_depth.max(river_depth))
            } else if river_depth > 0.0 {
                let channel_width = 2.0 * t.carve.bank_channel_half_width;
                let ratio = channel_width / (spacing_meters as f32);
                (smoothstep_f32(0.25, 0.85, ratio), river_depth)
            } else {
                (0.0_f32, 0.0_f32)
            };

            water_weight_sum += sub_w;
            weighted_depth_sum += sub_depth * sub_w;
        }

        let water_cov = (water_weight_sum * 0.25).clamp(0.0, 1.0);
        let water_coverage = (water_cov * 255.0).round().clamp(0.0, 255.0) as u8;
        let water_depth_dm = if water_weight_sum > 1e-4 {
            ((weighted_depth_sum / water_weight_sum) * 10.0)
                .round()
                .clamp(1.0, f32::from(u16::MAX)) as u16
        } else {
            0
        };

        let land_n = if any_carved {
            let span_x =
                ((x + q).clamp(min_b, max_b) - (x - q).clamp(min_b, max_b)).max(1e-3) as f32;
            let span_z =
                ((z + q).clamp(min_b, max_b) - (z - q).clamp(min_b, max_b)).max(1e-3) as f32;
            let grad_x = ((sub_heights[1] + sub_heights[3]) - (sub_heights[0] + sub_heights[2]))
                / (2.0 * span_x);
            let grad_z = ((sub_heights[2] + sub_heights[3]) - (sub_heights[0] + sub_heights[1]))
                / (2.0 * span_z);
            Vec3::new(-grad_x, 1.0, -grad_z).normalize()
        } else {
            Vec3::new(-(push_grad_x_sum * 0.25), 1.0, -(push_grad_z_sum * 0.25)).normalize()
        };

        let n = land_n.lerp(Vec3::Y, water_cov).normalize();

        ClipmapSample {
            height: center_height,
            normal_unorm: [
                pack_snorm_to_u8(n.x),
                pack_snorm_to_u8(n.y),
                pack_snorm_to_u8(n.z),
                water_coverage,
            ],
            sub_voxels,
            water_coverage,
            water_depth_dm,
            in_world: true,
        }
    }

    pub fn column_meta(&self, coord: ColumnCoord) -> Arc<ColumnMeta> {
        self.column_cache.get_or_compute(
            coord,
            &self.push_array,
            &self.hydrology,
            &self.water_table,
            &self.heatmaps,
        )
    }

    pub fn contains_column(&self, column: ColumnCoord) -> bool {
        chunk_gen::contains_column(&self.config, column)
    }

    pub fn contains_lod_column(&self, column: LodColumnCoord) -> bool {
        chunk_gen::contains_lod_column(&self.config, column)
    }

    pub fn active_chunk_y_range(
        &self,
        column: ColumnCoord,
        subsurface_margin_voxels: i32,
    ) -> Option<RangeInclusive<i32>> {
        if !self.contains_column(column) {
            return None;
        }
        Some(
            self.column_meta(column)
                .active_chunk_y_range(subsurface_margin_voxels),
        )
    }

    pub fn generate_chunk(
        &self,
        coord: ChunkCoord,
        materials: &WorldGenMaterials,
        mode: ChunkGenMode,
    ) -> Option<Chunk> {
        let column_meta = self.column_meta(coord.to_column());
        let ctx = chunk_gen::ChunkGenContext {
            config: &self.config,
            push_array: &self.push_array,
            geology: &self.geology,
            hydrology: &self.hydrology,
            water_table: &self.water_table,
            heatmaps: &self.heatmaps,
            materials,
        };
        chunk_gen::generate_chunk(coord, &ctx, &column_meta, mode)
    }

    pub fn generate_column(
        &self,
        column: ColumnCoord,
        materials: &WorldGenMaterials,
        subsurface_margin_voxels: i32,
    ) -> Vec<(ChunkCoord, Chunk)> {
        let ctx = chunk_gen::ChunkGenContext {
            config: &self.config,
            push_array: &self.push_array,
            geology: &self.geology,
            hydrology: &self.hydrology,
            water_table: &self.water_table,
            heatmaps: &self.heatmaps,
            materials,
        };
        chunk_gen::generate_column(column, &ctx, subsurface_margin_voxels)
    }

    pub fn generate_lod_chunk(
        &self,
        coord: LodChunkCoord,
        materials: &WorldGenMaterials,
        mode: ChunkGenMode,
    ) -> Option<Chunk> {
        if coord.level == LodLevel::Lod0 {
            return self.generate_chunk(ChunkCoord(coord.coord), materials, mode);
        }
        let ctx = chunk_gen::ChunkGenContext {
            config: &self.config,
            push_array: &self.push_array,
            geology: &self.geology,
            hydrology: &self.hydrology,
            water_table: &self.water_table,
            heatmaps: &self.heatmaps,
            materials,
        };
        chunk_gen::generate_lod_chunk(coord, &ctx, mode)
    }

    pub fn generate_lod_column(
        &self,
        column: LodColumnCoord,
        materials: &WorldGenMaterials,
        subsurface_margin_voxels: i32,
    ) -> Vec<(LodChunkCoord, Chunk)> {
        let ctx = chunk_gen::ChunkGenContext {
            config: &self.config,
            push_array: &self.push_array,
            geology: &self.geology,
            hydrology: &self.hydrology,
            water_table: &self.water_table,
            heatmaps: &self.heatmaps,
            materials,
        };
        chunk_gen::generate_lod_column(column, &ctx, subsurface_margin_voxels)
    }
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn pack_snorm_to_u8(v: f32) -> u8 {
    ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
}
