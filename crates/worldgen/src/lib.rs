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

use markward_core::{Chunk, ChunkCoord, ColumnCoord};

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
        let effective_bedrock_y = push.bedrock_y.min(carve.carved_surface_y);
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
        chunk_gen::sample_surface_material(x, z, terrain, traits, &self.geology)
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
}
