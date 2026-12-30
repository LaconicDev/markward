use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::{Arc, RwLock};

use markward_core::{CHUNK_SIZE_I32, CHUNK_SIZE_METERS, ColumnCoord, VOXEL_SIZE_METERS};

use crate::chunk_gen::{column_water_surface_y, water_top_voxel_y};
use crate::heatmaps::{HeatmapGrid, SampledHeatmapTraits};
use crate::hydrology::Hydrology;
use crate::push_array::PushArray;
use crate::water_table::WaterTable;

pub const DEFAULT_SUBSURFACE_MARGIN_VOXELS: i32 = 4;
pub const MIN_SURFACE_CRUST_VOXELS: i32 = 2;

#[derive(Debug, Clone)]
pub struct ColumnMeta {
    pub coord: ColumnCoord,
    pub min_surface_y: f32,
    pub max_surface_y: f32,
    pub min_bedrock_y: f32,
    pub max_bedrock_y: f32,
    pub min_groundwater_y: f32,
    pub max_groundwater_y: f32,
    pub min_surface_voxel_y: i32,
    pub max_surface_voxel_y: i32,
    pub max_water_voxel_y: Option<i32>,
    pub min_groundwater_voxel_y: i32,
    pub traits: SampledHeatmapTraits,
}

impl ColumnMeta {
    pub fn hard_floor_voxel_y(&self) -> i32 {
        self.min_groundwater_voxel_y
            .min(self.min_surface_voxel_y - MIN_SURFACE_CRUST_VOXELS)
    }

    pub fn max_active_voxel_y(&self) -> i32 {
        self.max_water_voxel_y
            .map_or(self.max_surface_voxel_y, |w| {
                self.max_surface_voxel_y.max(w)
            })
    }

    pub fn active_chunk_y_range(&self, subsurface_margin_voxels: i32) -> RangeInclusive<i32> {
        let margin = subsurface_margin_voxels.max(0);
        let hard_floor_voxel_y = self.hard_floor_voxel_y();
        let min_voxel_y = (self.min_surface_voxel_y - margin).max(hard_floor_voxel_y);
        let max_voxel_y = self.max_active_voxel_y();
        let min_cy = min_voxel_y.div_euclid(CHUNK_SIZE_I32);
        let max_cy = max_voxel_y.div_euclid(CHUNK_SIZE_I32).max(min_cy);
        min_cy..=max_cy
    }

    pub fn groundwater_chunk_y_range(&self) -> RangeInclusive<i32> {
        let min_cy = self.hard_floor_voxel_y().div_euclid(CHUNK_SIZE_I32);
        let max_cy = self
            .max_active_voxel_y()
            .div_euclid(CHUNK_SIZE_I32)
            .max(min_cy);
        min_cy..=max_cy
    }
}

#[derive(Debug, Default)]
pub struct HeatmapCache {
    columns: RwLock<HashMap<ColumnCoord, Arc<ColumnMeta>>>,
}

impl HeatmapCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, coord: ColumnCoord) -> Option<Arc<ColumnMeta>> {
        self.columns
            .read()
            .expect("heatmap cache read lock poisoned")
            .get(&coord)
            .cloned()
    }

    pub fn get_or_compute(
        &self,
        coord: ColumnCoord,
        push_array: &PushArray,
        hydrology: &Hydrology,
        water_table: &WaterTable,
        heatmaps: &HeatmapGrid,
    ) -> Arc<ColumnMeta> {
        if let Some(existing) = self.get(coord) {
            return existing;
        }

        let computed = Arc::new(compute_column_meta(
            coord,
            push_array,
            hydrology,
            water_table,
            heatmaps,
        ));
        let mut guard = self
            .columns
            .write()
            .expect("heatmap cache write lock poisoned");
        guard
            .entry(coord)
            .or_insert_with(|| Arc::clone(&computed))
            .clone()
    }

    pub fn remove(&self, coord: ColumnCoord) -> Option<Arc<ColumnMeta>> {
        self.columns
            .write()
            .expect("heatmap cache write lock poisoned")
            .remove(&coord)
    }

    pub fn clear(&self) {
        self.columns
            .write()
            .expect("heatmap cache write lock poisoned")
            .clear();
    }

    pub fn len(&self) -> usize {
        self.columns
            .read()
            .expect("heatmap cache read lock poisoned")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn compute_column_meta(
    coord: ColumnCoord,
    push_array: &PushArray,
    hydrology: &Hydrology,
    water_table: &WaterTable,
    heatmaps: &HeatmapGrid,
) -> ColumnMeta {
    let base_x = f64::from(coord.0.x) * CHUNK_SIZE_METERS;
    let base_z = f64::from(coord.0.y) * CHUNK_SIZE_METERS;
    let step = CHUNK_SIZE_METERS / 4.0;

    let mut min_surface_y = f32::INFINITY;
    let mut max_surface_y = f32::NEG_INFINITY;
    let mut min_bedrock_y = f32::INFINITY;
    let mut max_bedrock_y = f32::NEG_INFINITY;
    let mut min_groundwater_y = f32::INFINITY;
    let mut max_groundwater_y = f32::NEG_INFINITY;
    let mut max_water_voxel_y: Option<i32> = None;

    for sz in 0..=4 {
        let z = base_z + f64::from(sz) * step;
        for sx in 0..=4 {
            let x = base_x + f64::from(sx) * step;
            let push = push_array.sample(x, z);
            let carve = hydrology.sample(x, z, push.surface_y);
            let carved_surface_y = carve.carved_surface_y;
            let effective_bedrock_y = crate::chunk_gen::effective_bedrock_y(
                push.bedrock_y,
                carved_surface_y,
                carve.headwall_loose_scale,
            );
            let gw = water_table.sample_groundwater_y(x, z);

            min_surface_y = min_surface_y.min(carved_surface_y);
            max_surface_y = max_surface_y.max(carved_surface_y);
            min_bedrock_y = min_bedrock_y.min(effective_bedrock_y);
            max_bedrock_y = max_bedrock_y.max(effective_bedrock_y);
            min_groundwater_y = min_groundwater_y.min(gw);
            max_groundwater_y = max_groundwater_y.max(gw);

            if let Some(wy) = column_water_surface_y(carve) {
                let w_vy = water_top_voxel_y(wy);
                max_water_voxel_y = Some(max_water_voxel_y.map_or(w_vy, |prev| prev.max(w_vy)));
            }
        }
    }

    let center_x = base_x + CHUNK_SIZE_METERS * 0.5;
    let center_z = base_z + CHUNK_SIZE_METERS * 0.5;
    let center_push = push_array.sample(center_x, center_z);
    let center_surface_y = hydrology
        .sample(center_x, center_z, center_push.surface_y)
        .carved_surface_y;
    let center_gw = water_table.sample_groundwater_y(center_x, center_z);
    let traits = heatmaps.sample(center_x, center_z, center_surface_y, center_gw);

    let min_surface_voxel_y = (f64::from(min_surface_y) / VOXEL_SIZE_METERS).floor() as i32;
    let max_surface_voxel_y = (f64::from(max_surface_y) / VOXEL_SIZE_METERS).floor() as i32;
    let min_groundwater_voxel_y = (f64::from(min_groundwater_y) / VOXEL_SIZE_METERS).floor() as i32;

    ColumnMeta {
        coord,
        min_surface_y,
        max_surface_y,
        min_bedrock_y,
        max_bedrock_y,
        min_groundwater_y,
        max_groundwater_y,
        min_surface_voxel_y,
        max_surface_voxel_y,
        max_water_voxel_y,
        min_groundwater_voxel_y,
        traits,
    }
}
