use glam::IVec2;

use crate::lod::LodConfig;
use crate::voxel::VoxelId;

pub const CLIPMAP_TEX_SIZE: u32 = 256;
pub const CLIPMAP_GRID_CELLS: u32 = 248;
pub const CLIPMAP_RING_COUNT: usize = 3;
pub const CLIPMAP_BASE_SPACING_METERS: f32 = 16.0;
pub const CLIPMAP_WINDOW_MARGIN: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipmapConfig {
    pub inner_cutout_radius_meters: f32,
    pub bias_end_radius_meters: f32,
    pub outer_radius_meters: f32,
    pub vertical_bias_meters: f32,
    pub world_half_size_meters: f32,
}

impl ClipmapConfig {
    pub fn from_lod_config(lod: LodConfig, world_size_meters: u32) -> Self {
        Self {
            inner_cutout_radius_meters: (lod.lod2_radius_meters - 128.0).max(0.0),
            bias_end_radius_meters: lod.lod2_radius_meters + 256.0,
            outer_radius_meters: lod.far_horizon_radius_meters,
            vertical_bias_meters: -2.5,
            world_half_size_meters: world_size_meters as f32 * 0.5,
        }
    }

    pub const fn ring_scale_chunks(ring_index: usize) -> i32 {
        1 << ring_index
    }

    pub const fn ring_spacing_meters(ring_index: usize) -> f64 {
        (CLIPMAP_BASE_SPACING_METERS as f64) * (Self::ring_scale_chunks(ring_index) as f64)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ClipmapSample {
    pub height: f32,
    pub normal_unorm: [u8; 4],
    pub sub_voxels: [VoxelId; 4],
    pub water_coverage: u8,
    pub water_depth_dm: u16,
    pub in_world: bool,
}

impl ClipmapSample {
    pub fn dominant_voxel(self) -> VoxelId {
        let mut best_id = self.sub_voxels[0];
        let mut best_count = 0u8;
        for &id in &self.sub_voxels {
            let count = self.sub_voxels.iter().filter(|&&v| v == id).count() as u8;
            if count > best_count {
                best_count = count;
                best_id = id;
            }
        }
        best_id
    }
}

#[derive(Debug, Clone)]
pub struct ClipmapRectUpdate {
    pub tex_x: u32,
    pub tex_z: u32,
    pub width: u32,
    pub height: u32,
    pub samples: Vec<ClipmapSample>,
}

#[derive(Debug, Clone)]
pub struct ClipmapRingUpdate {
    pub ring_index: usize,
    pub origin: IVec2,
    pub rects: Vec<ClipmapRectUpdate>,
}
