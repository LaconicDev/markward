use bytemuck::{Pod, Zeroable};
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

use crate::config::WorldGenConfig;
use crate::geology::{BedrockKind, Geology};
use crate::hydrology::Hydrology;
use crate::push_array::PushArray;
use crate::water_table::WaterTable;

pub const HEATMAP_CELL_METERS: u32 = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct HeatmapCell {
    pub rock_province: u8,
    pub soil_sandiness: u8,
    pub clay_deposit: u8,
    pub peat_deposit: u8,
    pub fertility: u8,
    pub moisture_bias: u8,
}

const _: () = assert!(std::mem::size_of::<HeatmapCell>() == 6);

#[derive(Debug, Clone, Copy, Default)]
pub struct SampledHeatmapTraits {
    pub rock_province: u8,
    pub soil_sandiness: f32,
    pub clay_deposit: f32,
    pub peat_deposit: f32,
    pub fertility: f32,
    pub moisture_bias: f32,
    pub moisture: f32,
}

#[derive(Debug, Clone)]
pub struct HeatmapGrid {
    dim: usize,
    world_size_meters: f32,
    cells: Vec<HeatmapCell>,
}

impl HeatmapGrid {
    pub fn generate(
        config: &WorldGenConfig,
        push_array: &PushArray,
        geology: &Geology,
        water_table: &WaterTable,
        hydrology: &Hydrology,
    ) -> Self {
        let dim = (config.world_size_meters / HEATMAP_CELL_METERS) as usize;
        let world_size_meters = config.world_size_meters as f32;
        let origin = -world_size_meters * 0.5;
        let step = HEATMAP_CELL_METERS as f32;

        let drift_noise = build_fbm_noise(config.seed ^ 0xD21F_0001, 0.00022, 3);
        let moisture_noise = build_fbm_noise(config.seed ^ 0x4D4F_4953, 0.00014, 3);

        let mut cells = vec![HeatmapCell::default(); dim * dim];
        cells.par_chunks_mut(dim).enumerate().for_each(|(cz, row)| {
            let pz = origin + (cz as f32 + 0.5) * step;
            let z = f64::from(pz);
            for (cx, cell) in row.iter_mut().enumerate() {
                let px = origin + (cx as f32 + 0.5) * step;
                let x = f64::from(px);

                let push = push_array.sample(x, z);
                let carve = hydrology.sample(x, z, push.surface_y);
                let carved_y = carve.carved_surface_y;
                let gw = water_table.sample_groundwater_y(x, z);
                let depth_to_water = carved_y - gw;
                let slope = push.slope();

                let prov_id = geology.province_at(x, z);
                let parent_rock =
                    geology.surface_bedrock(x, push.bedrock_y, z, push.strata_shift, prov_id);

                let drift = norm_noise(drift_noise.get_noise_2d(px, pz));
                let rain = norm_noise(moisture_noise.get_noise_2d(px, pz));

                let (base_sand, base_clay, base_fert) = match parent_rock {
                    BedrockKind::Sandstone => (0.72, 0.14, 0.42),
                    BedrockKind::Shale => (0.18, 0.72, 0.48),
                    BedrockKind::Limestone => (0.28, 0.34, 0.78),
                    BedrockKind::Granite => (0.48, 0.22, 0.34),
                    BedrockKind::Gneiss => (0.42, 0.26, 0.38),
                    BedrockKind::Slate => (0.26, 0.40, 0.44),
                    BedrockKind::Marble => (0.30, 0.30, 0.68),
                    BedrockKind::Porphyry => (0.44, 0.24, 0.36),
                };

                let lowland = 1.0 - ((carved_y - 4.0) / 36.0).clamp(0.0, 1.0);
                let flat = 1.0 - (slope / 0.35).clamp(0.0, 1.0);
                let shallow_water = 1.0 - (depth_to_water / 2.2).clamp(0.0, 1.0);
                let alluvial_bonus = if carve.carve_depth > 0.5 || carve.on_shore {
                    0.12
                } else {
                    0.0
                };

                let sandiness = (base_sand * 0.75 + drift * 0.25).clamp(0.0, 1.0);
                let clay = (base_clay * 0.60
                    + lowland * flat * 0.35
                    + (1.0 - drift) * 0.10
                    + alluvial_bonus)
                    .clamp(0.0, 1.0);
                let peat = (shallow_water * flat * (0.65 + 0.35 * rain)).clamp(0.0, 1.0);
                let fertility =
                    (base_fert * 0.60 + lowland * flat * 0.30 + drift * 0.10 + alluvial_bonus)
                        .clamp(0.0, 1.0);
                let moisture_bias = (rain * 0.75 + lowland * 0.25
                    - (carved_y / 220.0).clamp(0.0, 0.25))
                .clamp(0.0, 1.0);

                *cell = HeatmapCell {
                    rock_province: prov_id,
                    soil_sandiness: to_u8(sandiness),
                    clay_deposit: to_u8(clay),
                    peat_deposit: to_u8(peat),
                    fertility: to_u8(fertility),
                    moisture_bias: to_u8(moisture_bias),
                };
            }
        });

        Self {
            dim,
            world_size_meters,
            cells,
        }
    }

    pub fn from_cells(cells: Vec<HeatmapCell>, world_size_meters: f32) -> Self {
        let dim = (world_size_meters as u32 / HEATMAP_CELL_METERS) as usize;
        Self {
            dim,
            world_size_meters,
            cells,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn cells(&self) -> &[HeatmapCell] {
        &self.cells
    }

    pub fn sample(
        &self,
        x: f64,
        z: f64,
        surface_y: f32,
        groundwater_y: f32,
    ) -> SampledHeatmapTraits {
        let origin = -self.world_size_meters * 0.5;
        let step = HEATMAP_CELL_METERS as f32;
        let fx = ((x as f32 - origin) / step) - 0.5;
        let fz = ((z as f32 - origin) / step) - 0.5;

        let max_idx = (self.dim - 1) as isize;
        let x0 = (fx.floor() as isize).clamp(0, max_idx) as usize;
        let z0 = (fz.floor() as isize).clamp(0, max_idx) as usize;
        let x1 = (x0 + 1).min(self.dim - 1);
        let z1 = (z0 + 1).min(self.dim - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let c00 = self.cells[z0 * self.dim + x0];
        let c10 = self.cells[z0 * self.dim + x1];
        let c01 = self.cells[z1 * self.dim + x0];
        let c11 = self.cells[z1 * self.dim + x1];

        let nx = (fx.round() as isize).clamp(0, max_idx) as usize;
        let nz = (fz.round() as isize).clamp(0, max_idx) as usize;
        let rock_province = self.cells[nz * self.dim + nx].rock_province;

        let soil_sandiness = bilerp_u8(
            c00.soil_sandiness,
            c10.soil_sandiness,
            c01.soil_sandiness,
            c11.soil_sandiness,
            tx,
            tz,
        );
        let clay_deposit = bilerp_u8(
            c00.clay_deposit,
            c10.clay_deposit,
            c01.clay_deposit,
            c11.clay_deposit,
            tx,
            tz,
        );
        let peat_deposit = bilerp_u8(
            c00.peat_deposit,
            c10.peat_deposit,
            c01.peat_deposit,
            c11.peat_deposit,
            tx,
            tz,
        );
        let fertility = bilerp_u8(
            c00.fertility,
            c10.fertility,
            c01.fertility,
            c11.fertility,
            tx,
            tz,
        );
        let moisture_bias = bilerp_u8(
            c00.moisture_bias,
            c10.moisture_bias,
            c01.moisture_bias,
            c11.moisture_bias,
            tx,
            tz,
        );

        let depth_to_water = surface_y - groundwater_y;
        let table_wetness = 1.0 - (depth_to_water / 3.5).clamp(0.0, 1.0);
        let moisture = (table_wetness * 0.72 + moisture_bias * 0.28).clamp(0.0, 1.0);

        SampledHeatmapTraits {
            rock_province,
            soil_sandiness,
            clay_deposit,
            peat_deposit,
            fertility,
            moisture_bias,
            moisture,
        }
    }
}

fn build_fbm_noise(seed: u64, freq: f32, octaves: i32) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(seed as i32);
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_fractal_type(Some(FractalType::FBm));
    noise.set_fractal_octaves(Some(octaves));
    noise.set_frequency(Some(freq));
    noise
}

fn norm_noise(v: f32) -> f32 {
    f32::midpoint(v, 1.0).clamp(0.0, 1.0)
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn bilerp_u8(v00: u8, v10: u8, v01: u8, v11: u8, tx: f32, tz: f32) -> f32 {
    let a = f32::from(v00) + (f32::from(v10) - f32::from(v00)) * tx;
    let b = f32::from(v01) + (f32::from(v11) - f32::from(v01)) * tx;
    ((a + (b - a) * tz) / 255.0).clamp(0.0, 1.0)
}
