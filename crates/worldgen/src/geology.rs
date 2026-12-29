use std::fmt;

use fastnoise_lite::{CellularReturnType, DomainWarpType, FastNoiseLite, FractalType, NoiseType};
use serde::{Deserialize, Serialize};

use crate::config::WorldGenConfig;
use crate::push_array::PushArray;
use crate::rng::WorldRng;

const POCKET_GRID_CELL_METERS: f32 = 2_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BedrockKind {
    Gneiss,
    Granite,
    Slate,
    Shale,
    Sandstone,
    Limestone,
    Marble,
    Porphyry,
}

impl BedrockKind {
    pub const fn voxel_name(self) -> &'static str {
        match self {
            Self::Gneiss => "gneiss",
            Self::Granite => "granite",
            Self::Slate => "slate",
            Self::Shale => "shale",
            Self::Sandstone => "sandstone",
            Self::Limestone => "limestone",
            Self::Marble => "marble",
            Self::Porphyry => "porphyry",
        }
    }

    pub const fn erodibility(self) -> f32 {
        match self {
            Self::Shale => 1.65,
            Self::Sandstone => 1.35,
            Self::Limestone => 1.25,
            Self::Slate => 0.95,
            Self::Marble => 0.90,
            Self::Gneiss => 0.80,
            Self::Granite => 0.72,
            Self::Porphyry => 0.68,
        }
    }

    pub const fn gorge_wall_slope(self) -> f32 {
        match self {
            Self::Shale => 0.60,
            Self::Slate => 0.85,
            Self::Limestone | Self::Marble => 0.90,
            Self::Sandstone | Self::Gneiss => 0.95,
            Self::Granite | Self::Porphyry => 1.05,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StratumLayer {
    pub kind: BedrockKind,
    pub thickness: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RockProvince {
    pub id: u8,
    pub basement: BedrockKind,
    pub cover_base_y: f32,
    pub strata: Vec<StratumLayer>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RarePocket {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub radius_xz: f32,
    pub radius_y: f32,
    pub kind: BedrockKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeologyData {
    pub provinces: Vec<RockProvince>,
    pub rare_pockets: Vec<RarePocket>,
}

#[derive(Clone)]
struct PocketGrid {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    dim: usize,
    cell_size: f32,
    origin: f32,
}

impl PocketGrid {
    fn build(pockets: &[RarePocket], world_size_meters: f32) -> Self {
        let origin = -world_size_meters * 0.5;
        let cell_size = POCKET_GRID_CELL_METERS;
        let dim = ((world_size_meters / cell_size).ceil() as usize).max(1);
        let cell_count = dim * dim;
        let mut counts = vec![0u32; cell_count];

        for pocket in pockets {
            let (x0, x1, z0, z1) = pocket_bounds(pocket, origin, cell_size, dim);
            for cz in z0..=z1 {
                let row = cz * dim;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                }
            }
        }

        let mut offsets = Vec::with_capacity(cell_count + 1);
        let mut total = 0u32;
        offsets.push(0);
        for &c in &counts {
            total += c;
            offsets.push(total);
        }

        let mut cursor = offsets[..cell_count].to_vec();
        let mut indices = vec![0u32; total as usize];
        for (idx, pocket) in pockets.iter().enumerate() {
            let idx_u32 = idx as u32;
            let (x0, x1, z0, z1) = pocket_bounds(pocket, origin, cell_size, dim);
            for cz in z0..=z1 {
                let row = cz * dim;
                for cx in x0..=x1 {
                    let cell = row + cx;
                    let dst = cursor[cell] as usize;
                    indices[dst] = idx_u32;
                    cursor[cell] += 1;
                }
            }
        }

        Self {
            offsets,
            indices,
            dim,
            cell_size,
            origin,
        }
    }

    fn cell_slice(&self, x: f32, z: f32) -> &[u32] {
        let max_cell = (self.dim - 1) as isize;
        let cx =
            (((x - self.origin) / self.cell_size).floor() as isize).clamp(0, max_cell) as usize;
        let cz =
            (((z - self.origin) / self.cell_size).floor() as isize).clamp(0, max_cell) as usize;
        let cell = cz * self.dim + cx;
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        &self.indices[start..end]
    }
}

fn pocket_bounds(
    pocket: &RarePocket,
    origin: f32,
    cell_size: f32,
    dim: usize,
) -> (usize, usize, usize, usize) {
    let max_cell = (dim - 1) as isize;
    let x0 = (((pocket.x - pocket.radius_xz - origin) / cell_size).floor() as isize)
        .clamp(0, max_cell) as usize;
    let x1 = (((pocket.x + pocket.radius_xz - origin) / cell_size).floor() as isize)
        .clamp(0, max_cell) as usize;
    let z0 = (((pocket.z - pocket.radius_xz - origin) / cell_size).floor() as isize)
        .clamp(0, max_cell) as usize;
    let z1 = (((pocket.z + pocket.radius_xz - origin) / cell_size).floor() as isize)
        .clamp(0, max_cell) as usize;
    (x0, x1, z0, z1)
}

pub struct Geology {
    data: GeologyData,
    pocket_grid: PocketGrid,
    province_warp: FastNoiseLite,
    province_cell: FastNoiseLite,
}

impl fmt::Debug for Geology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Geology")
            .field("provinces", &self.data.provinces.len())
            .field("rare_pockets", &self.data.rare_pockets.len())
            .finish_non_exhaustive()
    }
}

impl Geology {
    pub fn generate(config: &WorldGenConfig, push_array: &PushArray) -> Self {
        let mut rng = WorldRng::new(config.seed).fork(0x4745_4F4C_0002);
        let provinces = build_provinces();
        let temp_warp = build_province_warp(config.seed);
        let temp_cell = build_province_cell(config.seed);

        let area_km2 = (f64::from(config.world_size_meters) / 1000.0)
            * (f64::from(config.world_size_meters) / 1000.0);
        let target_marble = ((area_km2 * 0.012).round() as usize).clamp(4, 128);
        let target_porphyry = ((area_km2 * 0.004).round() as usize).clamp(2, 48);

        let half = config.half_size_meters() * 0.94;
        let mut rare_pockets = Vec::with_capacity(target_marble + target_porphyry);

        let mut attempts = 0usize;
        let mut marble_count = 0usize;
        while marble_count < target_marble && attempts < target_marble * 20 {
            attempts += 1;
            let x = rng.range_f32(-half, half);
            let z = rng.range_f32(-half, half);
            let prov_id = sample_province_id(&temp_warp, &temp_cell, provinces.len(), x, z);
            let basement = provinces[usize::from(prov_id)].basement;
            if basement == BedrockKind::Gneiss || basement == BedrockKind::Slate {
                let sample = push_array.sample(f64::from(x), f64::from(z));
                let y = sample.bedrock_y - rng.range_f32(2.0, 22.0);
                rare_pockets.push(RarePocket {
                    x,
                    y,
                    z,
                    radius_xz: rng.range_f32(35.0, 85.0),
                    radius_y: rng.range_f32(14.0, 32.0),
                    kind: BedrockKind::Marble,
                });
                marble_count += 1;
            }
        }

        attempts = 0;
        let mut porphyry_count = 0usize;
        while porphyry_count < target_porphyry && attempts < target_porphyry * 25 {
            attempts += 1;
            let x = rng.range_f32(-half, half);
            let z = rng.range_f32(-half, half);
            let sample = push_array.sample(f64::from(x), f64::from(z));
            if sample.strata_shift > 28.0 {
                let y = sample.bedrock_y - rng.range_f32(0.0, 16.0);
                rare_pockets.push(RarePocket {
                    x,
                    y,
                    z,
                    radius_xz: rng.range_f32(25.0, 60.0),
                    radius_y: rng.range_f32(18.0, 42.0),
                    kind: BedrockKind::Porphyry,
                });
                porphyry_count += 1;
            }
        }

        let data = GeologyData {
            provinces,
            rare_pockets,
        };
        Self::from_data(data, config)
    }

    pub fn from_data(data: GeologyData, config: &WorldGenConfig) -> Self {
        let pocket_grid = PocketGrid::build(&data.rare_pockets, config.world_size_meters as f32);
        let province_warp = build_province_warp(config.seed);
        let province_cell = build_province_cell(config.seed);
        Self {
            data,
            pocket_grid,
            province_warp,
            province_cell,
        }
    }

    pub fn data(&self) -> &GeologyData {
        &self.data
    }

    pub fn province_at(&self, x: f64, z: f64) -> u8 {
        sample_province_id(
            &self.province_warp,
            &self.province_cell,
            self.data.provinces.len(),
            x as f32,
            z as f32,
        )
    }

    pub fn province(&self, id: u8) -> &RockProvince {
        let idx = usize::from(id).min(self.data.provinces.len().saturating_sub(1));
        &self.data.provinces[idx]
    }

    pub fn sample_bedrock(
        &self,
        x: f64,
        y: f32,
        z: f64,
        strata_shift: f32,
        province_id: u8,
    ) -> BedrockKind {
        let px = x as f32;
        let pz = z as f32;

        for &idx in self.pocket_grid.cell_slice(px, pz) {
            let pocket = &self.data.rare_pockets[idx as usize];
            let dx = (px - pocket.x) / pocket.radius_xz;
            let dy = (y - pocket.y) / pocket.radius_y;
            let dz = (pz - pocket.z) / pocket.radius_xz;
            if dx * dx + dy * dy + dz * dz <= 1.0 {
                return pocket.kind;
            }
        }

        let prov = self.province(province_id);
        let y_strata = y - strata_shift;
        if y_strata < prov.cover_base_y {
            return prov.basement;
        }

        let mut cursor = prov.cover_base_y;
        for layer in &prov.strata {
            let top = cursor + layer.thickness;
            if y_strata < top {
                return layer.kind;
            }
            cursor = top;
        }

        prov.strata.last().map_or(prov.basement, |layer| layer.kind)
    }

    pub fn surface_bedrock(
        &self,
        x: f64,
        bedrock_y: f32,
        z: f64,
        strata_shift: f32,
        province_id: u8,
    ) -> BedrockKind {
        self.sample_bedrock(x, bedrock_y, z, strata_shift, province_id)
    }
}

fn build_province_warp(seed: u64) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed((seed ^ 0xA511_E9B3) as i32);
    noise.set_domain_warp_type(Some(DomainWarpType::OpenSimplex2));
    noise.set_domain_warp_amp(Some(3_200.0));
    noise.set_frequency(Some(0.00009));
    noise
}

fn build_province_cell(seed: u64) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed((seed ^ 0x5EED_C0DE) as i32);
    noise.set_noise_type(Some(NoiseType::Cellular));
    noise.set_cellular_return_type(Some(CellularReturnType::CellValue));
    noise.set_fractal_type(Some(FractalType::None));
    noise.set_frequency(Some(0.000_055));
    noise.set_cellular_jitter(Some(0.85));
    noise
}

fn sample_province_id(
    warp: &FastNoiseLite,
    cell: &FastNoiseLite,
    count: usize,
    x: f32,
    z: f32,
) -> u8 {
    let (wx, wz) = warp.domain_warp_2d(x, z);
    let raw = cell.get_noise_2d(wx, wz);
    let norm = f32::midpoint(raw, 1.0).clamp(0.0, 0.9999);
    (norm * count as f32) as u8
}

fn make_province(
    id: u8,
    basement: BedrockKind,
    cover_base_y: f32,
    layers: [(BedrockKind, f32); 3],
) -> RockProvince {
    RockProvince {
        id,
        basement,
        cover_base_y,
        strata: layers
            .into_iter()
            .map(|(kind, thickness)| StratumLayer { kind, thickness })
            .collect(),
    }
}

fn build_provinces() -> Vec<RockProvince> {
    vec![
        make_province(
            0,
            BedrockKind::Gneiss,
            -14.0,
            [
                (BedrockKind::Shale, 22.0),
                (BedrockKind::Sandstone, 26.0),
                (BedrockKind::Limestone, 24.0),
            ],
        ),
        make_province(
            1,
            BedrockKind::Granite,
            -8.0,
            [
                (BedrockKind::Sandstone, 30.0),
                (BedrockKind::Limestone, 22.0),
                (BedrockKind::Shale, 16.0),
            ],
        ),
        make_province(
            2,
            BedrockKind::Gneiss,
            -18.0,
            [
                (BedrockKind::Shale, 34.0),
                (BedrockKind::Shale, 24.0),
                (BedrockKind::Sandstone, 12.0),
            ],
        ),
        make_province(
            3,
            BedrockKind::Slate,
            -10.0,
            [
                (BedrockKind::Limestone, 32.0),
                (BedrockKind::Sandstone, 20.0),
                (BedrockKind::Limestone, 26.0),
            ],
        ),
        make_province(
            4,
            BedrockKind::Granite,
            -6.0,
            [
                (BedrockKind::Shale, 14.0),
                (BedrockKind::Sandstone, 34.0),
                (BedrockKind::Shale, 18.0),
            ],
        ),
        make_province(
            5,
            BedrockKind::Gneiss,
            -12.0,
            [
                (BedrockKind::Limestone, 18.0),
                (BedrockKind::Shale, 28.0),
                (BedrockKind::Sandstone, 24.0),
            ],
        ),
        make_province(
            6,
            BedrockKind::Slate,
            -16.0,
            [
                (BedrockKind::Sandstone, 24.0),
                (BedrockKind::Shale, 22.0),
                (BedrockKind::Limestone, 28.0),
            ],
        ),
        make_province(
            7,
            BedrockKind::Gneiss,
            -10.0,
            [
                (BedrockKind::Shale, 26.0),
                (BedrockKind::Limestone, 24.0),
                (BedrockKind::Sandstone, 22.0),
            ],
        ),
    ]
}
