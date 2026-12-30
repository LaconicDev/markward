use rayon::prelude::*;

use crate::config::{CoastEdge, CoastMode, WorldGenConfig};
use crate::hydrology::Hydrology;
use crate::push_array::PushArray;

pub const WATER_TABLE_CELL_METERS: u32 = 64;
pub const WATER_TABLE_UNIT_METERS: f32 = 0.1;

struct GridLevel {
    dim: usize,
    surface: Vec<f32>,
    heads: Vec<f32>,
    pinned: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct WaterTable {
    dim: usize,
    world_size_meters: f32,
    cells: Vec<i16>,
}

impl WaterTable {
    pub fn generate(
        config: &WorldGenConfig,
        push_array: &PushArray,
        hydrology: &Hydrology,
    ) -> Self {
        let dim = (config.world_size_meters / WATER_TABLE_CELL_METERS) as usize;
        let world_size_meters = config.world_size_meters as f32;
        let river_pin = build_river_pin_grid(dim, world_size_meters, hydrology);

        let mut levels = vec![build_base_level(
            dim,
            world_size_meters,
            config.coast_mode,
            push_array,
            hydrology,
            &river_pin,
        )];
        while levels.last().is_some_and(|lvl| lvl.dim > 128) {
            let next = downsample_level(levels.last().unwrap());
            levels.push(next);
        }

        let coarsest_idx = levels.len() - 1;
        {
            let lvl = &mut levels[coarsest_idx];
            relax_red_black(lvl.dim, &lvl.surface, &mut lvl.heads, &lvl.pinned, 40, 0.04);
        }

        for lvl_idx in (0..coarsest_idx).rev() {
            let coarse_dim = levels[lvl_idx + 1].dim;
            let coarse_heads = levels[lvl_idx + 1].heads.clone();
            let fine = &mut levels[lvl_idx];
            prolongate_level(coarse_dim, &coarse_heads, fine);
            let passes = if lvl_idx == 0 { 16 } else { 20 };
            relax_red_black(
                fine.dim,
                &fine.surface,
                &mut fine.heads,
                &fine.pinned,
                passes,
                0.03,
            );
        }

        let cells = levels[0]
            .heads
            .par_iter()
            .map(|&h| {
                let decimeters = (h / WATER_TABLE_UNIT_METERS).round();
                decimeters.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
            })
            .collect();

        Self {
            dim,
            world_size_meters,
            cells,
        }
    }

    pub fn from_cells(cells: Vec<i16>, world_size_meters: f32) -> Self {
        let dim = (world_size_meters as u32 / WATER_TABLE_CELL_METERS) as usize;
        Self {
            dim,
            world_size_meters,
            cells,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn cells(&self) -> &[i16] {
        &self.cells
    }

    pub fn sample_groundwater_y(&self, x: f64, z: f64) -> f32 {
        let origin = -self.world_size_meters * 0.5;
        let step = WATER_TABLE_CELL_METERS as f32;
        let fx = ((x as f32 - origin) / step) - 0.5;
        let fz = ((z as f32 - origin) / step) - 0.5;

        let max_idx = (self.dim - 1) as isize;
        let x0 = (fx.floor() as isize).clamp(0, max_idx) as usize;
        let z0 = (fz.floor() as isize).clamp(0, max_idx) as usize;
        let x1 = (x0 + 1).min(self.dim - 1);
        let z1 = (z0 + 1).min(self.dim - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let h00 = f32::from(self.cells[z0 * self.dim + x0]) * WATER_TABLE_UNIT_METERS;
        let h10 = f32::from(self.cells[z0 * self.dim + x1]) * WATER_TABLE_UNIT_METERS;
        let h01 = f32::from(self.cells[z1 * self.dim + x0]) * WATER_TABLE_UNIT_METERS;
        let h11 = f32::from(self.cells[z1 * self.dim + x1]) * WATER_TABLE_UNIT_METERS;

        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    }

    pub fn relax_region(
        &mut self,
        bounds: [usize; 4],
        pinned: &[bool],
        pinned_heads: &[f32],
        iterations: usize,
    ) {
        let x0 = bounds[0].max(1);
        let z0 = bounds[1].max(1);
        let x1 = bounds[2].min(self.dim.saturating_sub(2));
        let z1 = bounds[3].min(self.dim.saturating_sub(2));
        if x0 > x1 || z0 > z1 {
            return;
        }

        let mut heads: Vec<f32> = self
            .cells
            .iter()
            .map(|&v| f32::from(v) * WATER_TABLE_UNIT_METERS)
            .collect();

        for (idx, &is_pin) in pinned.iter().enumerate() {
            if is_pin {
                heads[idx] = pinned_heads[idx];
            }
        }

        for _ in 0..iterations {
            for parity in 0..2 {
                for cz in z0..=z1 {
                    let row = cz * self.dim;
                    for cx in x0..=x1 {
                        if (cx + cz) % 2 != parity {
                            continue;
                        }
                        let idx = row + cx;
                        if pinned[idx] {
                            continue;
                        }
                        let avg = 0.25
                            * (heads[idx - 1]
                                + heads[idx + 1]
                                + heads[idx - self.dim]
                                + heads[idx + self.dim]);
                        heads[idx] = avg;
                    }
                }
            }
        }

        for cz in z0..=z1 {
            let row = cz * self.dim;
            for cx in x0..=x1 {
                let idx = row + cx;
                let decimeters = (heads[idx] / WATER_TABLE_UNIT_METERS).round();
                self.cells[idx] = decimeters.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            }
        }
    }
}

fn build_river_pin_grid(dim: usize, world_size_meters: f32, hydrology: &Hydrology) -> Vec<f32> {
    let mut river_pin = vec![f32::INFINITY; dim * dim];
    let origin = -world_size_meters * 0.5;
    let step = WATER_TABLE_CELL_METERS as f32;
    let max_idx = (dim - 1) as isize;

    for seg in hydrology.segments() {
        let seg_len = seg.dx.hypot(seg.dz);
        let steps = (seg_len / (step * 0.5)).ceil().max(1.0) as usize;
        let half_w = seg.channel_half_width;
        let pad_cells = ((half_w / step).ceil() as isize).max(0);
        let max_dist_sq = (half_w + step * 0.5) * (half_w + step * 0.5);

        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let x = seg.ax + seg.dx * t;
            let z = seg.az + seg.dz * t;
            let wy = seg.water_y_a + (seg.water_y_b - seg.water_y_a) * t;
            let cx0 = ((x - origin) / step).floor() as isize;
            let cz0 = ((z - origin) / step).floor() as isize;

            if pad_cells == 0 {
                let cx = cx0.clamp(0, max_idx) as usize;
                let cz = cz0.clamp(0, max_idx) as usize;
                let idx = cz * dim + cx;
                river_pin[idx] = river_pin[idx].min(wy);
            } else {
                let z_min = (cz0 - pad_cells).clamp(0, max_idx);
                let z_max = (cz0 + pad_cells).clamp(0, max_idx);
                let x_min = (cx0 - pad_cells).clamp(0, max_idx);
                let x_max = (cx0 + pad_cells).clamp(0, max_idx);
                for cz in z_min..=z_max {
                    let cz_pos = origin + (cz as f32 + 0.5) * step;
                    let dz = cz_pos - z;
                    for cx in x_min..=x_max {
                        let cx_pos = origin + (cx as f32 + 0.5) * step;
                        let dx = cx_pos - x;
                        if dx * dx + dz * dz <= max_dist_sq {
                            let idx = cz as usize * dim + cx as usize;
                            river_pin[idx] = river_pin[idx].min(wy);
                        }
                    }
                }
            }
        }
    }

    for sp in hydrology.springs() {
        if !sp.is_seep_swale() {
            continue;
        }
        let pts = [
            (sp.x, sp.z),
            (
                sp.x - sp.dir_x * sp.length * 0.4,
                sp.z - sp.dir_z * sp.length * 0.4,
            ),
        ];
        for (px, pz) in pts {
            let cx = (((px - origin) / step).floor() as isize).clamp(0, max_idx) as usize;
            let cz = (((pz - origin) / step).floor() as isize).clamp(0, max_idx) as usize;
            let idx = cz * dim + cx;
            river_pin[idx] = river_pin[idx].min(sp.water_y);
        }
    }

    river_pin
}

fn build_base_level(
    dim: usize,
    world_size_meters: f32,
    coast_mode: CoastMode,
    push_array: &PushArray,
    hydrology: &Hydrology,
    river_pin: &[f32],
) -> GridLevel {
    let origin = -world_size_meters * 0.5;
    let step = WATER_TABLE_CELL_METERS as f32;

    let mut surface = vec![0.0_f32; dim * dim];
    surface
        .par_chunks_mut(dim)
        .enumerate()
        .for_each(|(cz, row)| {
            let z = f64::from(origin + (cz as f32 + 0.5) * step);
            for (cx, cell) in row.iter_mut().enumerate() {
                let x = f64::from(origin + (cx as f32 + 0.5) * step);
                let push_y = push_array.sample(x, z).surface_y;
                *cell = hydrology.sample(x, z, push_y).carved_surface_y;
            }
        });

    let mut pinned = vec![false; dim * dim];
    let mut heads = vec![0.0_f32; dim * dim];
    for cz in 0..dim {
        let z = f64::from(origin + (cz as f32 + 0.5) * step);
        for cx in 0..dim {
            let x = f64::from(origin + (cx as f32 + 0.5) * step);
            let idx = cz * dim + cx;
            let s = surface[idx];
            let is_border = cx == 0 || cz == 0 || cx + 1 == dim || cz + 1 == dim;
            if let Some(water_y) = hydrology.sample_standing_water_y(x, z)
                && s <= water_y + 1.5
            {
                pinned[idx] = true;
                heads[idx] = water_y;
            } else if river_pin[idx].is_finite() {
                pinned[idx] = true;
                heads[idx] = river_pin[idx].min(s);
            } else if is_border && is_outflow_border(cx, cz, dim, coast_mode) {
                pinned[idx] = true;
                heads[idx] = (s - 1.5).min(0.0);
            } else {
                heads[idx] = s - 2.0;
            }
        }
    }

    GridLevel {
        dim,
        surface,
        heads,
        pinned,
    }
}

fn downsample_level(cur: &GridLevel) -> GridLevel {
    let next_dim = cur.dim.div_ceil(2);
    let mut next_surf = vec![0.0_f32; next_dim * next_dim];
    let mut next_head = vec![0.0_f32; next_dim * next_dim];
    let mut next_pin = vec![false; next_dim * next_dim];

    for nz in 0..next_dim {
        for nx in 0..next_dim {
            let mut sum_s = 0.0_f32;
            let mut sum_h = 0.0_f32;
            let mut count = 0.0_f32;
            let mut any_pin = false;
            let mut pin_h = 0.0_f32;
            for oz in 0..2 {
                let cz = (nz * 2 + oz).min(cur.dim - 1);
                for ox in 0..2 {
                    let cx = (nx * 2 + ox).min(cur.dim - 1);
                    let idx = cz * cur.dim + cx;
                    sum_s += cur.surface[idx];
                    sum_h += cur.heads[idx];
                    count += 1.0;
                    if cur.pinned[idx] {
                        any_pin = true;
                        pin_h = cur.heads[idx];
                    }
                }
            }
            let nidx = nz * next_dim + nx;
            next_surf[nidx] = sum_s / count;
            next_pin[nidx] = any_pin;
            next_head[nidx] = if any_pin { pin_h } else { sum_h / count };
        }
    }

    GridLevel {
        dim: next_dim,
        surface: next_surf,
        heads: next_head,
        pinned: next_pin,
    }
}

fn prolongate_level(coarse_dim: usize, coarse_heads: &[f32], fine: &mut GridLevel) {
    for fz in 0..fine.dim {
        let gz = f32::midpoint(fz as f32, 0.5) - 0.5;
        let z0 = (gz.floor() as isize).clamp(0, (coarse_dim - 1) as isize) as usize;
        let z1 = (z0 + 1).min(coarse_dim - 1);
        let tz = (gz - z0 as f32).clamp(0.0, 1.0);
        for fx in 0..fine.dim {
            let idx = fz * fine.dim + fx;
            if fine.pinned[idx] {
                continue;
            }
            let gx = f32::midpoint(fx as f32, 0.5) - 0.5;
            let x0 = (gx.floor() as isize).clamp(0, (coarse_dim - 1) as isize) as usize;
            let x1 = (x0 + 1).min(coarse_dim - 1);
            let tx = (gx - x0 as f32).clamp(0.0, 1.0);

            let h00 = coarse_heads[z0 * coarse_dim + x0];
            let h10 = coarse_heads[z0 * coarse_dim + x1];
            let h01 = coarse_heads[z1 * coarse_dim + x0];
            let h11 = coarse_heads[z1 * coarse_dim + x1];
            let h0 = h00 + (h10 - h00) * tx;
            let h1 = h01 + (h11 - h01) * tx;
            fine.heads[idx] = (h0 + (h1 - h0) * tz).min(fine.surface[idx] - 0.35);
        }
    }
}

fn is_outflow_border(cx: usize, cz: usize, dim: usize, coast_mode: CoastMode) -> bool {
    match coast_mode {
        CoastMode::Landlocked => true,
        CoastMode::OceanEdge(edge) => match edge {
            CoastEdge::West => cx == 0,
            CoastEdge::East => cx + 1 == dim,
            CoastEdge::North => cz == 0,
            CoastEdge::South => cz + 1 == dim,
        },
    }
}

fn relax_red_black(
    dim: usize,
    surface: &[f32],
    heads: &mut [f32],
    pinned: &[bool],
    iterations: usize,
    recharge: f32,
) {
    if dim < 3 {
        return;
    }

    for _ in 0..iterations {
        for parity in 0..2 {
            let snapshot = heads.to_vec();
            heads.par_chunks_mut(dim).enumerate().for_each(|(cz, row)| {
                if cz == 0 || cz + 1 == dim {
                    return;
                }
                let base = cz * dim;
                for (cx, cell) in row.iter_mut().enumerate().take(dim - 1).skip(1) {
                    if (cx + cz) % 2 != parity {
                        continue;
                    }
                    let idx = base + cx;
                    if pinned[idx] {
                        continue;
                    }
                    let avg = 0.25
                        * (snapshot[idx - 1]
                            + snapshot[idx + 1]
                            + snapshot[idx - dim]
                            + snapshot[idx + dim]);
                    *cell = (avg + recharge).min(surface[idx] - 0.35);
                }
            });
        }
    }
}
