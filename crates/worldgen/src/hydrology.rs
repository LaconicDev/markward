use std::collections::{HashMap, HashSet, VecDeque};

use bytemuck::{Pod, Zeroable};
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

use crate::config::{CoastEdge, CoastMode, WorldGenConfig};
use crate::geology::Geology;
use crate::push_array::PushArray;

pub const MACRO_CELL_METERS: u32 = 32;
pub const LAKE_CELL_METERS: u32 = MACRO_CELL_METERS;
pub const LAKE_UNIT_METERS: f32 = 0.1;
pub const NO_LAKE: i16 = i16::MIN;

const RIVER_GRID_CELL_METERS: f32 = 256.0;
const SHORE_GRID_CELL_METERS: f32 = 128.0;
const SHORE_SEARCH_RADIUS_METERS: f32 = 24.0;
const SHORE_MAX_WIDTH_METERS: f32 = 14.0;
const SHORE_WAVE_WIDTH_AMP: f32 = 2.5;
const SHORE_WAVE_HEIGHT_AMP: f32 = 0.20;
const SHORE_MIN_HEIGHT_BELOW_WATER: f32 = 0.15;
const LAKE_SHORE_CHORD_TOLERANCE_METERS: f32 = 2.5;
const BROOK_INIT_RUNOFF: f32 = 6.0;
const HIGHLAND_SPRING_RUNOFF: f32 = 5.0;
const LOWLAND_SPRING_RUNOFF: f32 = 37.5;
const SPRING_MIN_ELEVATION_DM: i16 = 600;
const SPRING_HIGH_ELEVATION_M: f32 = 550.0;
const MIN_HEADWATER_SPACING_METERS: f32 = 820.0;
const LAKE_LOSS_PER_CELL: f32 = 2.50;
const MIN_RIVER_LENGTH_METERS: f32 = 450.0;
const MIN_LAKE_CELLS: u32 = 12;
const MIN_LAKE_DEPTH_DM: i16 = 20;
const ISOLATED_RAIN_SHADOW_FACTOR: f32 = 0.20;
const MIN_ISOLATED_LAKE_CELLS: u32 = 16;
const MIN_ISOLATED_LAKE_DEPTH_DM: i16 = 25;
const LAKE_SHORE_MARGIN_METERS: f32 = 1.5;
const NONE: u32 = u32::MAX;
const EXTERNAL_DEP: u32 = u32::MAX - 1;
const SILL_EROSION_PASSES: usize = 3;
const SILL_EROSION_COEFF: f32 = 14.0;
const SILL_EROSION_POWER: f32 = 0.78;
const BASE_BEDROCK_EROSION_RESISTANCE: f32 = 1.9;
const GORGE_STREAM_POWER_K: f32 = 14.0;
const GORGE_Q_EXP: f32 = 0.50;
const GORGE_SLOPE_EXP: f32 = 1.20;
const MAX_GORGE_INCISION_METERS: f32 = 36.0;
const RIVER_PROFILE_SMOOTH_PASSES: usize = 5;
const GORGE_INCISION_SMOOTH_PASSES: usize = 3;
const DEFAULT_VALLEY_WALL_SLOPE: f32 = 0.55;
const MAX_LOCAL_CHAINS: usize = 16;
const SPRING_GRID_CELL_METERS: f32 = 128.0;
const HEADWATER_TAPER_BASE_METERS: f32 = 160.0;
const HEADWATER_TAPER_PER_CHW_METERS: f32 = 55.0;
const HEADWATER_TAPER_MAX_METERS: f32 = 800.0;
const MAX_CHW_GROWTH_PER_METER: f32 = 0.015;
const SPRING_START_CHW: f32 = 0.85;
const SPRING_START_BANK_INCISION: f32 = 0.08;
const SPRING_MIN_CHANNEL_DEPTH: f32 = 0.85;
const SPRING_CREASE_NUDGE_METERS: f32 = 14.0;
const MAX_SILL_CUT_METERS: f32 = 45.0;
const MAX_SILL_INWARD_STEPS: usize = 128;
const MAX_SILL_OUTWARD_STEPS: usize = 64;

const FLAG_OCEAN: u8 = 4;
const FLAG_LAKE: u8 = 8;

const NEIGHBORS_8: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::FRAC_1_SQRT_2),
    (1, -1, std::f32::consts::FRAC_1_SQRT_2),
    (-1, 1, std::f32::consts::FRAC_1_SQRT_2),
    (1, 1, std::f32::consts::FRAC_1_SQRT_2),
];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RiverSegment {
    pub ax: f32,
    pub az: f32,
    pub dx: f32,
    pub dz: f32,
    pub inv_len_sq: f32,
    pub bed_y_a: f32,
    pub bed_y_b: f32,
    pub water_y_a: f32,
    pub water_y_b: f32,
    pub channel_half_width: f32,
    pub valley_half_width: f32,
    pub slope: f32,
}

const _: () = assert!(std::mem::size_of::<RiverSegment>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShoreSegment {
    pub ax: f32,
    pub az: f32,
    pub dx: f32,
    pub dz: f32,
    pub inv_len_sq: f32,
    pub water_y: f32,
}

const _: () = assert!(std::mem::size_of::<ShoreSegment>() == 24);

pub const SPRING_KIND_SEEP_SWALE: u32 = 0;
pub const SPRING_KIND_ROCKY_ALCOVE: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SpringSite {
    pub x: f32,
    pub z: f32,
    pub dir_x: f32,
    pub dir_z: f32,
    pub water_y: f32,
    pub bed_y: f32,
    pub channel_half_width: f32,
    pub valley_half_width: f32,
    pub length: f32,
    pub half_width: f32,
    pub wall_slope: f32,
    pub kind: u32,
}

const _: () = assert!(std::mem::size_of::<SpringSite>() == 48);

impl SpringSite {
    pub const fn is_seep_swale(&self) -> bool {
        self.kind == SPRING_KIND_SEEP_SWALE
    }

    pub const fn is_rocky_alcove(&self) -> bool {
        self.kind == SPRING_KIND_ROCKY_ALCOVE
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RiverCarveSample {
    pub carved_surface_y: f32,
    pub carve_depth: f32,
    pub river_water_y: f32,
    pub river_slope: f32,
    pub in_channel: bool,
    pub lake_water_y: Option<f32>,
    pub on_shore: bool,
    pub shore_dist: f32,
    pub shore_water_y: f32,
    pub bank_dist: f32,
    pub bank_water_y: f32,
    pub bank_channel_half_width: f32,
    pub headwall_loose_scale: f32,
}

#[derive(Debug, Clone)]
struct RiverSpatialGrid {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    dim: usize,
    cell_size: f32,
    origin: f32,
}

impl RiverSpatialGrid {
    fn build(segments: &[RiverSegment], world_size_meters: f32) -> Self {
        let origin = -world_size_meters * 0.5;
        let cell_size = RIVER_GRID_CELL_METERS;
        let dim = ((world_size_meters / cell_size).ceil() as usize).max(1);
        let cell_count = dim * dim;
        let mut counts = vec![0u32; cell_count];

        for seg in segments {
            let (x0, x1, z0, z1) = segment_cell_bounds(seg, origin, cell_size, dim);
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
        for (idx, seg) in segments.iter().enumerate() {
            let idx_u32 = idx as u32;
            let (x0, x1, z0, z1) = segment_cell_bounds(seg, origin, cell_size, dim);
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

fn segment_cell_bounds(
    seg: &RiverSegment,
    origin: f32,
    cell_size: f32,
    dim: usize,
) -> (usize, usize, usize, usize) {
    let bx = seg.ax + seg.dx;
    let bz = seg.az + seg.dz;
    let r = seg.valley_half_width;
    let min_x = seg.ax.min(bx) - r;
    let max_x = seg.ax.max(bx) + r;
    let min_z = seg.az.min(bz) - r;
    let max_z = seg.az.max(bz) + r;

    let max_cell = (dim - 1) as isize;
    let x0 = (((min_x - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let x1 = (((max_x - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z0 = (((min_z - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z1 = (((max_z - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    (x0, x1, z0, z1)
}

#[derive(Debug, Clone)]
struct ShoreSpatialGrid {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    dim: usize,
    cell_size: f32,
    origin: f32,
}

impl ShoreSpatialGrid {
    fn build(segments: &[ShoreSegment], world_size_meters: f32) -> Self {
        let origin = -world_size_meters * 0.5;
        let cell_size = SHORE_GRID_CELL_METERS;
        let dim = ((world_size_meters / cell_size).ceil() as usize).max(1);
        let cell_count = dim * dim;
        let mut counts = vec![0u32; cell_count];

        for seg in segments {
            let (x0, x1, z0, z1) = shore_segment_cell_bounds(seg, origin, cell_size, dim);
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
        for (idx, seg) in segments.iter().enumerate() {
            let idx_u32 = idx as u32;
            let (x0, x1, z0, z1) = shore_segment_cell_bounds(seg, origin, cell_size, dim);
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

fn shore_segment_cell_bounds(
    seg: &ShoreSegment,
    origin: f32,
    cell_size: f32,
    dim: usize,
) -> (usize, usize, usize, usize) {
    let bx = seg.ax + seg.dx;
    let bz = seg.az + seg.dz;
    let r = SHORE_SEARCH_RADIUS_METERS;
    let min_x = seg.ax.min(bx) - r;
    let max_x = seg.ax.max(bx) + r;
    let min_z = seg.az.min(bz) - r;
    let max_z = seg.az.max(bz) + r;

    let max_cell = (dim - 1) as isize;
    let x0 = (((min_x - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let x1 = (((max_x - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z0 = (((min_z - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z1 = (((max_z - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    (x0, x1, z0, z1)
}

#[derive(Debug, Clone)]
struct SpringSpatialGrid {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    dim: usize,
    cell_size: f32,
    origin: f32,
}

impl SpringSpatialGrid {
    fn build(springs: &[SpringSite], world_size_meters: f32) -> Self {
        let origin = -world_size_meters * 0.5;
        let cell_size = SPRING_GRID_CELL_METERS;
        let dim = ((world_size_meters / cell_size).ceil() as usize).max(1);
        let cell_count = dim * dim;
        let mut counts = vec![0u32; cell_count];

        for sp in springs {
            let (x0, x1, z0, z1) = spring_cell_bounds(sp, origin, cell_size, dim);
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
        for (idx, sp) in springs.iter().enumerate() {
            let idx_u32 = idx as u32;
            let (x0, x1, z0, z1) = spring_cell_bounds(sp, origin, cell_size, dim);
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

fn spring_cell_bounds(
    sp: &SpringSite,
    origin: f32,
    cell_size: f32,
    dim: usize,
) -> (usize, usize, usize, usize) {
    let r = (sp.length.max(sp.half_width) * 1.25).max(sp.valley_half_width) + 2.0;
    let max_cell = (dim - 1) as isize;
    let x0 = (((sp.x - r - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let x1 = (((sp.x + r - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z0 = (((sp.z - r - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    let z1 = (((sp.z + r - origin) / cell_size).floor() as isize).clamp(0, max_cell) as usize;
    (x0, x1, z0, z1)
}

#[derive(Debug, Clone)]
pub struct Hydrology {
    segments: Vec<RiverSegment>,
    segment_chain: Vec<u32>,
    segment_spring: Vec<u32>,
    river_grid: RiverSpatialGrid,
    springs: Vec<SpringSite>,
    spring_grid: SpringSpatialGrid,
    shore_segments: Vec<ShoreSegment>,
    shore_grid: ShoreSpatialGrid,
    lake_water_y: Vec<i16>,
    lake_dim: usize,
    world_size_meters: f32,
}

#[derive(Clone, Copy)]
struct ChainBest {
    chain_id: u32,
    dist_sq: f32,
    t: f32,
    t_raw: f32,
    is_interior: bool,
    seg_idx: u32,
}

impl Hydrology {
    pub fn generate(config: &WorldGenConfig, push_array: &PushArray, geology: &Geology) -> Self {
        let dim = (config.world_size_meters / MACRO_CELL_METERS) as usize;
        let world_size_meters = config.world_size_meters as f32;

        let (orig_dm, slope_q, loose_q) = sample_macro_terrain(dim, world_size_meters, push_array);
        let mut flags = vec![0u8; dim * dim];
        mark_ocean_cells(dim, &orig_dm, config.coast_mode, &mut flags);

        let cell_runoff = compute_cell_runoff(
            dim,
            world_size_meters,
            config.seed,
            &orig_dm,
            &slope_q,
            &loose_q,
            &flags,
        );
        drop(slope_q);
        let mut eroded_dm = orig_dm.clone();
        let mut solve = None;
        for pass in 0..=SILL_EROSION_PASSES {
            for f in &mut flags {
                *f &= FLAG_OCEAN;
            }
            let downstream_unfilled = compute_unfilled_downstream(
                dim,
                world_size_meters,
                config.seed,
                &eroded_dm,
                &flags,
            );
            let tree = build_depression_tree(dim, &eroded_dm, &flags);
            let cur_solve = solve_water_balance_and_flow(
                dim,
                &eroded_dm,
                &mut flags,
                &cell_runoff,
                &downstream_unfilled,
                &tree,
            );
            if pass == SILL_EROSION_PASSES
                || !erode_overflowing_sills(
                    dim,
                    world_size_meters,
                    &orig_dm,
                    &loose_q,
                    &flags,
                    &downstream_unfilled,
                    &tree,
                    &cur_solve,
                    push_array,
                    geology,
                    &mut eroded_dm,
                )
            {
                solve = Some(cur_solve);
                break;
            }
        }
        drop(loose_q);
        let mut solve = solve.expect("sill erosion loop always produces a final solve");
        let (segments, springs) = extract_river_segments(
            dim,
            world_size_meters,
            config.seed,
            &orig_dm,
            &eroded_dm,
            &mut solve.lake_water_y,
            &mut flags,
            &mut solve.lake_id,
            &solve.downstream,
            &solve.acc,
            &solve.lakes,
            push_array,
            geology,
        );

        Self::from_data(
            segments,
            solve.lake_water_y,
            springs,
            world_size_meters,
            push_array,
        )
    }

    pub fn from_data(
        segments: Vec<RiverSegment>,
        lake_water_y: Vec<i16>,
        springs: Vec<SpringSite>,
        world_size_meters: f32,
        push_array: &PushArray,
    ) -> Self {
        let lake_dim = (world_size_meters as u32 / LAKE_CELL_METERS).max(1) as usize;
        let segment_chain = build_segment_chains(&segments);
        let segment_spring = build_segment_springs(&segments, &springs);
        let river_grid = RiverSpatialGrid::build(&segments, world_size_meters);
        let spring_grid = SpringSpatialGrid::build(&springs, world_size_meters);
        let shore_segments =
            extract_shore_segments(lake_dim, world_size_meters, &lake_water_y, push_array);
        let shore_grid = ShoreSpatialGrid::build(&shore_segments, world_size_meters);
        Self {
            segments,
            segment_chain,
            segment_spring,
            river_grid,
            springs,
            spring_grid,
            shore_segments,
            shore_grid,
            lake_water_y,
            lake_dim,
            world_size_meters,
        }
    }

    pub fn segments(&self) -> &[RiverSegment] {
        &self.segments
    }

    pub fn springs(&self) -> &[SpringSite] {
        &self.springs
    }

    pub fn nearby_segments(&self, x: f64, z: f64) -> Vec<(usize, RiverSegment)> {
        let px = x as f32;
        let pz = z as f32;
        self.river_grid
            .cell_slice(px, pz)
            .iter()
            .map(|&idx| (idx as usize, self.segments[idx as usize]))
            .collect()
    }

    pub fn lake_water_y_cells(&self) -> &[i16] {
        &self.lake_water_y
    }

    pub fn lake_dim(&self) -> usize {
        self.lake_dim
    }

    pub fn lake_water_y_at_cell(&self, cx: usize, cz: usize) -> Option<f32> {
        let raw = *self.lake_water_y.get(cz * self.lake_dim + cx)?;
        if raw == NO_LAKE {
            None
        } else {
            Some(f32::from(raw) * LAKE_UNIT_METERS)
        }
    }

    pub fn sample_standing_water_y(&self, x: f64, z: f64) -> Option<f32> {
        if self.lake_water_y.is_empty() || self.lake_dim == 0 {
            return None;
        }
        let origin = -self.world_size_meters * 0.5;
        let step = LAKE_CELL_METERS as f32;
        let fx = ((x as f32 - origin) / step) - 0.5;
        let fz = ((z as f32 - origin) / step) - 0.5;
        let max_idx = (self.lake_dim - 1) as isize;
        let x0 = (fx.floor() as isize).clamp(0, max_idx) as usize;
        let z0 = (fz.floor() as isize).clamp(0, max_idx) as usize;
        let x1 = (x0 + 1).min(self.lake_dim - 1);
        let z1 = (z0 + 1).min(self.lake_dim - 1);

        let mut best: Option<f32> = None;
        for cz in [z0, z1] {
            for cx in [x0, x1] {
                if let Some(wy) = self.lake_water_y_at_cell(cx, cz) {
                    best = Some(best.map_or(wy, |prev| prev.max(wy)));
                }
            }
        }
        best
    }

    pub fn sample_lake_water_y(&self, x: f64, z: f64, uncarved_surface_y: f32) -> Option<f32> {
        self.sample_validated_lake_water_y(x, z, uncarved_surface_y)
    }

    fn sample_validated_lake_water_y(
        &self,
        x: f64,
        z: f64,
        uncarved_surface_y: f32,
    ) -> Option<f32> {
        if self.lake_water_y.is_empty() || self.lake_dim == 0 {
            return None;
        }
        let origin = -self.world_size_meters * 0.5;
        let step = LAKE_CELL_METERS as f32;
        let px = x as f32;
        let pz = z as f32;
        let fx = ((px - origin) / step) - 0.5;
        let fz = ((pz - origin) / step) - 0.5;
        let max_idx = (self.lake_dim - 1) as isize;
        let x0 = (fx.floor() as isize).clamp(0, max_idx) as usize;
        let z0 = (fz.floor() as isize).clamp(0, max_idx) as usize;
        let x1 = (x0 + 1).min(self.lake_dim - 1);
        let z1 = (z0 + 1).min(self.lake_dim - 1);

        let w = [
            self.lake_water_y[z0 * self.lake_dim + x0],
            self.lake_water_y[z0 * self.lake_dim + x1],
            self.lake_water_y[z1 * self.lake_dim + x0],
            self.lake_water_y[z1 * self.lake_dim + x1],
        ];
        if w[0] == w[1] && w[1] == w[2] && w[2] == w[3] {
            if w[0] == NO_LAKE {
                return None;
            }
            let wy = f32::from(w[0]) * LAKE_UNIT_METERS;
            return (uncarved_surface_y < wy).then_some(wy);
        }

        let mut levels = [NO_LAKE; 4];
        let mut level_count = 0usize;
        for raw in w {
            if raw != NO_LAKE && !levels[..level_count].contains(&raw) {
                levels[level_count] = raw;
                level_count += 1;
            }
        }

        let mut best: Option<f32> = None;
        for &raw_wy in &levels[..level_count] {
            let wy = f32::from(raw_wy) * LAKE_UNIT_METERS;
            if uncarved_surface_y >= wy {
                continue;
            }
            if self.is_on_water_side(px, pz, fx, fz, raw_wy, wy) {
                best = Some(best.map_or(wy, |prev| prev.max(wy)));
            }
        }
        best
    }

    fn is_on_water_side(&self, px: f32, pz: f32, fx: f32, fz: f32, raw_wy: i16, wy: f32) -> bool {
        let max_r_sq = SHORE_SEARCH_RADIUS_METERS * SHORE_SEARCH_RADIUS_METERS;
        let mut best_dist_sq = max_r_sq;
        let mut found = false;
        let mut best_cross = 0.0_f32;
        let mut best_perp = 0.0_f32;

        for &seg_idx in self.shore_grid.cell_slice(px, pz) {
            let seg = &self.shore_segments[seg_idx as usize];
            if (seg.water_y - wy).abs() >= 1e-3 {
                continue;
            }
            let vx = px - seg.ax;
            let vz = pz - seg.az;
            let t = ((vx * seg.dx + vz * seg.dz) * seg.inv_len_sq).clamp(0.0, 1.0);
            let del_x = vx - t * seg.dx;
            let del_z = vz - t * seg.dz;
            let dist_sq = del_x * del_x + del_z * del_z;
            if dist_sq > max_r_sq {
                continue;
            }
            let cross = seg.dx * vz - seg.dz * vx;
            let perp = cross.abs() * seg.inv_len_sq.sqrt();
            if !found || dist_sq < best_dist_sq - 1e-3 {
                found = true;
                best_dist_sq = dist_sq;
                best_cross = cross;
                best_perp = perp;
            } else if (dist_sq - best_dist_sq).abs() <= 1e-3 && perp > best_perp {
                best_dist_sq = best_dist_sq.min(dist_sq);
                best_cross = cross;
                best_perp = perp;
            }
        }

        if found {
            let tol_sq = LAKE_SHORE_CHORD_TOLERANCE_METERS * LAKE_SHORE_CHORD_TOLERANCE_METERS;
            return best_dist_sq <= tol_sq || best_cross >= 0.0;
        }

        let max_idx = (self.lake_dim - 1) as isize;
        let nx = (fx.round() as isize).clamp(0, max_idx) as usize;
        let nz = (fz.round() as isize).clamp(0, max_idx) as usize;
        self.lake_water_y[nz * self.lake_dim + nx] == raw_wy
    }

    pub fn sample(&self, x: f64, z: f64, uncarved_surface_y: f32) -> RiverCarveSample {
        let px = x as f32;
        let pz = z as f32;

        let mut chains = [ChainBest {
            chain_id: u32::MAX,
            dist_sq: f32::INFINITY,
            t: 0.0,
            t_raw: 0.0,
            is_interior: false,
            seg_idx: 0,
        }; MAX_LOCAL_CHAINS];
        let chain_count = self.collect_closest_chain_segments(px, pz, &mut chains);

        let mut carved_y = uncarved_surface_y;
        let mut best_slope = 0.0_f32;
        let mut channel_target_y = f32::INFINITY;
        let mut channel_water_y = f32::NEG_INFINITY;
        let mut in_channel = false;
        let mut bank_dist = f32::INFINITY;
        let mut bank_water_y = f32::NEG_INFINITY;
        let mut bank_channel_half_width = 0.0_f32;
        let mut headwall_loose_scale = 1.0_f32;

        for best in &chains[..chain_count] {
            if best.t_raw < 0.0 && self.segment_spring[best.seg_idx as usize] != NONE {
                continue;
            }
            let seg = &self.segments[best.seg_idx as usize];
            let dist = best.dist_sq.sqrt();
            let bed_y = seg.bed_y_a + (seg.bed_y_b - seg.bed_y_a) * best.t;
            let water_y = seg.water_y_a + (seg.water_y_b - seg.water_y_a) * best.t;
            let bank_y = water_y.min(uncarved_surface_y);

            let target_y = if dist <= seg.channel_half_width {
                let u = dist / seg.channel_half_width.max(0.01);
                let u2 = u * u;
                let u4 = u2 * u2;
                let profile = 0.35 * u2 + 0.65 * u4;
                bed_y + (bank_y - bed_y) * profile
            } else {
                let wall_span = (seg.valley_half_width - seg.channel_half_width).max(0.01);
                let u = ((dist - seg.channel_half_width) / wall_span).clamp(0.0, 1.0);
                let s = quintic_smoothstep(u);
                bank_y + (uncarved_surface_y - bank_y) * s
            };

            if target_y < carved_y {
                carved_y = target_y;
                best_slope = seg.slope;
                bank_dist = (dist - seg.channel_half_width).max(0.0);
                bank_water_y = water_y;
                bank_channel_half_width = seg.channel_half_width;
            }
            if dist <= seg.channel_half_width && target_y < channel_target_y {
                channel_target_y = target_y;
                channel_water_y = water_y;
                in_channel = true;
            }
        }

        self.sample_springs(
            x,
            z,
            uncarved_surface_y,
            &mut carved_y,
            &mut channel_target_y,
            &mut channel_water_y,
            &mut in_channel,
            &mut headwall_loose_scale,
        );

        let carve_depth = (uncarved_surface_y - carved_y).max(0.0);
        let lake_water_y = self.sample_validated_lake_water_y(x, z, uncarved_surface_y);
        let (on_shore, shore_dist, shore_water_y) = self.sample_shore(x, z, carved_y, lake_water_y);

        RiverCarveSample {
            carved_surface_y: carved_y,
            carve_depth,
            river_water_y: channel_water_y,
            river_slope: best_slope,
            in_channel,
            lake_water_y,
            on_shore,
            shore_dist,
            shore_water_y,
            bank_dist,
            bank_water_y,
            bank_channel_half_width,
            headwall_loose_scale,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_springs(
        &self,
        x: f64,
        z: f64,
        uncarved_surface_y: f32,
        carved_y: &mut f32,
        channel_target_y: &mut f32,
        channel_water_y: &mut f32,
        in_channel: &mut bool,
        headwall_loose_scale: &mut f32,
    ) {
        let px = x as f32;
        let pz = z as f32;
        for &sp_idx in self.spring_grid.cell_slice(px, pz) {
            let sp = &self.springs[sp_idx as usize];
            let vx = px - sp.x;
            let vz = pz - sp.z;
            let along = vx * sp.dir_x + vz * sp.dir_z;
            if along >= 0.0 {
                continue;
            }
            let d_along = -along;
            let across = (vx * (-sp.dir_z) + vz * sp.dir_x).abs();
            let max_reach = sp.length.max(sp.valley_half_width) * 1.25 + 2.0;
            if d_along > max_reach || across > max_reach {
                continue;
            }

            let bank_y = sp.water_y.min(uncarved_surface_y);
            let nose_len = (sp.channel_half_width * 1.15).max(0.5);
            let r_nose = (d_along / nose_len).hypot(across / sp.channel_half_width.max(0.01));
            if r_nose <= 1.0 {
                let u2 = r_nose * r_nose;
                let u4 = u2 * u2;
                let target_y = sp.bed_y + (bank_y - sp.bed_y) * (0.35 * u2 + 0.65 * u4);
                if target_y < *carved_y {
                    *carved_y = target_y;
                }
                if target_y < *channel_target_y {
                    *channel_target_y = target_y;
                    *channel_water_y = sp.water_y;
                    *in_channel = true;
                }
                continue;
            }

            let warp_fade = smoothstep(0.0, 2.5, d_along);
            let warp = 1.0 + 0.18 * spring_rim_noise(x, z) * warp_fade;
            let base_span = (sp.valley_half_width - sp.channel_half_width).max(0.5);
            let chw_fade = sp.channel_half_width * (1.0 - smoothstep(0.0, nose_len, d_along));
            let eff_across = (across - chw_fade).max(0.0);
            let eff_along = (d_along - nose_len).max(0.0);

            if sp.is_seep_swale() {
                let span_across = base_span
                    + ((sp.half_width * warp) - base_span) * smoothstep(0.0, 6.0, d_along);
                let span_along = (sp.length * warp - nose_len).max(1.0);
                let u = (eff_across / span_across.max(0.5))
                    .hypot(eff_along / span_along)
                    .clamp(0.0, 1.0);
                let s = quintic_smoothstep(u);
                let base_y = bank_y + (uncarved_surface_y - bank_y) * s;
                let swale_dip = 0.70 * (1.0 - s) * smoothstep(0.0, 4.0, d_along);
                let target_y = (base_y - swale_dip).max(sp.water_y.min(base_y));
                if target_y < *carved_y {
                    *carved_y = target_y;
                }
            } else {
                let span_across = base_span
                    + ((sp.half_width * warp) - base_span) * smoothstep(0.0, 2.5, d_along);
                let span_along = (sp.length * warp - nose_len).max(1.0);
                let u_norm = (eff_across / span_across.max(0.5))
                    .hypot(eff_along / span_along)
                    .clamp(0.0, 1.0);
                let s = quintic_smoothstep(u_norm);
                let rim_dist = eff_across.hypot(eff_along);
                let bench_r = (sp.length * 0.48).clamp(2.5, 4.5);
                let wall_dist = (rim_dist - bench_r).max(0.0);
                let wall_y = (bank_y + rim_dist.min(bench_r) * 0.05 + wall_dist * sp.wall_slope)
                    .min(uncarved_surface_y);
                let seam_target = bank_y + (uncarved_surface_y - bank_y) * s;
                let wall_blend = smoothstep(0.0, 2.0, d_along);
                let alcove_y = wall_y + (uncarved_surface_y - wall_y) * s;
                let target_y = seam_target + (alcove_y - seam_target) * wall_blend;
                if target_y < *carved_y {
                    *carved_y = target_y;
                }
                let cut = uncarved_surface_y - target_y;
                if d_along > 0.2 && cut > 0.15 {
                    let strip = smoothstep(0.15, 0.55, cut) * smoothstep(0.2, 1.0, d_along);
                    *headwall_loose_scale = headwall_loose_scale.min(1.0 - strip);
                }
            }
        }
    }

    fn collect_closest_chain_segments(
        &self,
        px: f32,
        pz: f32,
        chains: &mut [ChainBest; MAX_LOCAL_CHAINS],
    ) -> usize {
        let mut chain_count = 0usize;

        for &seg_idx in self.river_grid.cell_slice(px, pz) {
            let seg = &self.segments[seg_idx as usize];
            let vx = px - seg.ax;
            let vz = pz - seg.az;
            let t_raw = (vx * seg.dx + vz * seg.dz) * seg.inv_len_sq;
            let is_interior = (0.0..=1.0).contains(&t_raw);
            let t = t_raw.clamp(0.0, 1.0);
            let del_x = vx - t * seg.dx;
            let del_z = vz - t * seg.dz;
            let dist_sq = del_x * del_x + del_z * del_z;

            if dist_sq >= seg.valley_half_width * seg.valley_half_width {
                continue;
            }

            let cid = self.segment_chain[seg_idx as usize];
            let cand = ChainBest {
                chain_id: cid,
                dist_sq,
                t,
                t_raw,
                is_interior,
                seg_idx,
            };

            if let Some(existing) = chains[..chain_count]
                .iter_mut()
                .find(|entry| entry.chain_id == cid)
            {
                if dist_sq < existing.dist_sq - 1e-4
                    || ((dist_sq - existing.dist_sq).abs() <= 1e-4
                        && is_interior
                        && !existing.is_interior)
                {
                    *existing = cand;
                }
            } else if chain_count < MAX_LOCAL_CHAINS {
                chains[chain_count] = cand;
                chain_count += 1;
            } else {
                let mut worst_idx = 0usize;
                for i in 1..MAX_LOCAL_CHAINS {
                    if chains[i].dist_sq > chains[worst_idx].dist_sq {
                        worst_idx = i;
                    }
                }
                if dist_sq < chains[worst_idx].dist_sq {
                    chains[worst_idx] = cand;
                }
            }
        }

        chain_count
    }

    fn sample_shore(
        &self,
        x: f64,
        z: f64,
        carved_y: f32,
        lake_water_y: Option<f32>,
    ) -> (bool, f32, f32) {
        if let Some(wy) = lake_water_y {
            return (true, 0.0, wy);
        }

        let px = x as f32;
        let pz = z as f32;
        let max_r_sq = SHORE_SEARCH_RADIUS_METERS * SHORE_SEARCH_RADIUS_METERS;
        let mut best_dist_sq = max_r_sq;
        let mut best_wy = f32::NEG_INFINITY;
        let mut found = false;

        for &seg_idx in self.shore_grid.cell_slice(px, pz) {
            let seg = &self.shore_segments[seg_idx as usize];
            if carved_y < seg.water_y - SHORE_MIN_HEIGHT_BELOW_WATER {
                continue;
            }
            let vx = px - seg.ax;
            let vz = pz - seg.az;
            let t = ((vx * seg.dx + vz * seg.dz) * seg.inv_len_sq).clamp(0.0, 1.0);
            let del_x = vx - t * seg.dx;
            let del_z = vz - t * seg.dz;
            let dist_sq = del_x * del_x + del_z * del_z;
            if dist_sq <= best_dist_sq {
                best_dist_sq = dist_sq;
                best_wy = seg.water_y;
                found = true;
            }
        }

        if !found {
            return (false, f32::INFINITY, f32::NEG_INFINITY);
        }

        let dist = best_dist_sq.sqrt();
        let wave = shore_wave_noise(x, z);
        let h_max = (LAKE_SHORE_MARGIN_METERS + wave * SHORE_WAVE_HEIGHT_AMP).max(0.25);
        let w_max = (SHORE_MAX_WIDTH_METERS + wave * SHORE_WAVE_WIDTH_AMP).max(2.0);
        let h_norm = (carved_y - best_wy).max(0.0) / h_max;
        let d_norm = dist / w_max;
        let h2 = h_norm * h_norm;
        let d2 = d_norm * d_norm;
        let inside = (h2 * h2 + d2 * d2) <= 1.0;
        (inside, dist, best_wy)
    }
}

fn quantize_endpoint(x: f32, z: f32) -> (i64, i64) {
    (
        (f64::from(x) * 10.0).round() as i64,
        (f64::from(z) * 10.0).round() as i64,
    )
}

fn segment_unit_dir(seg: &RiverSegment) -> (f32, f32) {
    let inv_len = seg.inv_len_sq.sqrt();
    (seg.dx * inv_len, seg.dz * inv_len)
}

fn build_segment_chains(segments: &[RiverSegment]) -> Vec<u32> {
    let n = segments.len();
    if n == 0 {
        return Vec::new();
    }

    let mut incoming: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(n);
    let mut outgoing: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(n);

    for (i, seg) in segments.iter().enumerate() {
        let start_key = quantize_endpoint(seg.ax, seg.az);
        let end_key = quantize_endpoint(seg.ax + seg.dx, seg.az + seg.dz);
        outgoing.entry(start_key).or_default().push(i);
        incoming.entry(end_key).or_default().push(i);
    }

    let mut next_seg = vec![None; n];
    let mut prev_seg = vec![None; n];

    for (key, mut outs) in outgoing {
        let Some(mut ins) = incoming.remove(&key) else {
            continue;
        };
        outs.sort_unstable_by(|&a, &b| {
            segments[b]
                .channel_half_width
                .total_cmp(&segments[a].channel_half_width)
                .then_with(|| a.cmp(&b))
        });

        for out_idx in outs {
            if prev_seg[out_idx].is_some() {
                continue;
            }
            let (ox, oz) = segment_unit_dir(&segments[out_idx]);
            ins.sort_unstable_by(|&a, &b| {
                segments[b]
                    .channel_half_width
                    .total_cmp(&segments[a].channel_half_width)
                    .then_with(|| {
                        let (ax, az) = segment_unit_dir(&segments[a]);
                        let (bx, bz) = segment_unit_dir(&segments[b]);
                        let dot_a = ax * ox + az * oz;
                        let dot_b = bx * ox + bz * oz;
                        dot_b.total_cmp(&dot_a)
                    })
                    .then_with(|| a.cmp(&b))
            });
            for &in_idx in &ins {
                if next_seg[in_idx].is_none() {
                    next_seg[in_idx] = Some(out_idx);
                    prev_seg[out_idx] = Some(in_idx);
                    break;
                }
            }
        }
    }

    let mut chain_id = vec![u32::MAX; n];
    let mut next_chain_id = 0u32;

    for i in 0..n {
        if prev_seg[i].is_some() || chain_id[i] != u32::MAX {
            continue;
        }
        let cid = next_chain_id;
        next_chain_id += 1;
        let mut cur = Some(i);
        while let Some(u) = cur {
            if chain_id[u] != u32::MAX {
                break;
            }
            chain_id[u] = cid;
            cur = next_seg[u];
        }
    }

    for i in 0..n {
        if chain_id[i] != u32::MAX {
            continue;
        }
        let cid = next_chain_id;
        next_chain_id += 1;
        let mut cur = Some(i);
        while let Some(u) = cur {
            if chain_id[u] != u32::MAX {
                break;
            }
            chain_id[u] = cid;
            cur = next_seg[u];
        }
    }

    chain_id
}

fn build_segment_springs(segments: &[RiverSegment], springs: &[SpringSite]) -> Vec<u32> {
    let mut out = vec![NONE; segments.len()];
    if segments.is_empty() || springs.is_empty() {
        return out;
    }
    let mut map: HashMap<(i64, i64), u32> = HashMap::with_capacity(springs.len());
    for (idx, sp) in springs.iter().enumerate() {
        map.insert(quantize_endpoint(sp.x, sp.z), idx as u32);
    }
    for (seg_idx, seg) in segments.iter().enumerate() {
        if let Some(&sp_idx) = map.get(&quantize_endpoint(seg.ax, seg.az)) {
            out[seg_idx] = sp_idx;
        }
    }
    out
}

fn quintic_smoothstep(u: f32) -> f32 {
    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
}

fn spring_rim_noise(x: f64, z: f64) -> f32 {
    shore_wave_noise(x * 1.9 + 37.0, z * 1.9 - 19.0)
}

fn shore_wave_noise(x: f64, z: f64) -> f32 {
    let n1 = shore_value_noise_2d(x / 18.0, z / 18.0, 0x5348_4F52);
    let n2 = shore_value_noise_2d(x / 44.0, z / 44.0, 0x455F_5741);
    (n1 * 0.55 + n2 * 0.45).clamp(-1.0, 1.0)
}

fn shore_value_noise_2d(x: f64, z: f64, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = (x - f64::from(ix)) as f32;
    let fz = (z - f64::from(iz)) as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let v00 = shore_lattice_hash_2d(ix, iz, seed);
    let v10 = shore_lattice_hash_2d(ix + 1, iz, seed);
    let v01 = shore_lattice_hash_2d(ix, iz + 1, seed);
    let v11 = shore_lattice_hash_2d(ix + 1, iz + 1, seed);

    let a = v00 + (v10 - v00) * ux;
    let b = v01 + (v11 - v01) * ux;
    a + (b - a) * uz
}

fn shore_lattice_hash_2d(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iz as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 32767.5 - 1.0
}

fn extract_shore_segments(
    dim: usize,
    world_size_meters: f32,
    lake_water_y: &[i16],
    push_array: &PushArray,
) -> Vec<ShoreSegment> {
    if dim < 2 || lake_water_y.len() < dim * dim {
        return Vec::new();
    }

    let origin = -world_size_meters * 0.5;
    let step = LAKE_CELL_METERS as f32;

    let rows: Vec<Vec<ShoreSegment>> = (0..dim - 1)
        .into_par_iter()
        .map(|cz| {
            let mut row_segs = Vec::new();
            let z0 = origin + (cz as f32 + 0.5) * step;
            let z1 = origin + (cz as f32 + 1.5) * step;
            let row0 = cz * dim;
            let row1 = (cz + 1) * dim;

            for cx in 0..dim - 1 {
                let w = [
                    lake_water_y[row0 + cx],
                    lake_water_y[row0 + cx + 1],
                    lake_water_y[row1 + cx],
                    lake_water_y[row1 + cx + 1],
                ];
                if w[0] == w[1] && w[1] == w[2] && w[2] == w[3] {
                    continue;
                }
                let x0 = origin + (cx as f32 + 0.5) * step;
                let x1 = origin + (cx as f32 + 1.5) * step;
                extract_quad_shore_segments(x0, x1, z0, z1, w, push_array, &mut row_segs);
            }

            row_segs
        })
        .collect();

    let total: usize = rows.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for row in rows {
        out.extend(row);
    }
    out
}

fn extract_quad_shore_segments(
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    w: [i16; 4],
    push_array: &PushArray,
    out: &mut Vec<ShoreSegment>,
) {
    let mut levels = [NO_LAKE; 4];
    let mut level_count = 0usize;
    for raw in w {
        if raw != NO_LAKE && !levels[..level_count].contains(&raw) {
            levels[level_count] = raw;
            level_count += 1;
        }
    }
    if level_count == 0 {
        return;
    }

    let y00 = push_array.sample(f64::from(x0), f64::from(z0)).surface_y;
    let y10 = push_array.sample(f64::from(x1), f64::from(z0)).surface_y;
    let y01 = push_array.sample(f64::from(x0), f64::from(z1)).surface_y;
    let y11 = push_array.sample(f64::from(x1), f64::from(z1)).surface_y;

    for &raw_wy in &levels[..level_count] {
        let wy = f32::from(raw_wy) * LAKE_UNIT_METERS;
        let mut mask = 0u8;
        if w[0] == raw_wy {
            mask |= 1;
        }
        if w[1] == raw_wy {
            mask |= 2;
        }
        if w[3] == raw_wy {
            mask |= 4;
        }
        if w[2] == raw_wy {
            mask |= 8;
        }
        if mask == 0 || mask == 15 {
            continue;
        }

        let e0 = shore_edge_crossing(x0, z0, y00, x1, z0, y10, wy, push_array);
        let e1 = shore_edge_crossing(x1, z0, y10, x1, z1, y11, wy, push_array);
        let e2 = shore_edge_crossing(x0, z1, y01, x1, z1, y11, wy, push_array);
        let e3 = shore_edge_crossing(x0, z0, y00, x0, z1, y01, wy, push_array);

        match mask {
            1 => push_shore_seg(out, e0, e3, wy),
            14 => push_shore_seg(out, e3, e0, wy),
            2 => push_shore_seg(out, e1, e0, wy),
            13 => push_shore_seg(out, e0, e1, wy),
            3 => push_shore_seg(out, e1, e3, wy),
            12 => push_shore_seg(out, e3, e1, wy),
            4 => push_shore_seg(out, e2, e1, wy),
            11 => push_shore_seg(out, e1, e2, wy),
            6 => push_shore_seg(out, e2, e0, wy),
            9 => push_shore_seg(out, e0, e2, wy),
            7 => push_shore_seg(out, e2, e3, wy),
            8 => push_shore_seg(out, e3, e2, wy),
            5 => {
                let yc = push_array
                    .sample(
                        f64::from(f32::midpoint(x0, x1)),
                        f64::from(f32::midpoint(z0, z1)),
                    )
                    .surface_y;
                if yc < wy {
                    push_shore_seg(out, e0, e1, wy);
                    push_shore_seg(out, e2, e3, wy);
                } else {
                    push_shore_seg(out, e0, e3, wy);
                    push_shore_seg(out, e2, e1, wy);
                }
            }
            10 => {
                let yc = push_array
                    .sample(
                        f64::from(f32::midpoint(x0, x1)),
                        f64::from(f32::midpoint(z0, z1)),
                    )
                    .surface_y;
                if yc < wy {
                    push_shore_seg(out, e3, e0, wy);
                    push_shore_seg(out, e1, e2, wy);
                } else {
                    push_shore_seg(out, e1, e0, wy);
                    push_shore_seg(out, e3, e2, wy);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn shore_edge_crossing(
    ax: f32,
    az: f32,
    ya: f32,
    bx: f32,
    bz: f32,
    yb: f32,
    wy: f32,
    push_array: &PushArray,
) -> (f32, f32) {
    let t0 = if (yb - ya).abs() > 1e-4 {
        ((wy - ya) / (yb - ya)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let t = if (ya <= wy && yb >= wy) || (ya >= wy && yb <= wy) {
        let mx = ax + (bx - ax) * t0;
        let mz = az + (bz - az) * t0;
        let ym = push_array.sample(f64::from(mx), f64::from(mz)).surface_y;
        if (ya - wy) * (ym - wy) <= 0.0 {
            if (ym - ya).abs() > 1e-4 {
                ((wy - ya) / (ym - ya) * t0).clamp(0.0, t0)
            } else {
                t0 * 0.5
            }
        } else if (yb - ym).abs() > 1e-4 {
            (t0 + (wy - ym) / (yb - ym) * (1.0 - t0)).clamp(t0, 1.0)
        } else {
            f32::midpoint(t0, 1.0)
        }
    } else {
        t0
    };
    (ax + (bx - ax) * t, az + (bz - az) * t)
}

fn push_shore_seg(out: &mut Vec<ShoreSegment>, a: (f32, f32), b: (f32, f32), water_y: f32) {
    let dx = b.0 - a.0;
    let dz = b.1 - a.1;
    let len_sq = dx * dx + dz * dz;
    if len_sq > 1e-4 {
        out.push(ShoreSegment {
            ax: a.0,
            az: a.1,
            dx,
            dz,
            inv_len_sq: 1.0 / len_sq,
            water_y,
        });
    }
}

fn sample_macro_terrain(
    dim: usize,
    world_size_meters: f32,
    push_array: &PushArray,
) -> (Vec<i16>, Vec<u16>, Vec<u16>) {
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let n = dim * dim;
    let mut orig_dm = vec![0i16; n];
    let mut slope_q = vec![0u16; n];
    let mut loose_q = vec![0u16; n];

    orig_dm
        .par_chunks_mut(dim)
        .zip(slope_q.par_chunks_mut(dim))
        .zip(loose_q.par_chunks_mut(dim))
        .enumerate()
        .for_each(|(cz, ((h_row, s_row), l_row))| {
            let z = f64::from(origin + (cz as f32 + 0.5) * step);
            for cx in 0..dim {
                let x = f64::from(origin + (cx as f32 + 0.5) * step);
                let sample = push_array.sample(x, z);
                h_row[cx] = (sample.surface_y * 10.0).round().clamp(-30_000.0, 30_000.0) as i16;
                s_row[cx] = (sample.slope() * 1_000.0)
                    .round()
                    .clamp(0.0, f32::from(u16::MAX)) as u16;
                l_row[cx] = (sample.loose_thickness * 100.0)
                    .round()
                    .clamp(0.0, f32::from(u16::MAX)) as u16;
            }
        });

    (orig_dm, slope_q, loose_q)
}

fn mark_ocean_cells(dim: usize, orig_dm: &[i16], coast_mode: CoastMode, flags: &mut [u8]) {
    let CoastMode::OceanEdge(edge) = coast_mode else {
        return;
    };
    let mut queue = VecDeque::new();
    for cz in 0..dim {
        for cx in 0..dim {
            let on_edge = match edge {
                CoastEdge::West => cx == 0,
                CoastEdge::East => cx + 1 == dim,
                CoastEdge::North => cz == 0,
                CoastEdge::South => cz + 1 == dim,
            };
            if !on_edge {
                continue;
            }
            let idx = cz * dim + cx;
            if orig_dm[idx] <= 0 && (flags[idx] & FLAG_OCEAN) == 0 {
                flags[idx] |= FLAG_OCEAN;
                queue.push_back(idx as u32);
            }
        }
    }

    let dim_i = dim as i32;
    while let Some(u) = queue.pop_front() {
        let ux = (u as usize % dim) as i32;
        let uz = (u as usize / dim) as i32;
        for (dx, dz, _) in NEIGHBORS_8 {
            let nx = ux + dx;
            let nz = uz + dz;
            if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                continue;
            }
            let v = nz as usize * dim + nx as usize;
            if orig_dm[v] <= 0 && (flags[v] & FLAG_OCEAN) == 0 {
                flags[v] |= FLAG_OCEAN;
                queue.push_back(v as u32);
            }
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn is_border_cell(cx: usize, cz: usize, dim: usize) -> bool {
    cx == 0 || cz == 0 || cx + 1 == dim || cz + 1 == dim
}

fn compute_cell_runoff(
    dim: usize,
    world_size_meters: f32,
    seed: u64,
    orig_dm: &[i16],
    slope_q: &[u16],
    loose_q: &[u16],
    flags: &[u8],
) -> Vec<f32> {
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let mut rain_noise = FastNoiseLite::with_seed((seed ^ 0x5241_494E) as i32);
    rain_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    rain_noise.set_fractal_type(Some(FractalType::FBm));
    rain_noise.set_fractal_octaves(Some(2));
    rain_noise.set_frequency(Some(0.00008));

    let mut runoff = vec![0.0_f32; dim * dim];
    runoff
        .par_chunks_mut(dim)
        .enumerate()
        .for_each(|(cz, row)| {
            let pz = origin + (cz as f32 + 0.5) * step;
            let row_base = cz * dim;
            for (cx, slot) in row.iter_mut().enumerate() {
                let idx = row_base + cx;
                if (flags[idx] & FLAG_OCEAN) != 0 {
                    *slot = 0.0;
                    continue;
                }
                let px = origin + (cx as f32 + 0.5) * step;
                let slope = f32::from(slope_q[idx]) * 0.001;
                let loose = f32::from(loose_q[idx]) * 0.01;
                let slope_f = smoothstep(0.08, 0.55, slope);
                let rock_f = 1.0 - smoothstep(0.2, 4.2, loose);
                let shed = 0.03 + 0.34 * slope_f + 0.35 * rock_f;
                let h_m = (f32::from(orig_dm[idx]) * LAKE_UNIT_METERS).max(0.0);
                let orographic = 1.0 + 0.35 * smoothstep(100.0, 1_100.0, h_m);
                let rain_mul = 1.0 + 0.18 * rain_noise.get_noise_2d(px, pz);
                *slot = (shed * orographic * rain_mul).clamp(0.02, 1.10);
            }
        });
    runoff
}

fn compute_unfilled_downstream(
    dim: usize,
    world_size_meters: f32,
    seed: u64,
    orig_dm: &[i16],
    flags: &[u8],
) -> Vec<u32> {
    let n = dim * dim;
    let dim_i = dim as i32;
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let mut steer_noise = FastNoiseLite::with_seed((seed ^ 0x5249_5652) as i32);
    steer_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    steer_noise.set_fractal_type(Some(FractalType::FBm));
    steer_noise.set_fractal_octaves(Some(2));
    steer_noise.set_frequency(Some(0.0012));

    let mut downstream = vec![NONE; n];
    downstream
        .par_chunks_mut(dim)
        .enumerate()
        .for_each(|(cz, row)| {
            if cz == 0 || cz + 1 == dim {
                return;
            }
            let z = cz as i32;
            let pz = origin + (cz as f32 + 0.5) * step;
            let row_base = cz * dim;
            for (cx, slot) in row.iter_mut().enumerate().take(dim - 1).skip(1) {
                let idx = row_base + cx;
                if (flags[idx] & FLAG_OCEAN) != 0 {
                    continue;
                }
                *slot = pick_steepest_lower_neighbor(
                    dim,
                    dim_i,
                    cx,
                    cz,
                    cx as i32,
                    z,
                    origin + (cx as f32 + 0.5) * step,
                    pz,
                    orig_dm,
                    &steer_noise,
                );
            }
        });

    resolve_flat_plateaus_and_pits(dim, orig_dm, flags, &mut downstream);
    downstream
}

#[allow(clippy::too_many_arguments)]
fn pick_steepest_lower_neighbor(
    dim: usize,
    dim_i: i32,
    cx: usize,
    cz: usize,
    x: i32,
    z: i32,
    px: f32,
    pz: f32,
    orig_dm: &[i16],
    steer_noise: &FastNoiseLite,
) -> u32 {
    let idx = cz * dim + cx;
    let h = orig_dm[idx];
    let mut max_grad = 0.0_f32;
    for (dx, dz, inv_dist) in NEIGHBORS_8 {
        let nx = x + dx;
        let nz = z + dz;
        if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
            continue;
        }
        let nh = orig_dm[nz as usize * dim + nx as usize];
        if nh < h {
            max_grad = max_grad.max(f32::from(h - nh) * inv_dist);
        }
    }
    if max_grad <= 0.0 {
        return NONE;
    }

    let x_l = (x - 1).max(0) as usize;
    let x_r = (x + 1).min(dim_i - 1) as usize;
    let z_u = (z - 1).max(0) as usize;
    let z_d = (z + 1).min(dim_i - 1) as usize;
    let dh_dx = f32::from(orig_dm[cz * dim + x_r] - orig_dm[cz * dim + x_l]) * 0.5;
    let dh_dz = f32::from(orig_dm[z_d * dim + cx] - orig_dm[z_u * dim + cx]) * 0.5;
    let grad_mag = dh_dx.hypot(dh_dz);
    let (has_dir, tx, tz) = if grad_mag > 1e-4 {
        let vx = -dh_dx / grad_mag;
        let vz = -dh_dz / grad_mag;
        let theta = steer_noise.get_noise_2d(px, pz) * (0.48 / (1.0 + grad_mag * 0.02));
        let (sin_t, cos_t) = theta.sin_cos();
        (true, vx * cos_t - vz * sin_t, vx * sin_t + vz * cos_t)
    } else {
        (false, 0.0, 0.0)
    };

    let mut best_n = NONE;
    let mut best_score = f32::NEG_INFINITY;
    for (dx, dz, inv_dist) in NEIGHBORS_8 {
        let nx = x + dx;
        let nz = z + dz;
        if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
            continue;
        }
        let n_idx = nz as usize * dim + nx as usize;
        let nh = orig_dm[n_idx];
        if nh >= h {
            continue;
        }
        let drop_norm = (f32::from(h - nh) * inv_dist) / max_grad;
        let align = if has_dir {
            (dx as f32 * inv_dist) * tx + (dz as f32 * inv_dist) * tz
        } else {
            0.0
        };
        let dither = if align > 0.35 {
            cell_neighbor_hash(x, z, n_idx) * 0.14
        } else {
            0.0
        };
        let score = align + dither + 0.18 * drop_norm;
        if score > best_score {
            best_score = score;
            best_n = n_idx as u32;
        }
    }
    best_n
}

fn resolve_flat_plateaus_and_pits(
    dim: usize,
    orig_dm: &[i16],
    flags: &[u8],
    downstream: &mut [u32],
) {
    let n = dim * dim;
    let dim_i = dim as i32;
    let mut queue = VecDeque::new();

    for cz in 1..dim.saturating_sub(1) {
        for cx in 1..dim.saturating_sub(1) {
            let idx = cz * dim + cx;
            if (flags[idx] & FLAG_OCEAN) != 0 || downstream[idx] != NONE {
                continue;
            }
            let h = orig_dm[idx];
            let mut outlet = NONE;
            for (dx, dz, _) in NEIGHBORS_8 {
                let nx = cx as i32 + dx;
                let nz = cz as i32 + dz;
                let v = nz as usize * dim + nx as usize;
                let v_is_outlet = (flags[v] & FLAG_OCEAN) != 0
                    || is_border_cell(nx as usize, nz as usize, dim)
                    || downstream[v] != NONE;
                if v_is_outlet && orig_dm[v] == h {
                    outlet = v as u32;
                    break;
                }
            }
            if outlet != NONE {
                downstream[idx] = outlet;
                queue.push_back(idx as u32);
            }
        }
    }

    while let Some(u) = queue.pop_front() {
        let u_idx = u as usize;
        let ux = (u_idx % dim) as i32;
        let uz = (u_idx / dim) as i32;
        let h = orig_dm[u_idx];
        for (dx, dz, _) in NEIGHBORS_8 {
            let nx = ux + dx;
            let nz = uz + dz;
            if nx <= 0 || nz <= 0 || nx >= dim_i - 1 || nz >= dim_i - 1 {
                continue;
            }
            let w = nz as usize * dim + nx as usize;
            if (flags[w] & FLAG_OCEAN) == 0 && downstream[w] == NONE && orig_dm[w] == h {
                downstream[w] = u;
                queue.push_back(w as u32);
            }
        }
    }

    let mut pit_visited = vec![false; n];
    for start in 0..n {
        let cx = start % dim;
        let cz = start / dim;
        if is_border_cell(cx, cz, dim)
            || (flags[start] & FLAG_OCEAN) != 0
            || downstream[start] != NONE
            || pit_visited[start]
        {
            continue;
        }
        pit_visited[start] = true;
        queue.push_back(start as u32);
        let h = orig_dm[start];
        while let Some(u) = queue.pop_front() {
            let u_idx = u as usize;
            let ux = (u_idx % dim) as i32;
            let uz = (u_idx / dim) as i32;
            for (dx, dz, _) in NEIGHBORS_8 {
                let nx = ux + dx;
                let nz = uz + dz;
                if nx <= 0 || nz <= 0 || nx >= dim_i - 1 || nz >= dim_i - 1 {
                    continue;
                }
                let w = nz as usize * dim + nx as usize;
                if !pit_visited[w]
                    && (flags[w] & FLAG_OCEAN) == 0
                    && downstream[w] == NONE
                    && orig_dm[w] == h
                {
                    pit_visited[w] = true;
                    downstream[w] = u;
                    queue.push_back(w as u32);
                }
            }
        }
    }
}

fn cell_neighbor_hash(x: i32, z: i32, n_idx: usize) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B9)
        ^ (z as u32).wrapping_mul(0x85EB_CA6B)
        ^ (n_idx as u32).wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 65535.0
}

struct DepNode {
    pit_y: i16,
    pit_cell: u32,
    spill_y: i16,
    spill_cell: u32,
    spill_outside_cell: u32,
    parent: u32,
    left: u32,
    right: u32,
    subtree_cells: u32,
    own_start: u32,
    own_len: u32,
}

struct DepressionTree {
    nodes: Vec<DepNode>,
    cell_dep: Vec<u32>,
    dep_cells: Vec<u32>,
}

fn sort_non_ocean_cells(orig_dm: &[i16], flags: &[u8]) -> Vec<u32> {
    let mut min_dm = i16::MAX;
    let mut max_dm = i16::MIN;
    let mut non_ocean_count = 0usize;
    for (&h, &f) in orig_dm.iter().zip(flags.iter()) {
        if (f & FLAG_OCEAN) == 0 {
            min_dm = min_dm.min(h);
            max_dm = max_dm.max(h);
            non_ocean_count += 1;
        }
    }
    if non_ocean_count == 0 {
        return Vec::new();
    }
    let num_buckets = (i32::from(max_dm) - i32::from(min_dm) + 1) as usize;
    let mut counts = vec![0u32; num_buckets];
    for (&h, &f) in orig_dm.iter().zip(flags.iter()) {
        if (f & FLAG_OCEAN) == 0 {
            counts[(i32::from(h) - i32::from(min_dm)) as usize] += 1;
        }
    }
    let mut offsets = vec![0u32; num_buckets];
    let mut total = 0u32;
    for (o, &c) in offsets.iter_mut().zip(&counts) {
        *o = total;
        total += c;
    }
    let mut sorted = vec![0u32; non_ocean_count];
    for (idx, (&h, &f)) in orig_dm.iter().zip(flags.iter()).enumerate() {
        if (f & FLAG_OCEAN) == 0 {
            let b = (i32::from(h) - i32::from(min_dm)) as usize;
            let dst = offsets[b] as usize;
            sorted[dst] = idx as u32;
            offsets[b] += 1;
        }
    }
    sorted
}

fn uf_find(uf_parent: &mut [u32], mut x: u32) -> u32 {
    while uf_parent[x as usize] != x {
        let p = uf_parent[x as usize];
        uf_parent[x as usize] = uf_parent[p as usize];
        x = p;
    }
    x
}

fn uf_union(
    uf_parent: &mut [u32],
    uf_rank: &mut [u8],
    comp_dep: &mut [u32],
    a: u32,
    b: u32,
) -> u32 {
    let ra = uf_find(uf_parent, a);
    let rb = uf_find(uf_parent, b);
    if ra == rb {
        return ra;
    }
    let is_ext = comp_dep[ra as usize] == EXTERNAL_DEP || comp_dep[rb as usize] == EXTERNAL_DEP;
    let new_root = match uf_rank[ra as usize].cmp(&uf_rank[rb as usize]) {
        std::cmp::Ordering::Less => {
            uf_parent[ra as usize] = rb;
            rb
        }
        std::cmp::Ordering::Greater => {
            uf_parent[rb as usize] = ra;
            ra
        }
        std::cmp::Ordering::Equal => {
            uf_parent[rb as usize] = ra;
            uf_rank[ra as usize] = uf_rank[ra as usize].saturating_add(1);
            ra
        }
    };
    if is_ext {
        comp_dep[new_root as usize] = EXTERNAL_DEP;
    }
    new_root
}

fn collect_active_neighbor_roots(
    dim: usize,
    dim_i: i32,
    ux: i32,
    uz: i32,
    orig_dm: &[i16],
    active: &[bool],
    uf_parent: &mut [u32],
) -> ([(u32, u32); 8], usize) {
    let mut roots = [(0u32, 0u32); 8];
    let mut root_count = 0usize;
    for (dx, dz, _) in NEIGHBORS_8 {
        let nx = ux + dx;
        let nz = uz + dz;
        if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
            continue;
        }
        let nb = nz as usize * dim + nx as usize;
        if !active[nb] {
            continue;
        }
        let r = uf_find(uf_parent, nb as u32);
        if let Some(pos) = roots[..root_count].iter().position(|&(rr, _)| rr == r) {
            if orig_dm[nb] < orig_dm[roots[pos].1 as usize] {
                roots[pos].1 = nb as u32;
            }
        } else {
            roots[root_count] = (r, nb as u32);
            root_count += 1;
        }
    }
    (roots, root_count)
}

fn build_depression_tree(dim: usize, orig_dm: &[i16], flags: &[u8]) -> DepressionTree {
    let n = dim * dim;
    let dim_i = dim as i32;
    let external = n as u32;
    let sorted_cells = sort_non_ocean_cells(orig_dm, flags);

    let mut uf_parent: Vec<u32> = (0..=external).collect();
    let mut uf_rank = vec![0u8; n + 1];
    let mut comp_dep = vec![NONE; n + 1];
    comp_dep[external as usize] = EXTERNAL_DEP;

    let mut active = vec![false; n];
    for (idx, &f) in flags.iter().enumerate() {
        if (f & FLAG_OCEAN) != 0 {
            active[idx] = true;
            uf_union(
                &mut uf_parent,
                &mut uf_rank,
                &mut comp_dep,
                idx as u32,
                external,
            );
        }
    }

    let mut nodes: Vec<DepNode> = Vec::new();
    let mut cell_dep = vec![NONE; n];

    for &u in &sorted_cells {
        let u_idx = u as usize;
        active[u_idx] = true;
        let ux = (u_idx % dim) as i32;
        let uz = (u_idx / dim) as i32;
        let is_border = is_border_cell(ux as usize, uz as usize, dim);

        let (roots, root_count) =
            collect_active_neighbor_roots(dim, dim_i, ux, uz, orig_dm, &active, &mut uf_parent);

        let has_external = is_border
            || roots[..root_count]
                .iter()
                .any(|&(r, _)| comp_dep[r as usize] == EXTERNAL_DEP);

        if has_external {
            let ext_cell = if is_border {
                u
            } else {
                roots[..root_count]
                    .iter()
                    .filter(|&&(r, _)| comp_dep[r as usize] == EXTERNAL_DEP)
                    .min_by_key(|&&(_, nb)| orig_dm[nb as usize])
                    .map_or(u, |&(_, nb)| nb)
            };
            for &(r, _) in &roots[..root_count] {
                if comp_dep[r as usize] != EXTERNAL_DEP {
                    let d = comp_dep[r as usize] as usize;
                    nodes[d].spill_y = orig_dm[u_idx];
                    nodes[d].spill_cell = u;
                    nodes[d].spill_outside_cell = ext_cell;
                    nodes[d].parent = NONE;
                    uf_union(&mut uf_parent, &mut uf_rank, &mut comp_dep, r, external);
                }
            }
            uf_union(&mut uf_parent, &mut uf_rank, &mut comp_dep, u, external);
        } else if root_count == 0 {
            let d = nodes.len() as u32;
            nodes.push(DepNode {
                pit_y: orig_dm[u_idx],
                pit_cell: u,
                spill_y: i16::MAX,
                spill_cell: NONE,
                spill_outside_cell: NONE,
                parent: NONE,
                left: NONE,
                right: NONE,
                subtree_cells: 0,
                own_start: 0,
                own_len: 0,
            });
            comp_dep[u_idx] = d;
            cell_dep[u_idx] = d;
        } else if root_count == 1 {
            let r0 = roots[0].0;
            let d = comp_dep[r0 as usize];
            let nr = uf_union(&mut uf_parent, &mut uf_rank, &mut comp_dep, u, r0);
            comp_dep[nr as usize] = d;
            cell_dep[u_idx] = d;
        } else {
            merge_depression_roots(
                u,
                orig_dm[u_idx],
                &roots[..root_count],
                &mut uf_parent,
                &mut uf_rank,
                &mut comp_dep,
                &mut nodes,
                &mut cell_dep,
            );
        }
    }

    finalize_depression_tree(nodes, cell_dep, &sorted_cells)
}

#[allow(clippy::too_many_arguments)]
fn merge_depression_roots(
    u: u32,
    u_dm: i16,
    roots: &[(u32, u32)],
    uf_parent: &mut [u32],
    uf_rank: &mut [u8],
    comp_dep: &mut [u32],
    nodes: &mut Vec<DepNode>,
    cell_dep: &mut [u32],
) {
    let (mut cur_root, mut cur_nb) = roots[0];
    let mut cur_dep = comp_dep[cur_root as usize];
    for &(r_i, nb_i) in &roots[1..] {
        let d_i = comp_dep[r_i as usize];
        let p = nodes.len() as u32;
        let (pit_y, pit_cell) = if nodes[cur_dep as usize].pit_y <= nodes[d_i as usize].pit_y {
            (
                nodes[cur_dep as usize].pit_y,
                nodes[cur_dep as usize].pit_cell,
            )
        } else {
            (nodes[d_i as usize].pit_y, nodes[d_i as usize].pit_cell)
        };
        nodes.push(DepNode {
            pit_y,
            pit_cell,
            spill_y: i16::MAX,
            spill_cell: NONE,
            spill_outside_cell: NONE,
            parent: NONE,
            left: cur_dep,
            right: d_i,
            subtree_cells: 0,
            own_start: 0,
            own_len: 0,
        });
        nodes[cur_dep as usize].parent = p;
        nodes[cur_dep as usize].spill_y = u_dm;
        nodes[cur_dep as usize].spill_cell = u;
        nodes[cur_dep as usize].spill_outside_cell = nb_i;

        nodes[d_i as usize].parent = p;
        nodes[d_i as usize].spill_y = u_dm;
        nodes[d_i as usize].spill_cell = u;
        nodes[d_i as usize].spill_outside_cell = cur_nb;

        cur_root = uf_union(uf_parent, uf_rank, comp_dep, cur_root, r_i);
        comp_dep[cur_root as usize] = p;
        cur_dep = p;
        if nb_i < cur_nb {
            cur_nb = nb_i;
        }
    }
    let nr = uf_union(uf_parent, uf_rank, comp_dep, u, cur_root);
    comp_dep[nr as usize] = cur_dep;
    cell_dep[u as usize] = cur_dep;
}

fn finalize_depression_tree(
    mut nodes: Vec<DepNode>,
    cell_dep: Vec<u32>,
    sorted_cells: &[u32],
) -> DepressionTree {
    for &u in sorted_cells {
        let d = cell_dep[u as usize];
        if d != NONE {
            nodes[d as usize].own_len += 1;
        }
    }

    let mut total_dep_cells = 0u32;
    for node in &mut nodes {
        node.own_start = total_dep_cells;
        total_dep_cells += node.own_len;
    }

    let mut cursor: Vec<u32> = nodes.iter().map(|n| n.own_start).collect();
    let mut dep_cells = vec![0u32; total_dep_cells as usize];
    for &u in sorted_cells {
        let d = cell_dep[u as usize];
        if d != NONE {
            let dst = cursor[d as usize] as usize;
            dep_cells[dst] = u;
            cursor[d as usize] += 1;
        }
    }

    for d in 0..nodes.len() {
        let left_cells = if nodes[d].left == NONE {
            0
        } else {
            nodes[nodes[d].left as usize].subtree_cells
        };
        let right_cells = if nodes[d].right == NONE {
            0
        } else {
            nodes[nodes[d].right as usize].subtree_cells
        };
        nodes[d].subtree_cells = nodes[d].own_len + left_cells + right_cells;
    }

    DepressionTree {
        nodes,
        cell_dep,
        dep_cells,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum DepState {
    Dry,
    Endorheic { water_y: i16 },
    OverflowingLake { water_y: i16, q_out: f32 },
    BreachedDimple { q_out: f32 },
    Merged,
}

impl DepState {
    fn is_overflowing(self) -> bool {
        matches!(
            self,
            Self::OverflowingLake { .. } | Self::BreachedDimple { .. }
        )
    }
}

struct EulerTour {
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl EulerTour {
    fn build(nodes: &[DepNode]) -> Self {
        let m = nodes.len();
        let mut tin = vec![0u32; m];
        let mut tout = vec![0u32; m];
        let mut timer = 0u32;
        let mut stack: Vec<(u32, bool)> = Vec::new();
        for (d, node) in nodes.iter().enumerate() {
            if node.parent != NONE {
                continue;
            }
            stack.push((d as u32, false));
            while let Some((u, exit)) = stack.pop() {
                if exit {
                    tout[u as usize] = timer;
                } else {
                    timer += 1;
                    tin[u as usize] = timer;
                    stack.push((u, true));
                    let rn = &nodes[u as usize];
                    if rn.right != NONE {
                        stack.push((rn.right, false));
                    }
                    if rn.left != NONE {
                        stack.push((rn.left, false));
                    }
                }
            }
        }
        Self { tin, tout }
    }

    fn is_in_subtree(&self, node: u32, ancestor: u32) -> bool {
        let a = ancestor as usize;
        let n = node as usize;
        self.tin[a] <= self.tin[n] && self.tin[n] <= self.tout[a]
    }
}

fn compute_unfilled_acc_and_pits(
    dim: usize,
    flags: &[u8],
    cell_runoff: &[f32],
    downstream_unfilled: &[u32],
    tree: &DepressionTree,
) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let n = downstream_unfilled.len();
    let mut in_degree = vec![0u8; n];
    for &ds in downstream_unfilled {
        if ds != NONE {
            in_degree[ds as usize] = in_degree[ds as usize].saturating_add(1);
        }
    }

    let mut acc = cell_runoff.to_vec();
    let mut queue = VecDeque::new();
    for (i, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i as u32);
        }
    }

    let mut topo = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        let ds = downstream_unfilled[u as usize];
        if ds == NONE {
            continue;
        }
        let ds_idx = ds as usize;
        acc[ds_idx] += acc[u as usize];
        in_degree[ds_idx] = in_degree[ds_idx].saturating_sub(1);
        if in_degree[ds_idx] == 0 {
            queue.push_back(ds);
        }
    }

    let mut pit_dep_of = vec![NONE; n];
    for &u in topo.iter().rev() {
        let u_idx = u as usize;
        let ds = downstream_unfilled[u_idx];
        if ds == NONE {
            let cx = u_idx % dim;
            let cz = u_idx / dim;
            if (flags[u_idx] & FLAG_OCEAN) == 0 && !is_border_cell(cx, cz, dim) {
                pit_dep_of[u_idx] = tree.cell_dep[u_idx];
            }
        } else {
            pit_dep_of[u_idx] = pit_dep_of[ds as usize];
        }
    }

    let mut direct_inflow = vec![0.0_f32; tree.nodes.len()];
    for (u_idx, &ds) in downstream_unfilled.iter().enumerate() {
        if ds == NONE && pit_dep_of[u_idx] != NONE {
            direct_inflow[pit_dep_of[u_idx] as usize] += acc[u_idx];
        }
    }

    (acc, pit_dep_of, direct_inflow)
}

fn evaluate_dep_node(tree: &DepressionTree, orig_dm: &[i16], d: usize, q: f32) -> (DepState, f32) {
    let node = &tree.nodes[d];
    let loss_max = LAKE_LOSS_PER_CELL * node.subtree_cells as f32;
    let depth_max = node.spill_y - node.pit_y;
    if q > loss_max {
        if node.subtree_cells >= MIN_LAKE_CELLS && depth_max >= MIN_LAKE_DEPTH_DM {
            let q_out = q - loss_max;
            (
                DepState::OverflowingLake {
                    water_y: node.spill_y,
                    q_out,
                },
                q_out,
            )
        } else {
            (DepState::BreachedDimple { q_out: q }, q)
        }
    } else {
        let target_cells = (q / LAKE_LOSS_PER_CELL).floor() as u32;
        if target_cells < MIN_LAKE_CELLS {
            return (DepState::Dry, 0.0);
        }
        let left_cells = if node.left == NONE {
            0
        } else {
            tree.nodes[node.left as usize].subtree_cells
        };
        let right_cells = if node.right == NONE {
            0
        } else {
            tree.nodes[node.right as usize].subtree_cells
        };
        let child_cells = left_cells + right_cells;
        let own =
            &tree.dep_cells[node.own_start as usize..(node.own_start + node.own_len) as usize];
        let need_own = target_cells.saturating_sub(child_cells) as usize;
        let mut y_eq = if own.is_empty() || need_own >= own.len() {
            node.spill_y
        } else {
            orig_dm[own[need_own] as usize].min(node.spill_y)
        };
        let mut actual = child_cells + own.partition_point(|&c| orig_dm[c as usize] < y_eq) as u32;
        if actual < target_cells && y_eq < node.spill_y {
            y_eq += 1;
            actual = child_cells + own.partition_point(|&c| orig_dm[c as usize] < y_eq) as u32;
        }
        if actual >= MIN_LAKE_CELLS && (y_eq - node.pit_y) >= MIN_LAKE_DEPTH_DM {
            (DepState::Endorheic { water_y: y_eq }, 0.0)
        } else {
            (DepState::Dry, 0.0)
        }
    }
}

fn receiving_dep_in_subtree(
    tree: &DepressionTree,
    euler: &EulerTour,
    spill_outside_cell: u32,
    target_root: u32,
    pit_dep_of: &[u32],
) -> u32 {
    if spill_outside_cell != NONE {
        let cand = pit_dep_of[spill_outside_cell as usize];
        if cand != NONE && euler.is_in_subtree(cand, target_root) {
            return cand;
        }
    }
    let fallback = tree.cell_dep[tree.nodes[target_root as usize].pit_cell as usize];
    if fallback != NONE && euler.is_in_subtree(fallback, target_root) {
        fallback
    } else {
        target_root
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_top_depression(
    top: u32,
    tree: &DepressionTree,
    euler: &EulerTour,
    orig_dm: &[i16],
    pit_dep_of: &[u32],
    direct_inflow: &mut [f32],
    state: &mut [DepState],
    total_inflow: &mut [f32],
    spilled_to_sib: &mut [f32],
    stack: &mut Vec<u32>,
    work: &mut VecDeque<(u32, f32)>,
) {
    stack.clear();
    work.clear();
    stack.push(top);
    while let Some(d) = stack.pop() {
        let node = &tree.nodes[d as usize];
        let q = direct_inflow[d as usize];
        if q > 0.0 {
            work.push_back((d, q));
        }
        if node.left != NONE {
            stack.push(node.left);
        }
        if node.right != NONE {
            stack.push(node.right);
        }
    }

    while let Some((mut cur, mut dq)) = work.pop_front() {
        if dq <= 0.0 {
            continue;
        }
        while state[cur as usize] == DepState::Merged {
            cur = tree.nodes[cur as usize].parent;
        }
        loop {
            total_inflow[cur as usize] += dq;
            let (new_st, surp) =
                evaluate_dep_node(tree, orig_dm, cur as usize, total_inflow[cur as usize]);
            state[cur as usize] = new_st;
            if surp <= 0.0 || cur == top {
                break;
            }
            let par = tree.nodes[cur as usize].parent;
            let sib = if tree.nodes[par as usize].left == cur {
                tree.nodes[par as usize].right
            } else {
                tree.nodes[par as usize].left
            };
            if state[sib as usize].is_overflowing() {
                state[cur as usize] = DepState::Merged;
                state[sib as usize] = DepState::Merged;
                let true_combined = total_inflow[cur as usize] + total_inflow[sib as usize]
                    - spilled_to_sib[cur as usize]
                    - spilled_to_sib[sib as usize];
                dq = (true_combined - total_inflow[par as usize]).max(0.0);
                cur = par;
            } else {
                let delta_spill = surp - spilled_to_sib[cur as usize];
                if delta_spill > 1e-6 {
                    spilled_to_sib[cur as usize] = surp;
                    let recv = receiving_dep_in_subtree(
                        tree,
                        euler,
                        tree.nodes[cur as usize].spill_outside_cell,
                        sib,
                        pit_dep_of,
                    );
                    work.push_back((recv, delta_spill));
                }
                break;
            }
        }
    }

    if let DepState::OverflowingLake { q_out, .. } | DepState::BreachedDimple { q_out } =
        state[top as usize]
    {
        let out_cell = tree.nodes[top as usize].spill_outside_cell;
        if out_cell != NONE {
            let target = pit_dep_of[out_cell as usize];
            if target != NONE {
                direct_inflow[target as usize] += q_out;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn route_breached_dimple(
    dim: usize,
    d: u32,
    tree: &DepressionTree,
    flags: &[u8],
    downstream: &mut [u32],
    breach_stamp: &mut [u32],
    stamp: u32,
    stack: &mut Vec<u32>,
    queue: &mut VecDeque<u32>,
) {
    let spill_cell = tree.nodes[d as usize].spill_cell;
    let spill_out = tree.nodes[d as usize].spill_outside_cell;
    if spill_cell == NONE {
        return;
    }

    stack.clear();
    stack.push(d);
    while let Some(u_dep) = stack.pop() {
        let node = &tree.nodes[u_dep as usize];
        let start = node.own_start as usize;
        let end = start + node.own_len as usize;
        for &c in &tree.dep_cells[start..end] {
            breach_stamp[c as usize] = stamp;
        }
        if node.left != NONE {
            stack.push(node.left);
        }
        if node.right != NONE {
            stack.push(node.right);
        }
    }

    let sc_idx = spill_cell as usize;
    if !is_border_cell(sc_idx % dim, sc_idx / dim, dim)
        && (flags[sc_idx] & FLAG_OCEAN) == 0
        && spill_out != NONE
        && spill_out != spill_cell
        && breach_stamp[spill_out as usize] != stamp
        && downstream[spill_out as usize] != spill_cell
    {
        downstream[sc_idx] = spill_out;
    }

    queue.clear();
    queue.push_back(spill_cell);
    let dim_i = dim as i32;
    while let Some(u) = queue.pop_front() {
        let u_idx = u as usize;
        let ux = (u_idx % dim) as i32;
        let uz = (u_idx / dim) as i32;
        for (dx, dz, _) in NEIGHBORS_8 {
            let nx = ux + dx;
            let nz = uz + dz;
            if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                continue;
            }
            let w = nz as usize * dim + nx as usize;
            if breach_stamp[w] == stamp {
                breach_stamp[w] = 0;
                downstream[w] = u;
                queue.push_back(w as u32);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LakeInfo {
    water_y: i16,
    inflow: f32,
}

struct HydrologySolve {
    lake_water_y: Vec<i16>,
    lake_id: Vec<u32>,
    downstream: Vec<u32>,
    acc: Vec<f32>,
    overflowing_lakes: Vec<(usize, u32, f32)>,
    lakes: Vec<LakeInfo>,
}

fn solve_water_balance_and_flow(
    dim: usize,
    orig_dm: &[i16],
    flags: &mut [u8],
    cell_runoff: &[f32],
    downstream_unfilled: &[u32],
    tree: &DepressionTree,
) -> HydrologySolve {
    let n = dim * dim;
    let m = tree.nodes.len();
    let (_, pit_dep_of, mut direct_inflow) =
        compute_unfilled_acc_and_pits(dim, flags, cell_runoff, downstream_unfilled, tree);
    let euler = EulerTour::build(&tree.nodes);

    let mut tops: Vec<u32> = tree
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(d, node)| {
            (node.parent == NONE && node.spill_cell != NONE).then_some(d as u32)
        })
        .collect();
    tops.sort_unstable_by(|&a, &b| {
        tree.nodes[b as usize]
            .spill_y
            .cmp(&tree.nodes[a as usize].spill_y)
            .then_with(|| a.cmp(&b))
    });

    let mut state = vec![DepState::Dry; m];
    let mut total_inflow = vec![0.0_f32; m];
    let mut spilled_to_sib = vec![0.0_f32; m];
    let mut stack = Vec::new();
    let mut work = VecDeque::new();

    for &top in &tops {
        solve_top_depression(
            top,
            tree,
            &euler,
            orig_dm,
            &pit_dep_of,
            &mut direct_inflow,
            &mut state,
            &mut total_inflow,
            &mut spilled_to_sib,
            &mut stack,
            &mut work,
        );
    }

    let mut bfs_queue = VecDeque::new();
    materialize_lakes_and_flow(
        dim,
        n,
        orig_dm,
        flags,
        cell_runoff,
        downstream_unfilled,
        tree,
        &state,
        &total_inflow,
        &mut stack,
        &mut bfs_queue,
    )
}

#[allow(clippy::too_many_arguments)]
fn materialize_lakes_and_flow(
    dim: usize,
    n: usize,
    orig_dm: &[i16],
    flags: &mut [u8],
    cell_runoff: &[f32],
    downstream_unfilled: &[u32],
    tree: &DepressionTree,
    state: &[DepState],
    total_inflow: &[f32],
    stack: &mut Vec<u32>,
    queue: &mut VecDeque<u32>,
) -> HydrologySolve {
    let mut lake_water_y = vec![NO_LAKE; n];
    let mut lake_id = vec![NONE; n];
    for (&f, cell) in flags.iter().zip(lake_water_y.iter_mut()) {
        if (f & FLAG_OCEAN) != 0 {
            *cell = 0;
        }
    }

    let mut downstream = downstream_unfilled.to_vec();
    let mut breach_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut next_lake_id = 0u32;
    let mut overflowing_lakes: Vec<(usize, u32, f32)> = Vec::new();
    let mut lakes: Vec<LakeInfo> = Vec::new();

    for (d, &st) in state.iter().enumerate() {
        match st {
            DepState::OverflowingLake { water_y, q_out } => {
                let lid = next_lake_id;
                next_lake_id += 1;
                lakes.push(LakeInfo {
                    water_y,
                    inflow: total_inflow[d],
                });
                paint_lake_subtree(
                    d as u32,
                    lid,
                    water_y,
                    tree,
                    orig_dm,
                    flags,
                    &mut lake_water_y,
                    &mut lake_id,
                    stack,
                );
                overflowing_lakes.push((d, lid, q_out));
            }
            DepState::Endorheic { water_y } => {
                let lid = next_lake_id;
                next_lake_id += 1;
                lakes.push(LakeInfo {
                    water_y,
                    inflow: total_inflow[d],
                });
                paint_lake_subtree(
                    d as u32,
                    lid,
                    water_y,
                    tree,
                    orig_dm,
                    flags,
                    &mut lake_water_y,
                    &mut lake_id,
                    stack,
                );
            }
            DepState::BreachedDimple { .. } => {
                stamp += 1;
                route_breached_dimple(
                    dim,
                    d as u32,
                    tree,
                    flags,
                    &mut downstream,
                    &mut breach_stamp,
                    stamp,
                    stack,
                    queue,
                );
            }
            DepState::Dry | DepState::Merged => {}
        }
    }

    for (c, ds) in downstream.iter_mut().enumerate() {
        if (flags[c] & FLAG_LAKE) != 0 {
            *ds = NONE;
        }
    }

    let outlet_seed = connect_overflowing_outlets(
        dim,
        orig_dm,
        flags,
        tree,
        &lake_id,
        &mut downstream,
        &overflowing_lakes,
    );

    let acc = compute_flow_accumulation_weighted(&downstream, flags, cell_runoff, &outlet_seed);
    HydrologySolve {
        lake_water_y,
        lake_id,
        downstream,
        acc,
        overflowing_lakes,
        lakes,
    }
}

#[allow(clippy::too_many_arguments)]
fn erode_overflowing_sills(
    dim: usize,
    world_size_meters: f32,
    orig_dm: &[i16],
    loose_q: &[u16],
    flags: &[u8],
    downstream_unfilled: &[u32],
    tree: &DepressionTree,
    solve: &HydrologySolve,
    push_array: &PushArray,
    geology: &Geology,
    eroded_dm: &mut [i16],
) -> bool {
    let mut lakes = solve.overflowing_lakes.clone();
    lakes.sort_unstable_by(|a, b| {
        tree.nodes[a.0]
            .spill_y
            .cmp(&tree.nodes[b.0].spill_y)
            .then_with(|| a.0.cmp(&b.0))
    });

    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let mut changed = false;
    let mut inward = Vec::new();
    let mut outward = Vec::new();
    let mut profile = Vec::new();
    let mut profile_rock_res = Vec::new();

    for (d, lid, q_out) in lakes {
        if q_out <= 0.0 {
            continue;
        }
        let node = &tree.nodes[d];
        if node.spill_cell == NONE || node.spill_y <= node.pit_y {
            continue;
        }
        let budget = SILL_EROSION_COEFF * q_out.powf(SILL_EROSION_POWER);
        let q_ratio = q_out / BROOK_INIT_RUNOFF;
        let max_cut_m = if q_ratio <= 1.0 {
            4.0 * q_ratio
        } else {
            (4.0 + 9.0 * q_ratio.ln()).min(MAX_SILL_CUT_METERS)
        };
        let max_cut_dm = (max_cut_m * 10.0).round() as i16;

        inward.clear();
        if !trace_sill_inward_path(
            dim,
            node.spill_cell,
            lid,
            node.pit_y,
            &solve.lake_id,
            downstream_unfilled,
            eroded_dm,
            &mut inward,
        ) {
            continue;
        }
        let floor_y = eroded_dm[*inward.last().expect("non-empty inward path") as usize];
        if floor_y >= node.spill_y {
            continue;
        }

        outward.clear();
        let Some(base_y) = trace_sill_outward_path(
            dim,
            node,
            lid,
            floor_y,
            flags,
            solve,
            eroded_dm,
            &mut outward,
        ) else {
            continue;
        };

        let min_cut_y = floor_y
            .max(base_y)
            .max(node.spill_y.saturating_sub(max_cut_dm));
        if min_cut_y >= node.spill_y {
            continue;
        }

        profile.clear();
        profile.extend_from_slice(&inward);
        profile.push(node.spill_cell);
        profile.extend_from_slice(&outward);

        profile_rock_res.clear();
        profile_rock_res.reserve(profile.len());
        for &c in &profile {
            let c_idx = c as usize;
            let cx = c_idx % dim;
            let cz = c_idx / dim;
            let x = f64::from(origin + (cx as f32 + 0.5) * step);
            let z = f64::from(origin + (cz as f32 + 0.5) * step);
            let push = push_array.sample(x, z);
            let prov = geology.province_at(x, z);
            let rock = geology.sample_bedrock(x, push.bedrock_y, z, push.strata_shift, prov);
            profile_rock_res.push(BASE_BEDROCK_EROSION_RESISTANCE / rock.erodibility());
        }

        let y_cut = find_sill_cut_y(
            &profile,
            &profile_rock_res,
            orig_dm,
            loose_q,
            min_cut_y,
            node.spill_y,
            budget,
        );
        if y_cut >= node.spill_y {
            continue;
        }

        if carve_sill_trench(&inward, node.spill_cell, &outward, y_cut, base_y, eroded_dm) {
            changed = true;
        }
    }

    changed
}

#[allow(clippy::too_many_arguments)]
fn trace_sill_inward_path(
    dim: usize,
    spill_cell: u32,
    lid: u32,
    pit_y: i16,
    lake_id: &[u32],
    downstream_unfilled: &[u32],
    eroded_dm: &[i16],
    inward: &mut Vec<u32>,
) -> bool {
    let dim_i = dim as i32;
    let sc_idx = spill_cell as usize;
    let sx = (sc_idx % dim) as i32;
    let sz = (sc_idx / dim) as i32;
    let mut best_in: Option<(u32, i16)> = None;
    for (dx, dz, _) in NEIGHBORS_8 {
        let nx = sx + dx;
        let nz = sz + dz;
        if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
            continue;
        }
        let nb = nz as usize * dim + nx as usize;
        if lake_id[nb] == lid && best_in.is_none_or(|(_, best_h)| eroded_dm[nb] < best_h) {
            best_in = Some((nb as u32, eroded_dm[nb]));
        }
    }
    let Some((mut cur, _)) = best_in else {
        return false;
    };

    for _ in 0..MAX_SILL_INWARD_STEPS {
        if cur == NONE || lake_id[cur as usize] != lid || inward.contains(&cur) {
            break;
        }
        inward.push(cur);
        if eroded_dm[cur as usize] <= pit_y {
            break;
        }
        cur = downstream_unfilled[cur as usize];
    }

    !inward.is_empty()
}

#[allow(clippy::too_many_arguments)]
fn trace_sill_outward_path(
    dim: usize,
    node: &DepNode,
    lid: u32,
    floor_y: i16,
    flags: &[u8],
    solve: &HydrologySolve,
    eroded_dm: &[i16],
    outward: &mut Vec<u32>,
) -> Option<i16> {
    let mut cur = node.spill_outside_cell;
    if cur == NONE || cur == node.spill_cell {
        return None;
    }

    let mut base_y = eroded_dm[cur as usize];
    for _ in 0..MAX_SILL_OUTWARD_STEPS {
        let c_idx = cur as usize;
        if solve.lake_id[c_idx] == lid {
            return None;
        }
        if (flags[c_idx] & FLAG_OCEAN) != 0 {
            base_y = 0;
            break;
        }
        if (flags[c_idx] & FLAG_LAKE) != 0 {
            base_y = solve.lake_water_y[c_idx];
            break;
        }
        if eroded_dm[c_idx] <= floor_y {
            base_y = eroded_dm[c_idx];
            break;
        }
        outward.push(cur);
        if is_border_cell(c_idx % dim, c_idx / dim, dim) {
            base_y = eroded_dm[c_idx];
            break;
        }
        let next = solve.downstream[c_idx];
        if next == NONE || next == node.spill_cell || outward.contains(&next) {
            base_y = eroded_dm[c_idx];
            break;
        }
        cur = next;
        base_y = eroded_dm[cur as usize];
    }

    Some(base_y)
}

fn profile_excavation_work(
    profile: &[u32],
    profile_rock_res: &[f32],
    orig_dm: &[i16],
    loose_q: &[u16],
    y_cut: i16,
) -> f32 {
    let mut work = 0.0_f32;
    for (&c, &rock_res) in profile.iter().zip(profile_rock_res) {
        let c_idx = c as usize;
        let h = orig_dm[c_idx];
        if h <= y_cut {
            continue;
        }
        let cut_m = f32::from(h - y_cut) * LAKE_UNIT_METERS;
        let loose_m = f32::from(loose_q[c_idx]) * 0.01;
        let loose_cut = cut_m.min(loose_m);
        let rock_cut = (cut_m - loose_cut).max(0.0);
        work += loose_cut + rock_cut * rock_res;
    }
    work
}

fn find_sill_cut_y(
    profile: &[u32],
    profile_rock_res: &[f32],
    orig_dm: &[i16],
    loose_q: &[u16],
    min_cut_y: i16,
    spill_y: i16,
    budget: f32,
) -> i16 {
    let mut lo = min_cut_y;
    let mut hi = spill_y;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if profile_excavation_work(profile, profile_rock_res, orig_dm, loose_q, mid) <= budget {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn carve_sill_trench(
    inward: &[u32],
    spill_cell: u32,
    outward: &[u32],
    y_cut: i16,
    base_y: i16,
    eroded_dm: &mut [i16],
) -> bool {
    let mut changed = false;
    for &c in inward {
        let c_idx = c as usize;
        if eroded_dm[c_idx] > y_cut {
            eroded_dm[c_idx] = y_cut;
            changed = true;
        }
    }
    let sc_idx = spill_cell as usize;
    if eroded_dm[sc_idx] > y_cut {
        eroded_dm[sc_idx] = y_cut;
        changed = true;
    }
    for (step_i, &c) in outward.iter().enumerate() {
        let target = if base_y < y_cut {
            let drop_dm = ((step_i + 1) as i32).min(i32::from(y_cut - base_y));
            y_cut - drop_dm as i16
        } else {
            y_cut
        };
        let c_idx = c as usize;
        if eroded_dm[c_idx] > target {
            eroded_dm[c_idx] = target;
            changed = true;
        }
    }
    changed
}

fn connect_overflowing_outlets(
    dim: usize,
    orig_dm: &[i16],
    flags: &[u8],
    tree: &DepressionTree,
    lake_id: &[u32],
    downstream: &mut [u32],
    overflowing_lakes: &[(usize, u32, f32)],
) -> HashMap<usize, f32> {
    let mut outlet_seed: HashMap<usize, f32> = HashMap::with_capacity(overflowing_lakes.len());
    let dim_i = dim as i32;
    for &(d, lid, q_out) in overflowing_lakes {
        let spill_cell = tree.nodes[d].spill_cell;
        let spill_out = tree.nodes[d].spill_outside_cell;
        if spill_cell == NONE {
            continue;
        }
        let sc_idx = spill_cell as usize;
        let sx = (sc_idx % dim) as i32;
        let sz = (sc_idx / dim) as i32;
        let mut best_exit: Option<(usize, i16)> = None;
        for (dx, dz, _) in NEIGHBORS_8 {
            let nx = sx + dx;
            let nz = sz + dz;
            if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                continue;
            }
            let nb = nz as usize * dim + nx as usize;
            if lake_id[nb] == lid && best_exit.is_none_or(|(_, best_h)| orig_dm[nb] < best_h) {
                best_exit = Some((nb, orig_dm[nb]));
            }
        }
        if let Some((exit_cell, _)) = best_exit {
            downstream[exit_cell] = spill_cell;
            if !is_border_cell(sx as usize, sz as usize, dim)
                && (flags[sc_idx] & (FLAG_OCEAN | FLAG_LAKE)) == 0
                && spill_out != NONE
                && spill_out != spill_cell
                && (downstream[sc_idx] == NONE || lake_id[downstream[sc_idx] as usize] == lid)
            {
                downstream[sc_idx] = spill_out;
            }
            outlet_seed.insert(exit_cell, q_out);
        }
    }
    outlet_seed
}

#[allow(clippy::too_many_arguments)]
fn paint_lake_subtree(
    root_dep: u32,
    lid: u32,
    water_y: i16,
    tree: &DepressionTree,
    orig_dm: &[i16],
    flags: &mut [u8],
    lake_water_y: &mut [i16],
    lake_id: &mut [u32],
    stack: &mut Vec<u32>,
) {
    stack.clear();
    stack.push(root_dep);
    while let Some(d) = stack.pop() {
        let node = &tree.nodes[d as usize];
        let start = node.own_start as usize;
        let end = start + node.own_len as usize;
        for &c in &tree.dep_cells[start..end] {
            let c_idx = c as usize;
            if orig_dm[c_idx] < water_y {
                flags[c_idx] |= FLAG_LAKE;
                lake_water_y[c_idx] = water_y;
                lake_id[c_idx] = lid;
            }
        }
        if node.left != NONE {
            stack.push(node.left);
        }
        if node.right != NONE {
            stack.push(node.right);
        }
    }
}

fn compute_flow_accumulation_weighted(
    downstream: &[u32],
    flags: &[u8],
    cell_runoff: &[f32],
    outlet_seed: &HashMap<usize, f32>,
) -> Vec<f32> {
    let n = downstream.len();
    let mut in_degree = vec![0u8; n];
    for &ds in downstream {
        if ds != NONE && (flags[ds as usize] & FLAG_LAKE) == 0 {
            in_degree[ds as usize] = in_degree[ds as usize].saturating_add(1);
        }
    }

    let mut acc = vec![0.0_f32; n];
    let mut queue = VecDeque::new();
    for i in 0..n {
        if (flags[i] & FLAG_LAKE) != 0 {
            acc[i] = outlet_seed.get(&i).copied().unwrap_or(0.0);
        } else if (flags[i] & FLAG_OCEAN) == 0 {
            acc[i] = cell_runoff[i];
        }
        if in_degree[i] == 0 {
            queue.push_back(i as u32);
        }
    }

    while let Some(u) = queue.pop_front() {
        let u_idx = u as usize;
        let ds = downstream[u_idx];
        if ds == NONE {
            continue;
        }
        let ds_idx = ds as usize;
        if (flags[ds_idx] & FLAG_LAKE) != 0 {
            continue;
        }
        acc[ds_idx] += acc[u_idx];
        in_degree[ds_idx] = in_degree[ds_idx].saturating_sub(1);
        if in_degree[ds_idx] == 0 {
            queue.push_back(ds);
        }
    }

    acc
}

struct RiverNode {
    cell: u32,
    x: f32,
    z: f32,
    orig_x: f32,
    orig_z: f32,
    next: Option<usize>,
    prev: Option<usize>,
    in_count: u32,
    is_terminal: bool,
    is_ocean: bool,
    is_lake: bool,
    acc: f32,
    surf_y: f32,
    water_y: f32,
    bed_y: f32,
    channel_half_width: f32,
    wall_slope: f32,
}

fn channel_half_width_for_acc(acc: f32) -> f32 {
    let q_norm = (acc / BROOK_INIT_RUNOFF).max(1.0);
    1.5 * q_norm.powf(0.55)
}

fn filter_isolated_lakes(
    dim: usize,
    orig_dm: &[i16],
    lakes: &[LakeInfo],
    connected_lakes: &HashSet<u32>,
    flags: &mut [u8],
    lake_water_y: &mut [i16],
    lake_id: &mut [u32],
) {
    let n = dim * dim;
    let dim_i = dim as i32;
    let mut iso_cells: HashMap<u32, Vec<u32>> = HashMap::new();
    for (idx, lid) in lake_id.iter_mut().enumerate() {
        if *lid != NONE && !connected_lakes.contains(lid) {
            iso_cells.entry(*lid).or_default().push(idx as u32);
            flags[idx] &= !FLAG_LAKE;
            lake_water_y[idx] = NO_LAKE;
            *lid = NONE;
        }
    }

    if iso_cells.is_empty() {
        return;
    }

    let mut in_sub = vec![0u8; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut next_lid = lakes.len() as u32;

    for (lid_usize, info) in lakes.iter().enumerate() {
        let lid = lid_usize as u32;
        let Some(mut cells) = iso_cells.remove(&lid) else {
            continue;
        };
        let q_shadow = info.inflow * ISOLATED_RAIN_SHADOW_FACTOR;
        let target_cells = (q_shadow / LAKE_LOSS_PER_CELL).floor() as u32;
        if target_cells < MIN_ISOLATED_LAKE_CELLS {
            continue;
        }

        cells.sort_unstable_by(|&a, &b| {
            orig_dm[a as usize]
                .cmp(&orig_dm[b as usize])
                .then_with(|| a.cmp(&b))
        });
        let y_eq = if target_cells as usize >= cells.len() {
            info.water_y
        } else {
            let mut y = orig_dm[cells[target_cells as usize] as usize].min(info.water_y);
            let count = cells.partition_point(|&c| orig_dm[c as usize] < y) as u32;
            if count < target_cells && y < info.water_y {
                y += 1;
            }
            y
        };

        let sub_len = cells.partition_point(|&c| orig_dm[c as usize] < y_eq);
        let sub = &cells[..sub_len];
        if (sub.len() as u32) < MIN_ISOLATED_LAKE_CELLS {
            continue;
        }

        for &c in sub {
            in_sub[c as usize] = 1;
        }

        let mut used_orig_lid = false;
        for &start in sub {
            if in_sub[start as usize] == 0 {
                continue;
            }
            comp.clear();
            queue.clear();
            in_sub[start as usize] = 0;
            queue.push_back(start);
            let mut min_h = orig_dm[start as usize];

            while let Some(u) = queue.pop_front() {
                comp.push(u);
                let u_idx = u as usize;
                min_h = min_h.min(orig_dm[u_idx]);
                let ux = (u_idx % dim) as i32;
                let uz = (u_idx / dim) as i32;
                for (dx, dz, _) in NEIGHBORS_8 {
                    let nx = ux + dx;
                    let nz = uz + dz;
                    if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                        continue;
                    }
                    let nb = nz as usize * dim + nx as usize;
                    if in_sub[nb] != 0 {
                        in_sub[nb] = 0;
                        queue.push_back(nb as u32);
                    }
                }
            }

            if (comp.len() as u32) >= MIN_ISOLATED_LAKE_CELLS
                && (y_eq - min_h) >= MIN_ISOLATED_LAKE_DEPTH_DM
            {
                let assigned_lid = if used_orig_lid {
                    let id = next_lid;
                    next_lid += 1;
                    id
                } else {
                    used_orig_lid = true;
                    lid
                };
                for &c in &comp {
                    let c_idx = c as usize;
                    flags[c_idx] |= FLAG_LAKE;
                    lake_water_y[c_idx] = y_eq;
                    lake_id[c_idx] = assigned_lid;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_river_segments(
    dim: usize,
    world_size_meters: f32,
    seed: u64,
    orig_dm: &[i16],
    eroded_dm: &[i16],
    lake_water_y: &mut [i16],
    flags: &mut [u8],
    lake_id: &mut [u32],
    downstream: &[u32],
    acc: &[f32],
    lakes: &[LakeInfo],
    push_array: &PushArray,
    geology: &Geology,
) -> (Vec<RiverSegment>, Vec<SpringSite>) {
    let nodes = build_river_nodes(
        dim,
        world_size_meters,
        eroded_dm,
        flags,
        lake_id,
        downstream,
        acc,
    );
    let mut nodes = prune_short_rivers(&nodes);
    let mut connected_lakes = HashSet::new();
    for node in &nodes {
        if node.is_lake && (node.in_count > 0 || node.next.is_some()) {
            let lid = lake_id[node.cell as usize];
            if lid != NONE {
                connected_lakes.insert(lid);
            }
        }
    }
    filter_isolated_lakes(
        dim,
        orig_dm,
        lakes,
        &connected_lakes,
        flags,
        lake_water_y,
        lake_id,
    );

    if nodes.is_empty() {
        return (Vec::new(), Vec::new());
    }

    for node in &mut nodes {
        node.channel_half_width = channel_half_width_for_acc(node.acc);
    }

    nudge_springs_into_creases(&mut nodes, world_size_meters, lake_id, dim, push_array);
    smooth_river_nodes(
        &mut nodes,
        seed,
        world_size_meters,
        lake_id,
        dim,
        push_array,
    );
    compute_river_profiles(
        &mut nodes,
        orig_dm,
        eroded_dm,
        lake_water_y,
        push_array,
        geology,
    );
    drain_lakes_to_carved_outlets(
        dim,
        world_size_meters,
        orig_dm,
        lake_water_y,
        flags,
        lake_id,
        &mut nodes,
        push_array,
        geology,
    );
    let segments = build_river_segments(&nodes);
    let springs = extract_spring_sites(&nodes, &segments, seed, push_array, geology);
    (segments, springs)
}

fn prune_short_rivers(nodes: &[RiverNode]) -> Vec<RiverNode> {
    if nodes.is_empty() {
        return Vec::new();
    }

    let n = nodes.len();
    let mut incoming = vec![Vec::new(); n];
    let mut in_deg = vec![0usize; n];
    for (u, node) in nodes.iter().enumerate() {
        if let Some(v) = node.next {
            incoming[v].push(u);
            in_deg[v] += 1;
        }
    }

    let mut queue = VecDeque::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }

    let mut topo = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        if let Some(v) = nodes[u].next {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    let mut upstream_len = vec![0.0_f32; n];
    let mut main_parent: Vec<Option<usize>> = vec![None; n];
    for &u in &topo {
        let Some(v) = nodes[u].next else {
            continue;
        };
        let edge_len = (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
        let cand = upstream_len[u] + edge_len;
        if cand > upstream_len[v] {
            upstream_len[v] = cand;
        }
        let replace = match main_parent[v] {
            None => true,
            Some(best) => {
                nodes[u].acc > nodes[best].acc
                    || ((nodes[u].acc - nodes[best].acc).abs() < 1e-5 && cand > upstream_len[best])
            }
        };
        if replace {
            main_parent[v] = Some(u);
        }
    }

    let mut pruned = vec![false; n];
    for &v in topo.iter().rev() {
        if pruned[v] {
            for &u in &incoming[v] {
                pruned[u] = true;
            }
        } else if nodes[v].next.is_none() {
            for &u in &incoming[v] {
                let branch_len =
                    upstream_len[u] + (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
                if branch_len < MIN_RIVER_LENGTH_METERS {
                    pruned[u] = true;
                }
            }
            if incoming[v].iter().all(|&u| pruned[u]) {
                pruned[v] = true;
            }
        } else if incoming[v].len() > 1 {
            for &u in &incoming[v] {
                if Some(u) != main_parent[v] {
                    let branch_len =
                        upstream_len[u] + (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
                    let significant = nodes[u].acc >= 18.0 || nodes[u].acc >= 0.25 * nodes[v].acc;
                    if branch_len < MIN_RIVER_LENGTH_METERS && !significant {
                        pruned[u] = true;
                    }
                }
            }
        }
    }

    compact_pruned_nodes(nodes, &pruned)
}

fn compact_pruned_nodes(nodes: &[RiverNode], pruned: &[bool]) -> Vec<RiverNode> {
    let n = nodes.len();
    let mut old_to_new = vec![None; n];
    let mut compacted = Vec::with_capacity(n);
    for (i, &is_pruned) in pruned.iter().enumerate() {
        if !is_pruned {
            old_to_new[i] = Some(compacted.len());
            compacted.push(RiverNode {
                cell: nodes[i].cell,
                x: nodes[i].x,
                z: nodes[i].z,
                orig_x: nodes[i].orig_x,
                orig_z: nodes[i].orig_z,
                next: None,
                prev: None,
                in_count: 0,
                is_terminal: nodes[i].is_terminal,
                is_ocean: nodes[i].is_ocean,
                is_lake: nodes[i].is_lake,
                acc: nodes[i].acc,
                surf_y: nodes[i].surf_y,
                water_y: nodes[i].water_y,
                bed_y: nodes[i].bed_y,
                channel_half_width: nodes[i].channel_half_width,
                wall_slope: nodes[i].wall_slope,
            });
        }
    }

    for (old_i, new_i_opt) in old_to_new.iter().enumerate() {
        if let Some(new_i) = *new_i_opt {
            compacted[new_i].next = nodes[old_i].next.and_then(|old_next| old_to_new[old_next]);
        }
    }

    for i in 0..compacted.len() {
        if let Some(next) = compacted[i].next {
            compacted[next].in_count += 1;
        }
    }

    for i in 0..compacted.len() {
        if let Some(next) = compacted[i].next
            && compacted[next].in_count == 1
            && !compacted[next].is_terminal
        {
            compacted[next].prev = Some(i);
        }
    }

    compacted
}

fn spring_required_runoff(orig_y_dm: i16) -> Option<f32> {
    if orig_y_dm < SPRING_MIN_ELEVATION_DM {
        return None;
    }
    let h_m = f32::from(orig_y_dm) * LAKE_UNIT_METERS;
    let min_h_m = f32::from(SPRING_MIN_ELEVATION_DM) * LAKE_UNIT_METERS;
    let h_factor = smoothstep(min_h_m, SPRING_HIGH_ELEVATION_M, h_m);
    Some(LOWLAND_SPRING_RUNOFF - (LOWLAND_SPRING_RUNOFF - HIGHLAND_SPRING_RUNOFF) * h_factor)
}

fn cell_concavity_factor(dim: usize, u: usize, orig_dm: &[i16]) -> f32 {
    let ux = (u % dim) as i32;
    let uz = (u / dim) as i32;
    let dim_i = dim as i32;
    let center = f32::from(orig_dm[u]);
    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    for (dx, dz, _) in NEIGHBORS_8 {
        let nx = ux + dx;
        let nz = uz + dz;
        if nx >= 0 && nz >= 0 && nx < dim_i && nz < dim_i {
            sum += f32::from(orig_dm[nz as usize * dim + nx as usize]);
            count += 1.0;
        }
    }
    if count <= 0.0 {
        return 0.0;
    }
    let avg_diff = (sum / count) - center;
    (avg_diff / 45.0).clamp(0.0, 1.0)
}

fn collect_spring_candidates(
    dim: usize,
    orig_dm: &[i16],
    flags: &[u8],
    downstream: &[u32],
    acc: &[f32],
) -> Vec<(u32, f32)> {
    let n = orig_dm.len();
    let mut has_qualified_feeder = vec![false; n];
    for (u, (&y_dm, (&f, &q))) in orig_dm.iter().zip(flags.iter().zip(acc.iter())).enumerate() {
        if (f & (FLAG_OCEAN | FLAG_LAKE)) != 0 {
            continue;
        }
        if spring_required_runoff(y_dm).is_some_and(|req| q >= req) {
            let ds = downstream[u];
            if ds != NONE {
                has_qualified_feeder[ds as usize] = true;
            }
        }
    }

    let min_h_m = f32::from(SPRING_MIN_ELEVATION_DM) * LAKE_UNIT_METERS;
    let mut candidates = Vec::new();
    for (u, (&y_dm, (&f, &q))) in orig_dm.iter().zip(flags.iter().zip(acc.iter())).enumerate() {
        if (f & (FLAG_OCEAN | FLAG_LAKE)) != 0 || has_qualified_feeder[u] {
            continue;
        }
        let Some(req) = spring_required_runoff(y_dm) else {
            continue;
        };
        if q < req {
            continue;
        }
        let h_m = f32::from(y_dm) * LAKE_UNIT_METERS;
        let h_factor = smoothstep(min_h_m, SPRING_HIGH_ELEVATION_M, h_m);
        let concavity = cell_concavity_factor(dim, u, orig_dm);
        let q_tie = (q / req).min(2.0).sqrt();
        let score = (0.35 + 1.40 * h_factor) * (0.65 + 0.85 * concavity) * q_tie;
        candidates.push((u as u32, score));
    }
    candidates.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    candidates
}

fn trace_land_rivers(
    dim: usize,
    world_size_meters: f32,
    orig_dm: &[i16],
    flags: &[u8],
    downstream: &[u32],
    acc: &[f32],
) -> Vec<bool> {
    let n = dim * dim;
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let candidates = collect_spring_candidates(dim, orig_dm, flags, downstream, acc);

    let mut land_river = vec![false; n];
    let mut spacing_grid: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();
    let min_dist_sq = MIN_HEADWATER_SPACING_METERS * MIN_HEADWATER_SPACING_METERS;

    for (start_u, _) in candidates {
        let start_idx = start_u as usize;
        if land_river[start_idx] {
            continue;
        }
        let sx = origin + ((start_idx % dim) as f32 + 0.5) * step;
        let sz = origin + ((start_idx / dim) as f32 + 0.5) * step;
        let gx = ((sx - origin) / MIN_HEADWATER_SPACING_METERS).floor() as i32;
        let gz = ((sz - origin) / MIN_HEADWATER_SPACING_METERS).floor() as i32;

        let mut too_close = false;
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(pts) = spacing_grid.get(&(gx + dx, gz + dz)) {
                    for &(px, pz) in pts {
                        let ddx = sx - px;
                        let ddz = sz - pz;
                        if ddx * ddx + ddz * ddz < min_dist_sq {
                            too_close = true;
                            break;
                        }
                    }
                }
                if too_close {
                    break;
                }
            }
            if too_close {
                break;
            }
        }
        if too_close {
            continue;
        }

        let mut cur = start_u;
        let mut len_before_merge = 0.0_f32;
        let mut merges_too_soon = false;
        let mut steps_guard = 0usize;
        while cur != NONE && steps_guard < n {
            steps_guard += 1;
            let c_idx = cur as usize;
            if (flags[c_idx] & (FLAG_OCEAN | FLAG_LAKE)) != 0 {
                break;
            }
            if land_river[c_idx] {
                if len_before_merge < MIN_RIVER_LENGTH_METERS {
                    merges_too_soon = true;
                }
                break;
            }
            let ds = downstream[c_idx];
            if ds == NONE {
                break;
            }
            let ds_idx = ds as usize;
            let dx = ((ds_idx % dim) as isize - (c_idx % dim) as isize) as f32 * step;
            let dz = ((ds_idx / dim) as isize - (c_idx / dim) as isize) as f32 * step;
            len_before_merge += dx.hypot(dz);
            if len_before_merge >= MIN_RIVER_LENGTH_METERS {
                break;
            }
            cur = ds;
        }
        if merges_too_soon {
            continue;
        }

        spacing_grid.entry((gx, gz)).or_default().push((sx, sz));
        let mut trace = start_u;
        let mut trace_guard = 0usize;
        while trace != NONE && trace_guard < n {
            trace_guard += 1;
            let t_idx = trace as usize;
            if (flags[t_idx] & (FLAG_OCEAN | FLAG_LAKE)) != 0 || land_river[t_idx] {
                break;
            }
            land_river[t_idx] = true;
            trace = downstream[t_idx];
        }
    }

    rescue_orphaned_heavy_feeders(orig_dm, flags, downstream, acc, &mut land_river);

    land_river
}

fn rescue_orphaned_heavy_feeders(
    orig_dm: &[i16],
    flags: &[u8],
    downstream: &[u32],
    acc: &[f32],
    land_river: &mut [bool],
) {
    let n = land_river.len();
    let mut best_feeder = vec![NONE; n];
    for p in 0..n {
        if (flags[p] & (FLAG_OCEAN | FLAG_LAKE)) != 0 {
            continue;
        }
        let ds = downstream[p];
        if ds == NONE {
            continue;
        }
        let ds_idx = ds as usize;
        if best_feeder[ds_idx] == NONE || acc[p] > acc[best_feeder[ds_idx] as usize] {
            best_feeder[ds_idx] = p as u32;
        }
    }

    for _ in 0..4 {
        let mut activated_any = false;
        for u in 0..n {
            if land_river[u] || (flags[u] & (FLAG_OCEAN | FLAG_LAKE)) != 0 {
                continue;
            }
            let ds = downstream[u];
            if ds == NONE {
                continue;
            }
            let v = ds as usize;
            if !land_river[v] {
                continue;
            }
            if acc[u] < 18.0 || (acc[u] < 0.30 * acc[v] && acc[u] < 40.0) {
                continue;
            }
            let mut cur = u as u32;
            let mut guard = 0usize;
            while cur != NONE && guard < n {
                guard += 1;
                let c_idx = cur as usize;
                if (flags[c_idx] & (FLAG_OCEAN | FLAG_LAKE)) != 0 || land_river[c_idx] {
                    break;
                }
                land_river[c_idx] = true;
                activated_any = true;
                let below_req = spring_required_runoff(orig_dm[c_idx])
                    .map_or(acc[c_idx] < HIGHLAND_SPRING_RUNOFF, |req| acc[c_idx] < req);
                if below_req {
                    break;
                }
                cur = best_feeder[c_idx];
            }
        }
        if !activated_any {
            break;
        }
    }
}

fn activate_lake_outlets(
    orig_dm: &[i16],
    flags: &[u8],
    lake_id: &[u32],
    downstream: &[u32],
    acc: &[f32],
    land_river: &mut [bool],
) {
    let n = land_river.len();
    for _ in 0..8 {
        let mut fed_lakes: HashMap<u32, bool> = HashMap::new();
        for (u, &active) in land_river.iter().enumerate() {
            if !active {
                continue;
            }
            let ds = downstream[u];
            if ds != NONE && lake_id[ds as usize] != NONE {
                fed_lakes.insert(lake_id[ds as usize], true);
            }
        }

        let mut activated_any = false;
        for u in 0..n {
            if (flags[u] & FLAG_LAKE) == 0 || acc[u] <= 0.0 {
                continue;
            }
            let ds = downstream[u];
            if ds == NONE {
                continue;
            }
            let ds_idx = ds as usize;
            if (flags[ds_idx] & (FLAG_OCEAN | FLAG_LAKE)) != 0 || land_river[ds_idx] {
                continue;
            }
            let lid = lake_id[u];
            let has_feeder = fed_lakes.contains_key(&lid);
            let enough_runoff = acc[u] >= LOWLAND_SPRING_RUNOFF
                || spring_required_runoff(orig_dm[ds_idx]).is_some_and(|req| acc[u] >= req);
            if !has_feeder && !enough_runoff {
                continue;
            }

            let mut trace = ds;
            let mut guard = 0usize;
            while trace != NONE && guard < n {
                guard += 1;
                let t_idx = trace as usize;
                if (flags[t_idx] & (FLAG_OCEAN | FLAG_LAKE)) != 0 || land_river[t_idx] {
                    break;
                }
                land_river[t_idx] = true;
                activated_any = true;
                trace = downstream[t_idx];
            }
        }
        if !activated_any {
            break;
        }
    }
}

fn build_river_nodes(
    dim: usize,
    world_size_meters: f32,
    orig_dm: &[i16],
    flags: &[u8],
    lake_id: &[u32],
    downstream: &[u32],
    acc: &[f32],
) -> Vec<RiverNode> {
    let n = dim * dim;
    let mut land_river = trace_land_rivers(dim, world_size_meters, orig_dm, flags, downstream, acc);
    activate_lake_outlets(orig_dm, flags, lake_id, downstream, acc, &mut land_river);

    let mut best_outlet: HashMap<u32, (usize, f32, f32)> = HashMap::new();
    for u in 0..n {
        let lid = lake_id[u];
        if lid == NONE {
            continue;
        }
        let ds = downstream[u];
        if ds != NONE && land_river[ds as usize] {
            let ds_acc = acc[ds as usize];
            let u_acc = acc[u];
            let replace = match best_outlet.get(&lid) {
                None => true,
                Some(&(_, best_ds_acc, best_u_acc)) => {
                    ds_acc > best_ds_acc
                        || ((ds_acc - best_ds_acc).abs() < 1e-5 && u_acc > best_u_acc)
                }
            };
            if replace {
                best_outlet.insert(lid, (u, ds_acc, u_acc));
            }
        }
    }

    let mut is_active = land_river;
    let mut outlet_acc: HashMap<usize, f32> = HashMap::with_capacity(best_outlet.len());
    for &(u, ds_acc, _) in best_outlet.values() {
        is_active[u] = true;
        outlet_acc.insert(u, ds_acc);
    }

    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let mut cell_to_node = HashMap::new();
    let mut nodes = Vec::new();

    for (u, &active) in is_active.iter().enumerate() {
        if !active {
            continue;
        }
        let u_acc = outlet_acc.get(&u).copied().unwrap_or(acc[u]);
        let u_node = get_or_insert_node(
            u as u32,
            false,
            dim,
            origin,
            step,
            flags,
            u_acc,
            &mut cell_to_node,
            &mut nodes,
        );
        let ds = downstream[u];
        if ds == NONE {
            nodes[u_node].is_terminal = true;
        } else {
            let ds_idx = ds as usize;
            let land_to_lake = (flags[u] & FLAG_LAKE) == 0 && (flags[ds_idx] & FLAG_LAKE) != 0;
            let ds_node = if land_to_lake && is_active[ds_idx] {
                push_terminal_node(ds, dim, origin, step, flags, acc[ds_idx], &mut nodes)
            } else {
                let ds_terminal = !is_active[ds_idx] || land_to_lake;
                let ds_acc = outlet_acc.get(&ds_idx).copied().unwrap_or(acc[ds_idx]);
                get_or_insert_node(
                    ds,
                    ds_terminal,
                    dim,
                    origin,
                    step,
                    flags,
                    ds_acc,
                    &mut cell_to_node,
                    &mut nodes,
                )
            };
            nodes[u_node].next = Some(ds_node);
            nodes[ds_node].in_count += 1;
        }
    }

    for i in 0..nodes.len() {
        if let Some(next) = nodes[i].next
            && nodes[next].in_count == 1
            && !nodes[next].is_terminal
        {
            nodes[next].prev = Some(i);
        }
    }

    nodes
}

#[allow(clippy::too_many_arguments)]
fn get_or_insert_node(
    cell: u32,
    is_terminal: bool,
    dim: usize,
    origin: f32,
    step: f32,
    flags: &[u8],
    node_acc: f32,
    cell_to_node: &mut HashMap<u32, usize>,
    nodes: &mut Vec<RiverNode>,
) -> usize {
    if let Some(&idx) = cell_to_node.get(&cell) {
        if is_terminal {
            nodes[idx].is_terminal = true;
        }
        return idx;
    }

    let idx = push_terminal_node(cell, dim, origin, step, flags, node_acc, nodes);
    nodes[idx].is_terminal = is_terminal;
    cell_to_node.insert(cell, idx);
    idx
}

fn push_terminal_node(
    cell: u32,
    dim: usize,
    origin: f32,
    step: f32,
    flags: &[u8],
    node_acc: f32,
    nodes: &mut Vec<RiverNode>,
) -> usize {
    let c = cell as usize;
    let cx = c % dim;
    let cz = c / dim;
    let x = origin + (cx as f32 + 0.5) * step;
    let z = origin + (cz as f32 + 0.5) * step;
    let idx = nodes.len();
    nodes.push(RiverNode {
        cell,
        x,
        z,
        orig_x: x,
        orig_z: z,
        next: None,
        prev: None,
        in_count: 0,
        is_terminal: true,
        is_ocean: (flags[c] & FLAG_OCEAN) != 0,
        is_lake: (flags[c] & FLAG_LAKE) != 0,
        acc: node_acc,
        surf_y: 0.0,
        water_y: 0.0,
        bed_y: 0.0,
        channel_half_width: 0.0,
        wall_slope: DEFAULT_VALLEY_WALL_SLOPE,
    });
    idx
}

fn is_lake_point(x: f32, z: f32, origin: f32, step: f32, dim: usize, lake_id: &[u32]) -> bool {
    let cx = ((x - origin) / step).floor() as isize;
    let cz = ((z - origin) / step).floor() as isize;
    if cx < 0 || cz < 0 || cx >= dim as isize || cz >= dim as isize {
        return false;
    }
    lake_id[cz as usize * dim + cx as usize] != NONE
}

fn is_hard_pinned(node: &RiverNode) -> bool {
    node.is_terminal || node.is_lake || node.is_ocean || node.next.is_none() || node.in_count == 0
}

fn nudge_springs_into_creases(
    nodes: &mut [RiverNode],
    world_size_meters: f32,
    lake_id: &[u32],
    dim: usize,
    push_array: &PushArray,
) {
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let half = world_size_meters * 0.5 - 2.0;

    let nudges: Vec<(usize, f32, f32)> = nodes
        .iter()
        .enumerate()
        .filter_map(|(i, node)| {
            if node.in_count != 0 || node.is_lake || node.is_ocean {
                return None;
            }
            let n_idx = node.next?;
            let dx = nodes[n_idx].x - node.x;
            let dz = nodes[n_idx].z - node.z;
            let len = dx.hypot(dz);
            if len < 1e-4 {
                return None;
            }
            let px = -dz / len;
            let pz = dx / len;
            let mut best_x = node.x;
            let mut best_z = node.z;
            let mut best_y = push_array
                .sample(f64::from(node.x), f64::from(node.z))
                .surface_y;

            for step_i in -7..=7 {
                if step_i == 0 {
                    continue;
                }
                let off = (step_i as f32 / 7.0) * SPRING_CREASE_NUDGE_METERS;
                let cx = (node.x + px * off).clamp(-half, half);
                let cz = (node.z + pz * off).clamp(-half, half);
                if is_lake_point(cx, cz, origin, step, dim, lake_id) {
                    continue;
                }
                let sy = push_array.sample(f64::from(cx), f64::from(cz)).surface_y;
                if sy < best_y - 0.05 {
                    best_y = sy;
                    best_x = cx;
                    best_z = cz;
                }
            }
            Some((i, best_x, best_z))
        })
        .collect();

    for (i, bx, bz) in nudges {
        nodes[i].x = bx;
        nodes[i].z = bz;
        nodes[i].orig_x = bx;
        nodes[i].orig_z = bz;
    }
}

fn compute_main_prev(nodes: &[RiverNode]) -> Vec<Option<usize>> {
    let mut main_prev: Vec<Option<usize>> = vec![None; nodes.len()];
    for (u, node) in nodes.iter().enumerate() {
        let Some(v) = node.next else {
            continue;
        };
        let replace = match main_prev[v] {
            None => true,
            Some(best) => nodes[u].acc > nodes[best].acc,
        };
        if replace {
            main_prev[v] = Some(u);
        }
    }
    main_prev
}

#[allow(clippy::too_many_arguments)]
fn laplacian_smooth_pass(
    nodes: &mut [RiverNode],
    main_prev: &[Option<usize>],
    drift_base: f32,
    drift_scale: f32,
    origin: f32,
    step: f32,
    dim: usize,
    lake_id: &[u32],
    avoid_lakes: bool,
) {
    let mut next_xz = vec![(0.0_f32, 0.0_f32); nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        if is_hard_pinned(node) {
            next_xz[i] = (node.x, node.z);
            continue;
        }
        if let (Some(p), Some(n)) = (main_prev[i], node.next) {
            let sx = 0.25 * nodes[p].x + 0.5 * node.x + 0.25 * nodes[n].x;
            let sz = 0.25 * nodes[p].z + 0.5 * node.z + 0.25 * nodes[n].z;
            let max_drift = drift_base + drift_scale * node.channel_half_width;
            let dx = sx - node.orig_x;
            let dz = sz - node.orig_z;
            let dist = (dx * dx + dz * dz).sqrt();
            let (cand_x, cand_z) = if dist > max_drift {
                let scale = max_drift / dist;
                (node.orig_x + dx * scale, node.orig_z + dz * scale)
            } else {
                (sx, sz)
            };
            if avoid_lakes && is_lake_point(cand_x, cand_z, origin, step, dim, lake_id) {
                next_xz[i] = (node.x, node.z);
            } else {
                next_xz[i] = (cand_x, cand_z);
            }
        } else {
            next_xz[i] = (node.x, node.z);
        }
    }
    for (node, &(sx, sz)) in nodes.iter_mut().zip(&next_xz) {
        node.x = sx;
        node.z = sz;
    }
}

fn compute_longitudinal_phases(
    nodes: &[RiverNode],
    main_prev: &[Option<usize>],
    dim: usize,
    seed: u64,
) -> Vec<f32> {
    let n = nodes.len();
    let mut in_deg = vec![0usize; n];
    for node in nodes {
        if let Some(next) = node.next {
            in_deg[next] += 1;
        }
    }
    let mut queue = VecDeque::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }
    let mut phase = vec![0.0_f32; n];
    for (i, node) in nodes.iter().enumerate() {
        if main_prev[i].is_none() {
            let cx = (node.cell as usize % dim) as i32;
            let cz = (node.cell as usize / dim) as i32;
            phase[i] = cell_neighbor_hash(cx, cz, seed as usize) * std::f32::consts::TAU;
        }
    }
    while let Some(u) = queue.pop_front() {
        if let Some(v) = nodes[u].next {
            if main_prev[v] == Some(u) {
                let edge_len = (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
                let w_mid = (nodes[u].channel_half_width + nodes[v].channel_half_width).max(12.0);
                let wavelength = 11.0 * w_mid;
                phase[v] = phase[u] + edge_len / wavelength;
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    phase
}

#[allow(clippy::too_many_arguments)]
fn relax_max_curvature_pass(
    nodes: &mut [RiverNode],
    main_prev: &[Option<usize>],
    orig_samples: &[(f32, f32)],
    origin: f32,
    step: f32,
    dim: usize,
    lake_id: &[u32],
) {
    let mut next_xz = vec![(0.0_f32, 0.0_f32); nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        if is_hard_pinned(node) {
            next_xz[i] = (node.x, node.z);
            continue;
        }
        let (Some(p), Some(n)) = (main_prev[i], node.next) else {
            next_xz[i] = (node.x, node.z);
            continue;
        };
        let ux = node.x - nodes[p].x;
        let uz = node.z - nodes[p].z;
        let vx = nodes[n].x - node.x;
        let vz = nodes[n].z - node.z;
        let l1 = ux.hypot(uz);
        let l2 = vx.hypot(vz);
        if l1 < 1e-3 || l2 < 1e-3 {
            next_xz[i] = (node.x, node.z);
            continue;
        }
        let cos_t = ((ux * vx + uz * vz) / (l1 * l2)).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        if theta < 0.05 {
            next_xz[i] = (node.x, node.z);
            continue;
        }
        let sin_half = (0.5 * theta).sin().max(1e-4);
        let radius = (0.25 * (l1 + l2)) / sin_half;
        let slope = orig_samples[i].1;
        let steep_relax = 1.0 / (1.0 + (slope / 0.06).powi(2));
        let r_min = (2.0 + 2.4 * steep_relax) * (2.0 * node.channel_half_width).max(10.0);
        if radius >= r_min {
            next_xz[i] = (node.x, node.z);
            continue;
        }
        let alpha = ((r_min - radius) / r_min).clamp(0.0, 1.0) * 0.45;
        let mid_x = f32::midpoint(nodes[p].x, nodes[n].x);
        let mid_z = f32::midpoint(nodes[p].z, nodes[n].z);
        let sx = node.x + (mid_x - node.x) * alpha;
        let sz = node.z + (mid_z - node.z) * alpha;
        let max_drift = 24.0 + 2.2 * node.channel_half_width;
        let dx = sx - node.orig_x;
        let dz = sz - node.orig_z;
        let dist = dx.hypot(dz);
        let (cand_x, cand_z) = if dist > max_drift {
            let s = max_drift / dist;
            (node.orig_x + dx * s, node.orig_z + dz * s)
        } else {
            (sx, sz)
        };
        if is_lake_point(cand_x, cand_z, origin, step, dim, lake_id) {
            next_xz[i] = (node.x, node.z);
        } else {
            next_xz[i] = (cand_x, cand_z);
        }
    }
    for (node, &(sx, sz)) in nodes.iter_mut().zip(&next_xz) {
        node.x = sx;
        node.z = sz;
    }
}

fn align_tributary_approaches(
    nodes: &mut [RiverNode],
    main_prev: &[Option<usize>],
    origin: f32,
    step: f32,
    dim: usize,
    lake_id: &[u32],
) {
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (u, node) in nodes.iter().enumerate() {
        if let Some(v) = node.next {
            incoming[v].push(u);
        }
    }

    let mut updates: Vec<(usize, f32, f32)> = Vec::new();
    for (c, inc) in incoming.iter().enumerate() {
        if inc.len() <= 1 {
            continue;
        }
        let Some(d) = nodes[c].next else {
            continue;
        };
        let ddx = nodes[d].x - nodes[c].x;
        let ddz = nodes[d].z - nodes[c].z;
        let dlen = ddx.hypot(ddz);
        if dlen < 1e-4 {
            continue;
        }
        let tx = ddx / dlen;
        let tz = ddz / dlen;

        for &t0 in inc {
            if main_prev[c] == Some(t0) || is_hard_pinned(&nodes[t0]) || nodes[t0].in_count > 1 {
                continue;
            }
            let rdx = nodes[t0].x - nodes[c].x;
            let rdz = nodes[t0].z - nodes[c].z;
            let dist = rdx.hypot(rdz);
            if dist < 1e-3 {
                continue;
            }
            let cross = tx * rdz - tz * rdx;
            let side = if cross >= 0.0 { 1.0 } else { -1.0 };
            let nx = -tz * side;
            let nz = tx * side;
            let targ_x = nodes[c].x - tx * (dist * 0.94) + nx * (dist * 0.34);
            let targ_z = nodes[c].z - tz * (dist * 0.94) + nz * (dist * 0.34);
            let cx = nodes[t0].x + (targ_x - nodes[t0].x) * 0.45;
            let cz = nodes[t0].z + (targ_z - nodes[t0].z) * 0.45;
            let (fx, fz) = clamp_drift_lake(
                &nodes[t0],
                cx,
                cz,
                28.0 + 1.5 * nodes[t0].channel_half_width,
                origin,
                step,
                dim,
                lake_id,
            );
            updates.push((t0, fx, fz));

            if let Some(t1) = main_prev[t0]
                && !is_hard_pinned(&nodes[t1])
                && nodes[t1].in_count <= 1
            {
                let d1 = (nodes[t1].x - nodes[t0].x).hypot(nodes[t1].z - nodes[t0].z);
                let t1_x = fx - tx * (d1 * 0.85) + nx * (d1 * 0.50);
                let t1_z = fz - tz * (d1 * 0.85) + nz * (d1 * 0.50);
                let cx1 = nodes[t1].x + (t1_x - nodes[t1].x) * 0.20;
                let cz1 = nodes[t1].z + (t1_z - nodes[t1].z) * 0.20;
                let (fx1, fz1) = clamp_drift_lake(
                    &nodes[t1],
                    cx1,
                    cz1,
                    28.0 + 1.5 * nodes[t1].channel_half_width,
                    origin,
                    step,
                    dim,
                    lake_id,
                );
                updates.push((t1, fx1, fz1));
            }
        }
    }

    for (idx, x, z) in updates {
        nodes[idx].x = x;
        nodes[idx].z = z;
    }
}

#[allow(clippy::too_many_arguments)]
fn clamp_drift_lake(
    node: &RiverNode,
    sx: f32,
    sz: f32,
    max_drift: f32,
    origin: f32,
    step: f32,
    dim: usize,
    lake_id: &[u32],
) -> (f32, f32) {
    let dx = sx - node.orig_x;
    let dz = sz - node.orig_z;
    let dist = dx.hypot(dz);
    let (cx, cz) = if dist > max_drift {
        let s = max_drift / dist;
        (node.orig_x + dx * s, node.orig_z + dz * s)
    } else {
        (sx, sz)
    };
    if is_lake_point(cx, cz, origin, step, dim, lake_id) {
        (node.x, node.z)
    } else {
        (cx, cz)
    }
}

fn compute_taper_hops(nodes: &[RiverNode], main_prev: &[Option<usize>]) -> Vec<u8> {
    let mut hops = vec![0u8; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        if !is_hard_pinned(node) {
            hops[i] = 8;
        }
    }
    for _ in 0..4 {
        let prev_hops = hops.clone();
        for (i, node) in nodes.iter().enumerate() {
            if is_hard_pinned(node) {
                continue;
            }
            let p_hop = main_prev[i].map_or(0, |p| prev_hops[p]);
            let n_hop = node.next.map_or(0, |n| prev_hops[n]);
            let min_h = p_hop.min(n_hop).saturating_add(1).min(8);
            hops[i] = if node.in_count > 1 {
                min_h.max(2)
            } else {
                min_h
            };
        }
    }
    hops
}

fn smooth_river_nodes(
    nodes: &mut [RiverNode],
    seed: u64,
    world_size_meters: f32,
    lake_id: &[u32],
    dim: usize,
    push_array: &PushArray,
) {
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let main_prev = compute_main_prev(nodes);
    let orig_samples: Vec<(f32, f32)> = nodes
        .par_iter()
        .map(|node| {
            let s = push_array.sample(f64::from(node.orig_x), f64::from(node.orig_z));
            (s.surface_y, s.slope())
        })
        .collect();

    for _ in 0..2 {
        laplacian_smooth_pass(
            nodes, &main_prev, 14.0, 0.8, origin, step, dim, lake_id, false,
        );
    }

    let hops = compute_taper_hops(nodes, &main_prev);

    let phases = compute_longitudinal_phases(nodes, &main_prev, dim, seed);
    let mut meander_noise = FastNoiseLite::with_seed((seed ^ 0x4D45_414E) as i32);
    meander_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    meander_noise.set_fractal_type(Some(FractalType::FBm));
    meander_noise.set_fractal_octaves(Some(2));
    meander_noise.set_frequency(Some(0.0022));

    let meandered: Vec<(f32, f32)> = nodes
        .par_iter()
        .enumerate()
        .map(|(i, node)| {
            let taper = (f32::from(hops[i]) / 4.0).clamp(0.0, 1.0);
            if is_hard_pinned(node) || taper <= 0.0 {
                return (node.x, node.z);
            }
            let (Some(p), Some(n)) = (main_prev[i], node.next) else {
                return (node.x, node.z);
            };
            let tx = nodes[n].x - nodes[p].x;
            let tz = nodes[n].z - nodes[p].z;
            let t_len = tx.hypot(tz);
            if t_len < 1e-4 {
                return (node.x, node.z);
            }
            let nx = -tz / t_len;
            let nz = tx / t_len;

            let (orig_surf, slope) = orig_samples[i];
            let ph = phases[i] * std::f32::consts::TAU;
            let wave = ph.sin() * 0.65 + (ph * 0.47 + 1.3).sin() * 0.35;
            let noise_mod = 0.65 + 0.55 * meander_noise.get_noise_2d(node.orig_x, node.orig_z);
            let base_amp = ((2.5 + 1.6 * node.channel_half_width)
                / (1.0 + (slope / 0.035).powi(2)))
            .min(160.0);
            let raw_off = wave * noise_mod * base_amp * taper;

            let cand_x = node.x + nx * raw_off;
            let cand_z = node.z + nz * raw_off;
            if is_lake_point(cand_x, cand_z, origin, step, dim, lake_id) {
                return (node.x, node.z);
            }
            let max_climb = 1.5 + 0.25 * node.channel_half_width;
            let cand_surf = push_array
                .sample(f64::from(cand_x), f64::from(cand_z))
                .surface_y;
            if cand_surf > orig_surf + max_climb {
                let atten = (max_climb / (cand_surf - orig_surf)).clamp(0.15, 1.0);
                let ax = node.x + nx * (raw_off * atten);
                let az = node.z + nz * (raw_off * atten);
                if is_lake_point(ax, az, origin, step, dim, lake_id) {
                    (node.x, node.z)
                } else {
                    (ax, az)
                }
            } else {
                (cand_x, cand_z)
            }
        })
        .collect();

    for (node, &(mx, mz)) in nodes.iter_mut().zip(&meandered) {
        node.x = mx;
        node.z = mz;
    }

    for _ in 0..8 {
        relax_max_curvature_pass(nodes, &main_prev, &orig_samples, origin, step, dim, lake_id);
    }

    for _ in 0..3 {
        align_tributary_approaches(nodes, &main_prev, origin, step, dim, lake_id);
    }

    for _ in 0..2 {
        laplacian_smooth_pass(
            nodes, &main_prev, 24.0, 2.2, origin, step, dim, lake_id, true,
        );
    }
}

fn channel_depth_for_acc(acc: f32) -> f32 {
    let q_norm = (acc / BROOK_INIT_RUNOFF).max(1.0);
    0.95 * q_norm.powf(0.28)
}

#[allow(clippy::too_many_arguments)]
fn drain_lakes_to_carved_outlets(
    dim: usize,
    world_size_meters: f32,
    orig_dm: &[i16],
    lake_water_y: &mut [i16],
    flags: &mut [u8],
    lake_id: &mut [u32],
    nodes: &mut Vec<RiverNode>,
    push_array: &PushArray,
    geology: &Geology,
) {
    let mut drain_targets: HashMap<u32, f32> = HashMap::new();
    for u in 0..nodes.len() {
        if !nodes[u].is_lake {
            continue;
        }
        let lid = lake_id[nodes[u].cell as usize];
        if lid == NONE {
            continue;
        }
        let Some(mut v) = nodes[u].next else {
            continue;
        };
        if nodes[v].is_lake {
            continue;
        }
        let old_dm = lake_water_y[nodes[u].cell as usize];
        if old_dm == NO_LAKE {
            continue;
        }
        let old_y = f32::from(old_dm) * LAKE_UNIT_METERS;
        for _ in 0..2 {
            if nodes[v].surf_y >= nodes[v].water_y {
                break;
            }
            let Some(n) = nodes[v].next else {
                break;
            };
            if nodes[n].is_lake || nodes[n].is_ocean || nodes[n].in_count > 1 {
                break;
            }
            v = n;
        }
        let target_y = nodes[v].water_y;
        if target_y < old_y - 0.05 {
            drain_targets
                .entry(lid)
                .and_modify(|prev| *prev = prev.min(target_y))
                .or_insert(target_y);
        }
    }

    if drain_targets.is_empty() {
        return;
    }

    let mut max_lid = 0u32;
    let mut lake_cells: HashMap<u32, Vec<u32>> = HashMap::with_capacity(drain_targets.len());
    for (idx, &lid) in lake_id.iter().enumerate() {
        if lid != NONE {
            max_lid = max_lid.max(lid);
            if drain_targets.contains_key(&lid) {
                lake_cells.entry(lid).or_default().push(idx as u32);
            }
        }
    }

    let mut lake_nodes: HashMap<u32, Vec<usize>> = HashMap::with_capacity(drain_targets.len());
    for (i, node) in nodes.iter().enumerate() {
        if node.is_lake {
            let lid = lake_id[node.cell as usize];
            if drain_targets.contains_key(&lid) {
                lake_nodes.entry(lid).or_default().push(i);
            }
        }
    }

    let mut ordered: Vec<(u32, f32)> = drain_targets.into_iter().collect();
    ordered.sort_unstable_by_key(|&(lid, _)| lid);
    let mut next_lid = max_lid + 1;

    for (lid, y_target) in ordered {
        let Some(old_cells) = lake_cells.remove(&lid) else {
            continue;
        };
        let attached_nodes = lake_nodes.remove(&lid).unwrap_or_default();
        drain_single_lake(
            dim,
            world_size_meters,
            orig_dm,
            lake_water_y,
            flags,
            lake_id,
            nodes,
            push_array,
            geology,
            lid,
            y_target,
            &old_cells,
            &attached_nodes,
            &mut next_lid,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_single_lake(
    dim: usize,
    world_size_meters: f32,
    orig_dm: &[i16],
    lake_water_y: &mut [i16],
    flags: &mut [u8],
    lake_id: &mut [u32],
    nodes: &mut Vec<RiverNode>,
    push_array: &PushArray,
    geology: &Geology,
    lid: u32,
    y_target: f32,
    old_cells: &[u32],
    attached_nodes: &[usize],
    next_lid: &mut u32,
) {
    let y_new_dm = (y_target / LAKE_UNIT_METERS).floor() as i16;
    let y_new = f32::from(y_new_dm) * LAKE_UNIT_METERS;

    let mut old_set = HashSet::with_capacity(old_cells.len());
    let mut submerged = HashSet::new();
    for &c in old_cells {
        let c_idx = c as usize;
        flags[c_idx] &= !FLAG_LAKE;
        lake_water_y[c_idx] = NO_LAKE;
        lake_id[c_idx] = NONE;
        old_set.insert(c);
        if orig_dm[c_idx] < y_new_dm {
            submerged.insert(c);
        }
    }

    let dim_i = dim as i32;
    let mut visited = HashSet::with_capacity(submerged.len());
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut surviving = HashSet::new();
    let mut used_orig_lid = false;

    for &start in &submerged {
        if !visited.insert(start) {
            continue;
        }
        comp.clear();
        queue.clear();
        queue.push_back(start);
        let mut min_h = orig_dm[start as usize];
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let u_idx = u as usize;
            min_h = min_h.min(orig_dm[u_idx]);
            let ux = (u_idx % dim) as i32;
            let uz = (u_idx / dim) as i32;
            for (dx, dz, _) in NEIGHBORS_8 {
                let nx = ux + dx;
                let nz = uz + dz;
                if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                    continue;
                }
                let nb = (nz as usize * dim + nx as usize) as u32;
                if submerged.contains(&nb) && visited.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }
        if (comp.len() as u32) >= MIN_LAKE_CELLS && (y_new_dm - min_h) >= MIN_LAKE_DEPTH_DM {
            let assigned_lid = if used_orig_lid {
                let id = *next_lid;
                *next_lid += 1;
                id
            } else {
                used_orig_lid = true;
                lid
            };
            for &c in &comp {
                let c_idx = c as usize;
                flags[c_idx] |= FLAG_LAKE;
                lake_water_y[c_idx] = y_new_dm;
                lake_id[c_idx] = assigned_lid;
                surviving.insert(c);
            }
        }
    }

    reconcile_drained_lake_nodes(
        dim,
        world_size_meters,
        y_new,
        &old_set,
        &surviving,
        attached_nodes,
        nodes,
        push_array,
        geology,
    );
}

fn clamp_downstream_water_to_lake(nodes: &mut [RiverNode], start: Option<usize>, y_new: f32) {
    let mut cur_opt = start;
    while let Some(cur) = cur_opt {
        if nodes[cur].is_lake || nodes[cur].is_ocean || nodes[cur].water_y <= y_new {
            break;
        }
        nodes[cur].water_y = y_new;
        nodes[cur].bed_y = y_new - channel_depth_for_acc(nodes[cur].acc);
        cur_opt = nodes[cur].next;
    }
}

#[allow(clippy::too_many_arguments)]
fn reconcile_drained_lake_nodes(
    dim: usize,
    world_size_meters: f32,
    y_new: f32,
    old_set: &HashSet<u32>,
    surviving: &HashSet<u32>,
    attached_nodes: &[usize],
    nodes: &mut Vec<RiverNode>,
    push_array: &PushArray,
    geology: &Geology,
) {
    let mut outlet_nodes = Vec::new();
    let mut inflow_nodes = Vec::new();
    for &idx in attached_nodes {
        if nodes[idx].next.is_some() {
            outlet_nodes.push(idx);
        } else {
            inflow_nodes.push(idx);
        }
    }

    for &u in &outlet_nodes {
        nodes[u].water_y = y_new;
        nodes[u].bed_y = y_new - channel_depth_for_acc(nodes[u].acc);
        let start = nodes[u].next;
        clamp_downstream_water_to_lake(nodes, start, y_new);
        if surviving.is_empty() {
            nodes[u].is_lake = false;
            nodes[u].is_terminal = false;
        } else if !surviving.contains(&nodes[u].cell)
            && let Some(path) =
                bfs_lake_basin_path(dim, nodes[u].cell, old_set, |c| surviving.contains(&c))
            && path.len() >= 2
        {
            nodes[u].is_lake = false;
            nodes[u].is_terminal = false;
            let acc = nodes[u].acc;
            let chw = nodes[u].channel_half_width;
            let rev: Vec<u32> = path.into_iter().rev().collect();
            extend_channel_across_lakebed(
                dim,
                world_size_meters,
                &rev,
                None,
                Some(u),
                true,
                false,
                y_new,
                acc,
                chw,
                nodes,
                push_array,
                geology,
            );
        }
    }

    for &m in &inflow_nodes {
        nodes[m].water_y = y_new;
        nodes[m].bed_y = y_new - channel_depth_for_acc(nodes[m].acc);
        if surviving.is_empty() {
            nodes[m].is_lake = false;
            nodes[m].is_terminal = false;
            if let Some(&u_out) = outlet_nodes.first()
                && let Some(path) =
                    bfs_lake_basin_path(dim, nodes[m].cell, old_set, |c| c == nodes[u_out].cell)
                && path.len() >= 2
            {
                let acc = nodes[m].acc;
                let chw = nodes[m].channel_half_width;
                extend_channel_across_lakebed(
                    dim,
                    world_size_meters,
                    &path,
                    Some(m),
                    Some(u_out),
                    false,
                    false,
                    y_new,
                    acc,
                    chw,
                    nodes,
                    push_array,
                    geology,
                );
            }
        } else if !surviving.contains(&nodes[m].cell)
            && let Some(path) =
                bfs_lake_basin_path(dim, nodes[m].cell, old_set, |c| surviving.contains(&c))
            && path.len() >= 2
        {
            nodes[m].is_lake = false;
            nodes[m].is_terminal = false;
            let acc = nodes[m].acc;
            let chw = nodes[m].channel_half_width;
            extend_channel_across_lakebed(
                dim,
                world_size_meters,
                &path,
                Some(m),
                None,
                false,
                true,
                y_new,
                acc,
                chw,
                nodes,
                push_array,
                geology,
            );
        }
    }
}

fn bfs_lake_basin_path(
    dim: usize,
    start: u32,
    allowed: &HashSet<u32>,
    is_goal: impl Fn(u32) -> bool,
) -> Option<Vec<u32>> {
    let dim_i = dim as i32;
    let mut parent: HashMap<u32, u32> = HashMap::new();
    let mut queue = VecDeque::new();
    parent.insert(start, NONE);
    queue.push_back(start);

    let mut found = None;
    while let Some(u) = queue.pop_front() {
        if u != start && is_goal(u) {
            found = Some(u);
            break;
        }
        let u_idx = u as usize;
        let ux = (u_idx % dim) as i32;
        let uz = (u_idx / dim) as i32;
        for (dx, dz, _) in NEIGHBORS_8 {
            let nx = ux + dx;
            let nz = uz + dz;
            if nx < 0 || nz < 0 || nx >= dim_i || nz >= dim_i {
                continue;
            }
            let nb = (nz as usize * dim + nx as usize) as u32;
            if allowed.contains(&nb) && !parent.contains_key(&nb) {
                parent.insert(nb, u);
                queue.push_back(nb);
            }
        }
    }

    let mut cur = found?;
    let mut path = Vec::new();
    while cur != NONE {
        path.push(cur);
        cur = parent.get(&cur).copied().unwrap_or(NONE);
    }
    path.reverse();
    Some(path)
}

#[allow(clippy::too_many_arguments)]
fn extend_channel_across_lakebed(
    dim: usize,
    world_size_meters: f32,
    path: &[u32],
    head_idx: Option<usize>,
    tail_idx: Option<usize>,
    first_is_lake: bool,
    last_is_lake: bool,
    water_y: f32,
    acc: f32,
    chw: f32,
    nodes: &mut Vec<RiverNode>,
    push_array: &PushArray,
    geology: &Geology,
) {
    let start_i = usize::from(head_idx.is_some());
    let end_i = path.len() - usize::from(tail_idx.is_some());
    let mut prev_node = head_idx;

    for (pos, &cell) in path.iter().enumerate().take(end_i).skip(start_i) {
        let is_lake = (pos == 0 && first_is_lake) || (pos + 1 == path.len() && last_is_lake);
        let is_terminal = pos + 1 == path.len() && tail_idx.is_none();
        let node = make_basin_river_node(
            dim,
            world_size_meters,
            cell,
            is_lake,
            is_terminal,
            water_y,
            acc,
            chw,
            push_array,
            geology,
        );
        let idx = nodes.len();
        nodes.push(node);
        if let Some(p) = prev_node {
            nodes[p].next = Some(idx);
            nodes[idx].in_count += 1;
            if nodes[idx].in_count == 1 && !nodes[idx].is_terminal {
                nodes[idx].prev = Some(p);
            }
        }
        prev_node = Some(idx);
    }

    if let (Some(p), Some(t)) = (prev_node, tail_idx) {
        nodes[p].next = Some(t);
        nodes[t].in_count += 1;
        if nodes[t].in_count == 1 && !nodes[t].is_terminal {
            nodes[t].prev = Some(p);
        } else {
            nodes[t].prev = None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_basin_river_node(
    dim: usize,
    world_size_meters: f32,
    cell: u32,
    is_lake: bool,
    is_terminal: bool,
    water_y: f32,
    acc: f32,
    chw: f32,
    push_array: &PushArray,
    geology: &Geology,
) -> RiverNode {
    let origin = -world_size_meters * 0.5;
    let step = MACRO_CELL_METERS as f32;
    let c = cell as usize;
    let x = origin + ((c % dim) as f32 + 0.5) * step;
    let z = origin + ((c / dim) as f32 + 0.5) * step;
    let push = push_array.sample(f64::from(x), f64::from(z));
    let prov = geology.province_at(f64::from(x), f64::from(z));
    let rock = geology.sample_bedrock(
        f64::from(x),
        push.bedrock_y,
        f64::from(z),
        push.strata_shift,
        prov,
    );
    RiverNode {
        cell,
        x,
        z,
        orig_x: x,
        orig_z: z,
        next: None,
        prev: None,
        in_count: 0,
        is_terminal,
        is_ocean: false,
        is_lake,
        acc,
        surf_y: push.surface_y,
        water_y,
        bed_y: water_y - channel_depth_for_acc(acc),
        channel_half_width: chw,
        wall_slope: rock.gorge_wall_slope(),
    }
}

fn compute_river_profiles(
    nodes: &mut [RiverNode],
    orig_dm: &[i16],
    eroded_dm: &[i16],
    lake_water_y: &[i16],
    push_array: &PushArray,
    geology: &Geology,
) {
    let samples: Vec<(f32, f32, f32)> = nodes
        .par_iter()
        .map(|node| {
            let x = f64::from(node.x);
            let z = f64::from(node.z);
            let push = push_array.sample(x, z);
            let prov = geology.province_at(x, z);
            let rock = geology.sample_bedrock(x, push.bedrock_y, z, push.strata_shift, prov);
            (push.surface_y, rock.erodibility(), rock.gorge_wall_slope())
        })
        .collect();

    let mut is_lake_outlet_target = vec![false; nodes.len()];
    for node in nodes.iter() {
        if node.is_lake
            && let Some(next) = node.next
        {
            is_lake_outlet_target[next] = true;
        }
    }

    let (spring_taper, start_surf, erodibilities, eff_accs) =
        init_node_headwaters_and_tapers(nodes, &samples, orig_dm, eroded_dm);

    let main_prev = compute_main_prev(nodes);
    let mut gorge_incision = compute_gorge_incisions(
        nodes,
        &main_prev,
        &start_surf,
        &erodibilities,
        &eff_accs,
        &is_lake_outlet_target,
    );
    for (g, &t) in gorge_incision.iter_mut().zip(&spring_taper) {
        *g *= t;
    }

    let mut channel_depths = vec![0.0_f32; nodes.len()];
    for (i, node) in nodes.iter_mut().enumerate() {
        let eff_acc = eff_accs[i];
        let q_norm = (eff_acc / BROOK_INIT_RUNOFF).max(1.0);
        let ln_q = q_norm.ln();
        let full_depth = channel_depth_for_acc(eff_acc);
        let t = spring_taper[i];
        let depth = if t < 1.0 && !node.is_lake && !node.is_ocean {
            (SPRING_MIN_CHANNEL_DEPTH + (full_depth - SPRING_MIN_CHANNEL_DEPTH) * t)
                .max(SPRING_MIN_CHANNEL_DEPTH)
        } else {
            full_depth
        };
        let full_bank = (0.8 + 0.45 * ln_q).max(0.8);
        let bank_incision = if t < 1.0 {
            SPRING_START_BANK_INCISION + (full_bank - SPRING_START_BANK_INCISION) * t
        } else {
            full_bank
        };
        let total_incision = bank_incision + gorge_incision[i];
        channel_depths[i] = depth;

        node.water_y = if node.is_ocean {
            0.0
        } else if node.is_lake {
            let raw = lake_water_y[node.cell as usize];
            if raw == NO_LAKE {
                node.surf_y
            } else {
                f32::from(raw) * LAKE_UNIT_METERS
            }
        } else if is_lake_outlet_target[i] {
            let incision = total_incision.min(0.6);
            start_surf[i] - incision
        } else {
            start_surf[i] - total_incision
        };
    }

    enforce_river_water_profiles(nodes, &start_surf, &spring_taper);

    for (node, &depth) in nodes.iter_mut().zip(&channel_depths) {
        node.bed_y = if node.is_ocean {
            -depth
        } else {
            node.water_y - depth
        };
    }
}

fn compute_gorge_incisions(
    nodes: &[RiverNode],
    main_prev: &[Option<usize>],
    start_surf: &[f32],
    erodibilities: &[f32],
    eff_accs: &[f32],
    is_lake_outlet_target: &[bool],
) -> Vec<f32> {
    let mut local_slope = vec![0.0_f32; nodes.len()];
    for i in 0..nodes.len() {
        if nodes[i].is_ocean || nodes[i].is_lake {
            continue;
        }
        let mut up = i;
        let mut span = 0.0_f32;
        for _ in 0..3 {
            let Some(p) = main_prev[up] else {
                break;
            };
            if nodes[p].is_lake || nodes[p].is_ocean {
                break;
            }
            span += (nodes[up].x - nodes[p].x).hypot(nodes[up].z - nodes[p].z);
            up = p;
        }
        let mut down = i;
        for _ in 0..3 {
            let Some(n) = nodes[down].next else {
                break;
            };
            span += (nodes[n].x - nodes[down].x).hypot(nodes[n].z - nodes[down].z);
            down = n;
            if nodes[n].is_lake || nodes[n].is_ocean {
                break;
            }
        }
        if span > 1.0 {
            local_slope[i] = ((start_surf[up] - start_surf[down]) / span).max(0.0);
        }
    }

    let mut gorge_incision = vec![0.0_f32; nodes.len()];
    for i in 0..nodes.len() {
        if nodes[i].is_ocean || nodes[i].is_lake || is_lake_outlet_target[i] {
            continue;
        }
        let q_norm = (eff_accs[i] / BROOK_INIT_RUNOFF).max(1.0);
        let raw = GORGE_STREAM_POWER_K
            * erodibilities[i]
            * q_norm.powf(GORGE_Q_EXP)
            * local_slope[i].powf(GORGE_SLOPE_EXP);
        gorge_incision[i] =
            MAX_GORGE_INCISION_METERS * (1.0 - (-raw / MAX_GORGE_INCISION_METERS).exp());
    }

    let mut smoothed_gorge = vec![0.0_f32; nodes.len()];
    for _ in 0..GORGE_INCISION_SMOOTH_PASSES {
        for (i, node) in nodes.iter().enumerate() {
            if node.is_ocean || node.is_lake || is_lake_outlet_target[i] {
                smoothed_gorge[i] = 0.0;
                continue;
            }
            match (main_prev[i], node.next) {
                (Some(p), Some(n)) => {
                    smoothed_gorge[i] = 0.25 * gorge_incision[p]
                        + 0.5 * gorge_incision[i]
                        + 0.25 * gorge_incision[n];
                }
                (None, Some(n)) => {
                    smoothed_gorge[i] = 0.75 * gorge_incision[i] + 0.25 * gorge_incision[n];
                }
                (Some(p), None) => {
                    smoothed_gorge[i] = 0.25 * gorge_incision[p] + 0.75 * gorge_incision[i];
                }
                (None, None) => {
                    smoothed_gorge[i] = gorge_incision[i];
                }
            }
        }
        gorge_incision.copy_from_slice(&smoothed_gorge);
    }

    gorge_incision
}

fn init_node_headwaters_and_tapers(
    nodes: &mut [RiverNode],
    samples: &[(f32, f32, f32)],
    orig_dm: &[i16],
    eroded_dm: &[i16],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let spring_dist = compute_spring_distances(nodes);
    let mut spring_taper = vec![1.0_f32; nodes.len()];
    let mut start_surf = vec![0.0_f32; nodes.len()];
    let mut erodibilities = vec![1.0_f32; nodes.len()];
    let mut full_chws = vec![0.0_f32; nodes.len()];

    for (i, (node, &(surf_y, erodibility, wall_slope))) in nodes.iter_mut().zip(samples).enumerate()
    {
        node.surf_y = surf_y;
        node.wall_slope = wall_slope;
        let full_chw = channel_half_width_for_acc(node.acc);
        full_chws[i] = full_chw;
        let t = if spring_dist[i].is_finite() {
            let taper_len = (HEADWATER_TAPER_BASE_METERS
                + (full_chw - 1.5).max(0.0) * HEADWATER_TAPER_PER_CHW_METERS)
                .min(HEADWATER_TAPER_MAX_METERS);
            smoothstep(0.0, taper_len, spring_dist[i])
        } else {
            1.0
        };
        spring_taper[i] = t;
        node.channel_half_width = if t < 1.0 && !node.is_lake && !node.is_ocean {
            SPRING_START_CHW.min(full_chw) + (full_chw - SPRING_START_CHW.min(full_chw)) * t
        } else {
            full_chw
        };
        erodibilities[i] = erodibility;
        let c = node.cell as usize;
        let sill_cut =
            ((f32::from(orig_dm[c]) - f32::from(eroded_dm[c])) * LAKE_UNIT_METERS).max(0.0);
        start_surf[i] = surf_y - sill_cut * t;
    }

    rate_limit_channel_widths(nodes);

    let eff_accs: Vec<f32> = nodes
        .iter()
        .zip(&full_chws)
        .map(|(node, &full_chw)| {
            if !node.is_lake && !node.is_ocean && node.channel_half_width < full_chw {
                node.acc.min(effective_acc_for_chw(node.channel_half_width))
            } else {
                node.acc
            }
        })
        .collect();

    (spring_taper, start_surf, erodibilities, eff_accs)
}

fn effective_acc_for_chw(chw: f32) -> f32 {
    BROOK_INIT_RUNOFF * (chw / 1.5).max(1.0).powf(1.0 / 0.55)
}

fn rate_limit_channel_widths(nodes: &mut [RiverNode]) {
    let n = nodes.len();
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg = vec![0u32; n];
    for (u, node) in nodes.iter().enumerate() {
        if let Some(v) = node.next {
            incoming[v].push(u);
            in_deg[v] += 1;
        }
    }

    let mut queue = VecDeque::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }

    let mut topo = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        if let Some(v) = nodes[u].next {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    for &v in &topo {
        if nodes[v].is_lake || nodes[v].is_ocean || incoming[v].is_empty() {
            continue;
        }
        let mut any_lake_or_ocean = false;
        let mut max_in_chw = 0.0_f32;
        let mut sum_in_chw = 0.0_f32;
        let mut sum_len = 0.0_f32;
        for &u in &incoming[v] {
            if nodes[u].is_lake || nodes[u].is_ocean {
                any_lake_or_ocean = true;
                break;
            }
            let chw = nodes[u].channel_half_width;
            max_in_chw = max_in_chw.max(chw);
            sum_in_chw += chw;
            sum_len += (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
        }
        if any_lake_or_ocean {
            continue;
        }
        let avg_len = sum_len / incoming[v].len() as f32;
        let max_allowed = if incoming[v].len() == 1 {
            max_in_chw + avg_len * MAX_CHW_GROWTH_PER_METER
        } else {
            max_in_chw + (sum_in_chw - max_in_chw) * 0.85 + avg_len * MAX_CHW_GROWTH_PER_METER
        };
        nodes[v].channel_half_width = nodes[v].channel_half_width.clamp(max_in_chw, max_allowed);
    }
}

fn compute_spring_distances(nodes: &[RiverNode]) -> Vec<f32> {
    let n = nodes.len();
    let mut in_deg = vec![0u32; n];
    for node in nodes {
        if let Some(next) = node.next {
            in_deg[next] += 1;
        }
    }
    let mut queue = VecDeque::new();
    let mut spring_dist = vec![f32::INFINITY; n];
    for (i, node) in nodes.iter().enumerate() {
        if in_deg[i] == 0 {
            queue.push_back(i);
            if !node.is_lake && !node.is_ocean && node.next.is_some() {
                spring_dist[i] = 0.0;
            }
        }
    }
    while let Some(u) = queue.pop_front() {
        if let Some(v) = nodes[u].next {
            if !nodes[v].is_lake && !nodes[v].is_ocean && spring_dist[u].is_finite() {
                let edge_len = (nodes[v].x - nodes[u].x).hypot(nodes[v].z - nodes[u].z);
                let cand = spring_dist[u] + edge_len;
                if nodes[v].in_count <= 1 {
                    spring_dist[v] = spring_dist[v].min(cand);
                }
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    spring_dist
}

fn enforce_river_water_profiles(nodes: &mut [RiverNode], start_surf: &[f32], spring_taper: &[f32]) {
    let mut in_deg = vec![0u32; nodes.len()];
    for node in nodes.iter() {
        if let Some(next) = node.next {
            in_deg[next] += 1;
        }
    }

    let mut queue = VecDeque::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }

    let mut topo = Vec::with_capacity(nodes.len());
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        if let Some(v) = nodes[u].next {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    let mut base_level = vec![f32::NEG_INFINITY; nodes.len()];
    for &u in topo.iter().rev() {
        base_level[u] = if nodes[u].is_ocean {
            0.0
        } else if nodes[u].is_lake {
            nodes[u].water_y
        } else if let Some(v) = nodes[u].next {
            base_level[v]
        } else {
            f32::NEG_INFINITY
        };

        if !nodes[u].is_lake && !nodes[u].is_ocean {
            nodes[u].water_y = nodes[u].water_y.max(base_level[u]);
        }
    }

    for &u in &topo {
        if let Some(v) = nodes[u].next
            && !nodes[v].is_lake
            && !nodes[v].is_ocean
        {
            nodes[v].water_y = nodes[v].water_y.min(nodes[u].water_y);
        }
    }

    let mut smoothed_w = vec![0.0_f32; nodes.len()];
    for _ in 0..RIVER_PROFILE_SMOOTH_PASSES {
        for (i, node) in nodes.iter().enumerate() {
            let pinned = node.is_terminal || node.is_ocean || node.is_lake || node.in_count != 1;
            if pinned {
                smoothed_w[i] = node.water_y;
                continue;
            }
            if let (Some(p), Some(n)) = (node.prev, node.next) {
                let w = 0.25 * nodes[p].water_y + 0.5 * node.water_y + 0.25 * nodes[n].water_y;
                let min_drop = 0.05 + 0.30 * spring_taper[i];
                let hi = nodes[p]
                    .water_y
                    .min((start_surf[i] - min_drop).max(base_level[i]))
                    .max(nodes[n].water_y);
                smoothed_w[i] = w.clamp(nodes[n].water_y, hi);
            } else {
                smoothed_w[i] = node.water_y;
            }
        }
        for (node, &w) in nodes.iter_mut().zip(&smoothed_w) {
            node.water_y = w;
        }
    }

    for &u in &topo {
        if let Some(v) = nodes[u].next
            && !nodes[v].is_lake
            && !nodes[v].is_ocean
        {
            nodes[v].water_y = nodes[v].water_y.min(nodes[u].water_y);
        }
    }
    for &u in topo.iter().rev() {
        if !nodes[u].is_lake && !nodes[u].is_ocean {
            nodes[u].water_y = nodes[u].water_y.max(base_level[u]);
        }
    }
}

#[derive(Clone, Copy)]
struct RiverEndpoint {
    x: f32,
    z: f32,
    water_y: f32,
    bed_y: f32,
    surf_y: f32,
    chw: f32,
    wall_slope: f32,
}

impl RiverEndpoint {
    fn from_node(node: &RiverNode) -> Self {
        Self {
            x: node.x,
            z: node.z,
            water_y: node.water_y,
            bed_y: node.bed_y,
            surf_y: node.surf_y,
            chw: node.channel_half_width,
            wall_slope: node.wall_slope,
        }
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            z: self.z + (other.z - self.z) * t,
            water_y: self.water_y + (other.water_y - self.water_y) * t,
            bed_y: self.bed_y + (other.bed_y - self.bed_y) * t,
            surf_y: self.surf_y + (other.surf_y - self.surf_y) * t,
            chw: self.chw + (other.chw - self.chw) * t,
            wall_slope: self.wall_slope + (other.wall_slope - self.wall_slope) * t,
        }
    }
}

fn emit_river_subsegment(segments: &mut Vec<RiverSegment>, a: RiverEndpoint, b: RiverEndpoint) {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let len_sq = dx * dx + dz * dz;
    if len_sq < 1e-4 {
        return;
    }
    let len = len_sq.sqrt();
    let inv_len_sq = 1.0 / len_sq;
    let cut_depth = (a.surf_y - a.water_y).max(b.surf_y - b.water_y).max(0.0);
    let chw = f32::midpoint(a.chw, b.chw);
    let rock_wall_slope = f32::midpoint(a.wall_slope, b.wall_slope);
    let rock_blend = smoothstep(3.0, 12.0, cut_depth);
    let wall_slope =
        DEFAULT_VALLEY_WALL_SLOPE + (rock_wall_slope - DEFAULT_VALLEY_WALL_SLOPE) * rock_blend;
    let wall = (chw * 1.4 + cut_depth / wall_slope).max(chw + 5.0);
    let vhw = chw + wall;
    let slope = ((a.water_y - b.water_y) / len).max(0.0);

    segments.push(RiverSegment {
        ax: a.x,
        az: a.z,
        dx,
        dz,
        inv_len_sq,
        bed_y_a: a.bed_y,
        bed_y_b: b.bed_y,
        water_y_a: a.water_y,
        water_y_b: b.water_y,
        channel_half_width: chw,
        valley_half_width: vhw,
        slope,
    });
}

fn emit_quadratic_bezier(
    segments: &mut Vec<RiverSegment>,
    a: RiverEndpoint,
    ctrl: RiverEndpoint,
    c: RiverEndpoint,
    steps: usize,
) {
    let mut prev = a;
    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let u = 1.0 - t;
        let w0 = u * u;
        let w1 = 2.0 * u * t;
        let w2 = t * t;
        let pt = RiverEndpoint {
            x: w0 * a.x + w1 * ctrl.x + w2 * c.x,
            z: w0 * a.z + w1 * ctrl.z + w2 * c.z,
            water_y: w0 * a.water_y + w1 * ctrl.water_y + w2 * c.water_y,
            bed_y: w0 * a.bed_y + w1 * ctrl.bed_y + w2 * c.bed_y,
            surf_y: w0 * a.surf_y + w1 * ctrl.surf_y + w2 * c.surf_y,
            chw: w0 * a.chw + w1 * ctrl.chw + w2 * c.chw,
            wall_slope: w0 * a.wall_slope + w1 * ctrl.wall_slope + w2 * c.wall_slope,
        };
        emit_river_subsegment(segments, prev, pt);
        prev = pt;
    }
}

fn build_river_segments(nodes: &[RiverNode]) -> Vec<RiverSegment> {
    let main_prev = compute_main_prev(nodes);
    let mut corner_in: Vec<Option<RiverEndpoint>> = vec![None; nodes.len()];
    let mut corner_out: Vec<Option<RiverEndpoint>> = vec![None; nodes.len()];
    let mut segments = Vec::new();

    for (i, node) in nodes.iter().enumerate() {
        let (Some(p), Some(n)) = (main_prev[i], node.next) else {
            continue;
        };
        let ux = node.x - nodes[p].x;
        let uz = node.z - nodes[p].z;
        let vx = nodes[n].x - node.x;
        let vz = nodes[n].z - node.z;
        let l1 = ux.hypot(uz);
        let l2 = vx.hypot(vz);
        if l1 < 1e-3 || l2 < 1e-3 {
            continue;
        }
        let cos_t = ((ux * vx + uz * vz) / (l1 * l2)).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        if theta > 0.10 || (theta > 0.05 && node.channel_half_width > 10.0) {
            let frac =
                (0.32 + 0.12 * (theta / std::f32::consts::FRAC_PI_2).min(1.0)).clamp(0.30, 0.44);
            let ep_i = RiverEndpoint::from_node(node);
            let ep_p = RiverEndpoint::from_node(&nodes[p]);
            let ep_n = RiverEndpoint::from_node(&nodes[n]);
            let cin = ep_i.lerp(ep_p, frac);
            let cout = ep_i.lerp(ep_n, frac);
            corner_in[i] = Some(cin);
            corner_out[i] = Some(cout);
            let steps = if theta > 0.70 {
                4
            } else if theta > 0.30 {
                3
            } else {
                2
            };
            emit_quadratic_bezier(&mut segments, cin, ep_i, cout, steps);
        }
    }

    for (a_idx, a) in nodes.iter().enumerate() {
        let Some(b_idx) = a.next else {
            continue;
        };
        let b = &nodes[b_idx];
        let start = corner_out[a_idx].unwrap_or_else(|| RiverEndpoint::from_node(a));

        if main_prev[b_idx] == Some(a_idx) {
            let mut end = corner_in[b_idx].unwrap_or_else(|| RiverEndpoint::from_node(b));
            if corner_in[b_idx].is_none() && (b.is_lake || b.is_ocean) {
                end.chw = a.channel_half_width;
            }
            emit_river_subsegment(&mut segments, start, end);
        } else {
            let depth_a = (a.water_y - a.bed_y).max(0.5);
            let end = RiverEndpoint {
                x: b.x,
                z: b.z,
                water_y: b.water_y,
                bed_y: (b.water_y - depth_a).max(b.bed_y),
                surf_y: b.surf_y,
                chw: a.channel_half_width.max(b.channel_half_width * 0.45),
                wall_slope: a.wall_slope,
            };
            if let Some(d_idx) = b.next {
                let ddx = nodes[d_idx].x - b.x;
                let ddz = nodes[d_idx].z - b.z;
                let dlen = ddx.hypot(ddz);
                let dist = (end.x - start.x).hypot(end.z - start.z);
                if dlen > 1e-4 && dist > 1e-3 {
                    let tx = ddx / dlen;
                    let tz = ddz / dlen;
                    let ctrl = RiverEndpoint {
                        x: end.x - tx * 0.45 * dist,
                        z: end.z - tz * 0.45 * dist,
                        water_y: f32::midpoint(start.water_y, end.water_y),
                        bed_y: f32::midpoint(start.bed_y, end.bed_y),
                        surf_y: f32::midpoint(start.surf_y, end.surf_y),
                        chw: f32::midpoint(start.chw, end.chw),
                        wall_slope: f32::midpoint(start.wall_slope, end.wall_slope),
                    };
                    emit_quadratic_bezier(&mut segments, start, ctrl, end, 3);
                    continue;
                }
            }
            emit_river_subsegment(&mut segments, start, end);
        }
    }
    segments
}

fn spring_site_hash(x: f32, z: f32, seed: u64) -> (f32, f32, f32) {
    let mut h = u64::from(x.to_bits()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(z.to_bits()).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed;
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    let a = ((h & 0xFFFF) as f32) / 65535.0;
    let b = (((h >> 16) & 0xFFFF) as f32) / 65535.0;
    let c = (((h >> 32) & 0xFFFF) as f32) / 65535.0;
    (a, b, c)
}

fn extract_spring_sites(
    nodes: &[RiverNode],
    segments: &[RiverSegment],
    seed: u64,
    push_array: &PushArray,
    geology: &Geology,
) -> Vec<SpringSite> {
    let mut out_seg_by_start: HashMap<(i64, i64), &RiverSegment> =
        HashMap::with_capacity(segments.len());
    for seg in segments {
        out_seg_by_start
            .entry(quantize_endpoint(seg.ax, seg.az))
            .or_insert(seg);
    }

    let mut springs = Vec::new();
    for node in nodes {
        if node.in_count != 0 || node.is_lake || node.is_ocean {
            continue;
        }
        let Some(seg) = out_seg_by_start.get(&quantize_endpoint(node.x, node.z)) else {
            continue;
        };
        let (dir_x, dir_z) = segment_unit_dir(seg);
        let push = push_array.sample(f64::from(node.x), f64::from(node.z));
        let slope = push.slope();
        let prov = geology.province_at(f64::from(node.x), f64::from(node.z));
        let rock = geology.sample_bedrock(
            f64::from(node.x),
            push.bedrock_y,
            f64::from(node.z),
            push.strata_shift,
            prov,
        );
        let (r0, r1, r2) = spring_site_hash(node.x, node.z, seed);
        let jitter = (r0 - 0.5) * 0.05;
        let is_coherent_rock = !matches!(rock, crate::geology::BedrockKind::Shale);
        let is_alcove = is_coherent_rock
            && (slope >= 0.20 + jitter || (slope >= 0.14 + jitter && push.loose_thickness < 1.5));

        if is_alcove {
            springs.push(SpringSite {
                x: seg.ax,
                z: seg.az,
                dir_x,
                dir_z,
                water_y: seg.water_y_a,
                bed_y: seg.bed_y_a,
                channel_half_width: seg.channel_half_width,
                valley_half_width: seg.valley_half_width,
                length: 6.0 + 4.0 * r1,
                half_width: (4.5 + 3.0 * r2).max(seg.channel_half_width + 2.5),
                wall_slope: rock.gorge_wall_slope().clamp(0.85, 1.15),
                kind: SPRING_KIND_ROCKY_ALCOVE,
            });
        } else {
            springs.push(SpringSite {
                x: seg.ax,
                z: seg.az,
                dir_x,
                dir_z,
                water_y: seg.water_y_a,
                bed_y: seg.bed_y_a,
                channel_half_width: seg.channel_half_width,
                valley_half_width: seg.valley_half_width,
                length: 22.0 + 12.0 * r1,
                half_width: (7.5 + 4.0 * r2).max(seg.valley_half_width),
                wall_slope: 0.25,
                kind: SPRING_KIND_SEEP_SWALE,
            });
        }
    }
    springs
}
