use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};

use crate::config::{CoastEdge, CoastMode, WorldGenConfig};
use crate::rng::WorldRng;

const TIER1_CELL_METERS: f32 = 8_000.0;
const TIER2_CELL_METERS: f32 = 1_000.0;
const TIER34_CELL_METERS: f32 = 250.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PushSegment {
    pub ax: f32,
    pub az: f32,
    pub dx: f32,
    pub dz: f32,
    pub inv_len_sq: f32,
    pub impact: f32,
    pub peak: f32,
    pub radius: f32,
    pub orig_radius: f32,
    pub kernel_power: f32,
    pub asymmetry: f32,
    pub tier: u8,
    pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<PushSegment>() == 48);

#[derive(Debug, Clone, Copy, Default)]
pub struct PushSample {
    pub bedrock_y: f32,
    pub grad_x: f32,
    pub grad_z: f32,
    pub strata_shift: f32,
    pub loose_thickness: f32,
    pub surface_y: f32,
}

impl PushSample {
    pub fn slope(&self) -> f32 {
        (self.grad_x * self.grad_x + self.grad_z * self.grad_z).sqrt()
    }
}

#[derive(Debug, Clone)]
struct SpatialGridTier {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    dim: usize,
    cell_size: f32,
    origin: f32,
}

impl SpatialGridTier {
    fn build(
        segments: &[PushSegment],
        world_size_meters: f32,
        cell_size: f32,
        tier_filter: impl Fn(u8) -> bool,
    ) -> Self {
        let origin = -world_size_meters * 0.5;
        let dim = ((world_size_meters / cell_size).ceil() as usize).max(1);
        let cell_count = dim * dim;
        let mut counts = vec![0u32; cell_count];

        for seg in segments {
            if !tier_filter(seg.tier) {
                continue;
            }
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

        for (seg_idx, seg) in segments.iter().enumerate() {
            if !tier_filter(seg.tier) {
                continue;
            }
            let seg_idx_u32 = seg_idx as u32;
            let (x0, x1, z0, z1) = segment_cell_bounds(seg, origin, cell_size, dim);
            for cz in z0..=z1 {
                let row = cz * dim;
                for cx in x0..=x1 {
                    let cell = row + cx;
                    let dst = cursor[cell] as usize;
                    indices[dst] = seg_idx_u32;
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
        let cx = (((x - self.origin) / self.cell_size).floor() as isize)
            .clamp(0, (self.dim - 1) as isize) as usize;
        let cz = (((z - self.origin) / self.cell_size).floor() as isize)
            .clamp(0, (self.dim - 1) as isize) as usize;
        let cell = cz * self.dim + cx;
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        &self.indices[start..end]
    }
}

fn segment_cell_bounds(
    seg: &PushSegment,
    origin: f32,
    cell_size: f32,
    dim: usize,
) -> (usize, usize, usize, usize) {
    let bx = seg.ax + seg.dx;
    let bz = seg.az + seg.dz;
    let r = seg.radius.max(seg.orig_radius);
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
pub struct PushArray {
    segments: Vec<PushSegment>,
    tier1_grid: SpatialGridTier,
    tier2_grid: SpatialGridTier,
    tier34_grid: SpatialGridTier,
    world_size_meters: f32,
    coast_mode: CoastMode,
    micro_detail_amplitude: f32,
}

impl PushArray {
    pub fn generate(config: &WorldGenConfig) -> Self {
        let mut rng = WorldRng::new(config.seed).fork(0x5055_5348_0001);
        let half = config.half_size_meters();
        let total = config.push_segment_count as usize;

        let t1_count = ((total as f32) * 0.003).round().max(16.0) as usize;
        let t1_count = t1_count.min(total);
        let t2_count = ((total as f32) * 0.065).round().max(64.0) as usize;
        let t2_count = t2_count.min(total - t1_count);
        let t3_count = ((total as f32) * 0.302).round().max(128.0) as usize;
        let t3_count = t3_count.min(total - t1_count - t2_count);
        let t4_count = total - t1_count - t2_count - t3_count;

        let mut segments = Vec::with_capacity(total);
        generate_tier1(&mut rng, half, config.coast_mode, t1_count, &mut segments);
        let t2_start = segments.len();
        let t2_steep = generate_tier2(&mut rng, half, config.coast_mode, t2_count, &mut segments);
        let t2_end = segments.len();
        generate_tier3(
            &mut rng,
            half,
            t2_start,
            t2_end,
            &t2_steep,
            t3_count,
            &mut segments,
        );
        generate_tier4(&mut rng, half, t4_count, &mut segments);

        Self::from_segments(segments, config)
    }

    pub fn from_segments(segments: Vec<PushSegment>, config: &WorldGenConfig) -> Self {
        let world_size_meters = config.world_size_meters as f32;
        let tier1_grid =
            SpatialGridTier::build(&segments, world_size_meters, TIER1_CELL_METERS, |t| t == 1);
        let tier2_grid =
            SpatialGridTier::build(&segments, world_size_meters, TIER2_CELL_METERS, |t| t == 2);
        let tier34_grid =
            SpatialGridTier::build(&segments, world_size_meters, TIER34_CELL_METERS, |t| t >= 3);

        Self {
            segments,
            tier1_grid,
            tier2_grid,
            tier34_grid,
            world_size_meters,
            coast_mode: config.coast_mode,
            micro_detail_amplitude: config.micro_detail_amplitude,
        }
    }

    pub fn segments(&self) -> &[PushSegment] {
        &self.segments
    }

    pub fn nearby_segments(&self, x: f64, z: f64) -> Vec<(usize, PushSegment)> {
        let px = x as f32;
        let pz = z as f32;
        let mut indices = Vec::new();
        indices.extend_from_slice(self.tier1_grid.cell_slice(px, pz));
        indices.extend_from_slice(self.tier2_grid.cell_slice(px, pz));
        indices.extend_from_slice(self.tier34_grid.cell_slice(px, pz));
        indices.sort_unstable();
        indices.dedup();
        indices
            .into_iter()
            .map(|idx| (idx as usize, self.segments[idx as usize]))
            .collect()
    }

    pub fn sample(&self, x: f64, z: f64) -> PushSample {
        let px = x as f32;
        let pz = z as f32;
        let half = self.world_size_meters * 0.5;

        let (mut bedrock_y, mut grad_x, mut grad_z) =
            base_elevation_and_grad(px, pz, half, self.coast_mode);
        let mut strata_shift = 0.0_f32;
        let mut colluvial_apron = 0.0_f32;
        let mut basin_fill = 0.0_f32;

        self.accumulate_tier(
            self.tier1_grid.cell_slice(px, pz),
            px,
            pz,
            &mut bedrock_y,
            &mut grad_x,
            &mut grad_z,
            &mut strata_shift,
            &mut colluvial_apron,
            &mut basin_fill,
        );
        self.accumulate_tier(
            self.tier2_grid.cell_slice(px, pz),
            px,
            pz,
            &mut bedrock_y,
            &mut grad_x,
            &mut grad_z,
            &mut strata_shift,
            &mut colluvial_apron,
            &mut basin_fill,
        );
        self.accumulate_tier(
            self.tier34_grid.cell_slice(px, pz),
            px,
            pz,
            &mut bedrock_y,
            &mut grad_x,
            &mut grad_z,
            &mut strata_shift,
            &mut colluvial_apron,
            &mut basin_fill,
        );

        let slope_sq = grad_x * grad_x + grad_z * grad_z;
        let slope = slope_sq.sqrt();
        let retain = 1.0 - smoothstep(0.16 * 0.16, 0.66 * 0.66, slope_sq);
        let base_loam = 2.6 + 0.6 * (1.0 - smoothstep(0.12, 0.40, slope));
        let apron = soft_cap(colluvial_apron, 2.5);
        let fill = soft_cap(basin_fill, 3.5);
        let base_loose = ((base_loam + apron + fill) * retain).max(0.0);
        let outcrop_band = smoothstep(0.42, 0.56, slope) * (1.0 - smoothstep(0.64, 0.70, slope));
        let loose_thickness = if base_loose > 0.0 && outcrop_band > 0.0 {
            (base_loose + outcrop_noise_2d(x, z) * 0.42 * outcrop_band).max(0.0)
        } else {
            base_loose
        };

        let micro = if self.micro_detail_amplitude > 0.0 {
            ((px * 0.07).sin() * (pz * 0.07).cos()) * self.micro_detail_amplitude
        } else {
            0.0
        };

        let surface_y = bedrock_y + loose_thickness + micro;

        PushSample {
            bedrock_y,
            grad_x,
            grad_z,
            strata_shift,
            loose_thickness,
            surface_y,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_tier(
        &self,
        indices: &[u32],
        px: f32,
        pz: f32,
        bedrock_y: &mut f32,
        grad_x: &mut f32,
        grad_z: &mut f32,
        strata_shift: &mut f32,
        colluvial_apron: &mut f32,
        basin_fill: &mut f32,
    ) {
        for &idx in indices {
            let seg = &self.segments[idx as usize];
            let vx = px - seg.ax;
            let vz = pz - seg.az;
            let t_seg = ((vx * seg.dx + vz * seg.dz) * seg.inv_len_sq).clamp(0.0, 1.0);
            let del_x = vx - t_seg * seg.dx;
            let del_z = vz - t_seg * seg.dz;
            let dist_sq = del_x * del_x + del_z * del_z;

            let inv_r2 = 1.0 / (seg.radius * seg.radius);
            let u2 = dist_sq * inv_r2;

            if u2 < 1.0 {
                let one_minus_u2 = 1.0 - u2;
                let inv_len = if seg.inv_len_sq > 0.0 {
                    seg.inv_len_sq.sqrt()
                } else {
                    0.0
                };
                let asym = if inv_len > 0.0 {
                    let cross = vx * seg.dz - vz * seg.dx;
                    let side = (cross * inv_len / seg.radius).clamp(-1.0, 1.0);
                    1.0 + seg.asymmetry * side
                } else {
                    1.0
                };

                let k_eroded = one_minus_u2.powf(seg.kernel_power);
                let dk_du2 = -seg.kernel_power * one_minus_u2.powf(seg.kernel_power - 1.0);
                let weight = seg.peak * asym;

                *bedrock_y += weight * k_eroded;
                let grad_factor = weight * dk_du2 * (2.0 * inv_r2);
                *grad_x += grad_factor * del_x;
                *grad_z += grad_factor * del_z;
                if inv_len > 0.0 && seg.asymmetry != 0.0 {
                    let asym_grad = seg.peak * k_eroded * seg.asymmetry * inv_len / seg.radius;
                    *grad_x += asym_grad * seg.dz;
                    *grad_z -= asym_grad * seg.dx;
                }

                if seg.impact > 0.0 {
                    let tier_apron_w = match seg.tier {
                        1 => 0.0,
                        2 => 0.6,
                        _ => 1.0,
                    };
                    if tier_apron_w > 0.0 {
                        let eroded_uplift = (seg.impact - seg.peak).max(0.0);
                        let u4 = u2 * u2;
                        let u8 = u4 * u4;
                        let apron_k = (729.0 / 16.0) * u8 * one_minus_u2 * one_minus_u2;
                        *colluvial_apron += tier_apron_w * eroded_uplift * 0.08 * apron_k;
                    }
                } else {
                    let tier_basin_w = match seg.tier {
                        1 => 0.15,
                        2 => 0.5,
                        _ => 1.0,
                    };
                    let depth = (-seg.peak).max(0.0);
                    let fill_k = one_minus_u2 * one_minus_u2;
                    *basin_fill += tier_basin_w * depth * 0.03 * fill_k;
                }
            }

            let inv_orig_r2 = 1.0 / (seg.orig_radius * seg.orig_radius);
            let u2_orig = dist_sq * inv_orig_r2;
            if u2_orig < 1.0 {
                let one_minus_u2_orig = 1.0 - u2_orig;
                let k_orig = one_minus_u2_orig * one_minus_u2_orig;
                *strata_shift += seg.impact * k_orig;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_segment(
    ax: f32,
    az: f32,
    dx: f32,
    dz: f32,
    impact: f32,
    peak: f32,
    radius: f32,
    orig_radius: f32,
    kernel_power: f32,
    asymmetry: f32,
    tier: u8,
) -> PushSegment {
    let len_sq = dx * dx + dz * dz;
    let inv_len_sq = if len_sq > 1e-4 { 1.0 / len_sq } else { 0.0 };
    PushSegment {
        ax,
        az,
        dx,
        dz,
        inv_len_sq,
        impact,
        peak,
        radius,
        orig_radius,
        kernel_power: kernel_power.max(2.0),
        asymmetry,
        tier,
        pad: [0; 3],
    }
}

fn generate_tier1(
    rng: &mut WorldRng,
    half: f32,
    coast_mode: CoastMode,
    count: usize,
    segments: &mut Vec<PushSegment>,
) {
    for _ in 0..count {
        let cx = rng.range_f32(-half * 0.90, half * 0.90);
        let cz = rng.range_f32(-half * 0.90, half * 0.90);
        let angle = rng.range_f32(0.0, TAU);
        let len = rng.range_f32(5_000.0, 16_000.0);
        let dx = angle.cos() * len;
        let dz = angle.sin() * len;
        let ax = cx - 0.5 * dx;
        let az = cz - 0.5 * dz;

        let near_ocean = is_near_ocean_shelf(cx, cz, half, coast_mode);
        let sign = if near_ocean {
            if rng.chance(0.85) { -1.0 } else { 1.0 }
        } else if rng.chance(0.82) {
            1.0
        } else {
            -1.0
        };

        let mag = if near_ocean {
            if sign < 0.0 {
                rng.range_f32(80.0, 170.0)
            } else {
                rng.range_f32(55.0, 125.0)
            }
        } else if sign > 0.0 {
            rng.range_f32(55.0, 135.0)
        } else {
            rng.range_f32(35.0, 85.0)
        };
        let age = rng.range_f32(0.50, 0.85);
        let impact = sign * mag;
        let peak = sign * mag * (1.0 - age * 0.60);
        let orig_radius = rng.range_f32(3_500.0, 8_500.0);
        let radius = orig_radius * (1.0 + age * 0.12);
        let kernel_power = 2.0 + age * 0.8;
        let asymmetry = rng.range_f32(-0.22, 0.22);

        segments.push(make_segment(
            ax,
            az,
            dx,
            dz,
            impact,
            peak,
            radius,
            orig_radius,
            kernel_power,
            asymmetry,
            1,
        ));
    }
}

fn sample_tier1_elevation(
    t1_segments: &[PushSegment],
    px: f32,
    pz: f32,
    half: f32,
    coast_mode: CoastMode,
) -> f32 {
    let (mut y, _, _) = base_elevation_and_grad(px, pz, half, coast_mode);
    for seg in t1_segments {
        let vx = px - seg.ax;
        let vz = pz - seg.az;
        let t_seg = ((vx * seg.dx + vz * seg.dz) * seg.inv_len_sq).clamp(0.0, 1.0);
        let del_x = vx - t_seg * seg.dx;
        let del_z = vz - t_seg * seg.dz;
        let dist_sq = del_x * del_x + del_z * del_z;
        let inv_r2 = 1.0 / (seg.radius * seg.radius);
        let u2 = dist_sq * inv_r2;
        if u2 < 1.0 {
            let one_minus_u2 = 1.0 - u2;
            let inv_len = if seg.inv_len_sq > 0.0 {
                seg.inv_len_sq.sqrt()
            } else {
                0.0
            };
            let asym = if inv_len > 0.0 {
                let cross = vx * seg.dz - vz * seg.dx;
                let side = (cross * inv_len / seg.radius).clamp(-1.0, 1.0);
                1.0 + seg.asymmetry * side
            } else {
                1.0
            };
            y += seg.peak * asym * one_minus_u2.powf(seg.kernel_power);
        }
    }
    y
}

struct Tier2Cluster {
    cx: f32,
    cz: f32,
    sign: f32,
    base_angle: f32,
    spread: f32,
    is_upland_mountain: bool,
}

fn build_tier2_clusters(
    rng: &mut WorldRng,
    half: f32,
    coast_mode: CoastMode,
    t1_segments: &[PushSegment],
    count: usize,
) -> Vec<Tier2Cluster> {
    let cluster_count = (count / 42).max(24);
    let mut raw = Vec::with_capacity(cluster_count);
    let mut inland_y = Vec::with_capacity(cluster_count);
    for _ in 0..cluster_count {
        let cx = rng.range_f32(-half * 0.92, half * 0.92);
        let cz = rng.range_f32(-half * 0.92, half * 0.92);
        let near_ocean = is_near_ocean_shelf(cx, cz, half, coast_mode);
        let t1_y = sample_tier1_elevation(t1_segments, cx, cz, half, coast_mode);
        if !near_ocean {
            inland_y.push(t1_y);
        }
        raw.push((cx, cz, near_ocean, t1_y));
    }

    let upland_cutoff = if inland_y.is_empty() {
        90.0
    } else {
        inland_y.sort_by(f32::total_cmp);
        inland_y[(inland_y.len() * 60) / 100].max(90.0)
    };

    let mut clusters = Vec::with_capacity(cluster_count);
    for (cx, cz, near_ocean, t1_y) in raw {
        let (sign, is_upland_mountain) = if near_ocean {
            (if rng.chance(0.75) { -1.0 } else { 1.0 }, false)
        } else if t1_y >= upland_cutoff && rng.chance(0.82) {
            (1.0, true)
        } else {
            (if rng.chance(0.86) { 1.0 } else { -1.0 }, false)
        };
        let base_angle = rng.range_f32(0.0, TAU);
        let spread = rng.range_f32(1_800.0, 5_000.0);
        clusters.push(Tier2Cluster {
            cx,
            cz,
            sign,
            base_angle,
            spread,
            is_upland_mountain,
        });
    }
    clusters
}

fn generate_tier2(
    rng: &mut WorldRng,
    half: f32,
    coast_mode: CoastMode,
    count: usize,
    segments: &mut Vec<PushSegment>,
) -> Vec<bool> {
    let t1_len = segments.len();
    let mut steep_flags = Vec::with_capacity(count);
    let clusters = build_tier2_clusters(rng, half, coast_mode, &segments[..t1_len], count);

    let mut spawned = 0usize;
    while spawned < count {
        let remaining = count - spawned;
        let group_size = if remaining <= 4 {
            remaining
        } else if remaining == 5 {
            if rng.chance(0.5) { 2 } else { 3 }
        } else {
            rng.range_usize(2, 5)
        };

        let cluster = &clusters[rng.range_usize(0, clusters.len())];
        let off_ang = rng.range_f32(0.0, TAU);
        let off_r = rng.next_f32().sqrt() * cluster.spread;
        let fx = (cluster.cx + off_ang.cos() * off_r).clamp(-half * 0.95, half * 0.95);
        let fz = (cluster.cz + off_ang.sin() * off_r).clamp(-half * 0.95, half * 0.95);
        let landform_angle = cluster.base_angle + rng.range_f32(-0.45, 0.45);
        let steep_ridge = cluster.is_upland_mountain && rng.chance(0.48);

        let mut anchor_ax = 0.0_f32;
        let mut anchor_az = 0.0_f32;
        let mut anchor_dx = 0.0_f32;
        let mut anchor_dz = 0.0_f32;
        let mut anchor_radius = 0.0_f32;

        for k in 0..group_size {
            let (orig_radius, len, mag, age, kernel_power, asymmetry) = if steep_ridge {
                let orig_radius = rng.range_f32(170.0, 400.0);
                let len = (orig_radius * rng.range_f32(2.2, 4.8)).clamp(650.0, 2_200.0);
                let mag = rng.range_f32(52.0, 120.0);
                let age = rng.range_f32(0.06, 0.30);
                let kernel_power = 2.0 + age * 0.45;
                let asym_sign = if rng.chance(0.5) { 1.0 } else { -1.0 };
                let asymmetry = asym_sign * rng.range_f32(0.35, 0.68);
                (orig_radius, len, mag, age, kernel_power, asymmetry)
            } else {
                let orig_radius = rng.range_f32(340.0, 920.0);
                let len = (orig_radius * rng.range_f32(1.7, 3.6)).clamp(750.0, 2_600.0);
                let mag = if cluster.sign > 0.0 {
                    rng.range_f32(24.0, 56.0)
                } else {
                    rng.range_f32(14.0, 34.0)
                };
                let age = rng.range_f32(0.28, 0.62);
                let kernel_power = 2.0 + age * 0.55;
                let asymmetry = rng.range_f32(-0.30, 0.30);
                (orig_radius, len, mag, age, kernel_power, asymmetry)
            };

            let impact = cluster.sign * mag;
            let peak = if steep_ridge {
                cluster.sign * mag * (1.0 - age * 0.42)
            } else {
                cluster.sign * mag * (1.0 - age * 0.48)
            };
            let radius = orig_radius * (1.0 + age * if steep_ridge { 0.06 } else { 0.08 });

            let (ax, az, dx, dz) = if k == 0 {
                let dx = landform_angle.cos() * len;
                let dz = landform_angle.sin() * len;
                let ax = (fx - 0.5 * dx).clamp(-half * 0.96, half * 0.96);
                let az = (fz - 0.5 * dz).clamp(-half * 0.96, half * 0.96);
                anchor_ax = ax;
                anchor_az = az;
                anchor_dx = dx;
                anchor_dz = dz;
                anchor_radius = orig_radius;
                (ax, az, dx, dz)
            } else {
                let t = rng.range_f32(0.15, 0.85);
                let px = anchor_ax + anchor_dx * t;
                let pz = anchor_az + anchor_dz * t;
                let lat_ang = rng.range_f32(0.0, TAU);
                let lat_r = rng.range_f32(0.20, 0.70) * anchor_radius;
                let mx = px + lat_ang.cos() * lat_r;
                let mz = pz + lat_ang.sin() * lat_r;
                let side_sign = if rng.chance(0.5) { 1.0 } else { -1.0 };
                let angle = landform_angle + side_sign * rng.range_f32(0.25, 1.15);
                let dx = angle.cos() * len;
                let dz = angle.sin() * len;
                let ax = (mx - 0.5 * dx).clamp(-half * 0.96, half * 0.96);
                let az = (mz - 0.5 * dz).clamp(-half * 0.96, half * 0.96);
                (ax, az, dx, dz)
            };

            segments.push(make_segment(
                ax,
                az,
                dx,
                dz,
                impact,
                peak,
                radius,
                orig_radius,
                kernel_power,
                asymmetry,
                2,
            ));
            steep_flags.push(steep_ridge);
        }

        spawned += group_size;
    }

    steep_flags
}

fn generate_tier3(
    rng: &mut WorldRng,
    half: f32,
    t2_start: usize,
    t2_end: usize,
    t2_steep: &[bool],
    count: usize,
    segments: &mut Vec<PushSegment>,
) {
    if t2_end <= t2_start {
        return;
    }
    let t2_len = t2_end - t2_start;
    for _ in 0..count {
        let rel = rng.range_usize(0, t2_len);
        let parent = segments[t2_start + rel];
        let parent_steep = t2_steep[rel];
        let parent_t = rng.next_f32();
        let px = parent.ax + parent.dx * parent_t;
        let pz = parent.az + parent.dz * parent_t;
        let off_ang = rng.range_f32(0.0, TAU);
        let off_r = rng.next_f32().sqrt() * parent.radius * 0.95;
        let mx = (px + off_ang.cos() * off_r).clamp(-half * 0.98, half * 0.98);
        let mz = (pz + off_ang.sin() * off_r).clamp(-half * 0.98, half * 0.98);

        let parent_angle = if parent.inv_len_sq > 0.0 {
            parent.dz.atan2(parent.dx)
        } else {
            rng.range_f32(0.0, TAU)
        };
        let angle = if rng.chance(0.55) {
            parent_angle + rng.range_f32(-0.42, 0.42)
        } else {
            let side_sign = if rng.chance(0.5) { 1.0 } else { -1.0 };
            parent_angle + side_sign * rng.range_f32(0.55, 1.30)
        };

        let sign = if parent.impact >= 0.0 {
            if rng.chance(0.92) { 1.0 } else { -1.0 }
        } else if rng.chance(0.60) {
            -1.0
        } else {
            1.0
        };
        let is_steep = parent_steep && sign > 0.0 && rng.chance(0.55);

        let (orig_radius, len, mag, age, kernel_power, asymmetry) = if is_steep {
            let orig_radius = rng.range_f32(65.0, 155.0);
            let len = if rng.chance(0.05) {
                0.0
            } else {
                orig_radius * rng.range_f32(1.8, 3.8)
            };
            let mag = rng.range_f32(22.0, 56.0);
            let age = rng.range_f32(0.04, 0.24);
            let kernel_power = 2.0 + age * 0.35;
            let asym_sign = if rng.chance(0.5) { 1.0 } else { -1.0 };
            let asymmetry = asym_sign * rng.range_f32(0.30, 0.62);
            (orig_radius, len, mag, age, kernel_power, asymmetry)
        } else {
            let orig_radius = rng.range_f32(90.0, 230.0);
            let len = if rng.chance(0.05) {
                0.0
            } else {
                orig_radius * rng.range_f32(1.6, 3.4)
            };
            let mag = if sign > 0.0 {
                rng.range_f32(9.0, 26.0)
            } else {
                rng.range_f32(4.5, 13.0)
            };
            let age = rng.range_f32(0.20, 0.50);
            let kernel_power = 2.0 + age * 0.4;
            let asymmetry = rng.range_f32(-0.26, 0.26);
            (orig_radius, len, mag, age, kernel_power, asymmetry)
        };

        let impact = sign * mag;
        let peak = if is_steep {
            sign * mag * (1.0 - age * 0.38)
        } else {
            sign * mag * (1.0 - age * 0.42)
        };
        let radius = orig_radius * (1.0 + age * if is_steep { 0.05 } else { 0.06 });
        let dx = angle.cos() * len;
        let dz = angle.sin() * len;
        let ax = (mx - 0.5 * dx).clamp(-half * 0.98, half * 0.98);
        let az = (mz - 0.5 * dz).clamp(-half * 0.98, half * 0.98);

        segments.push(make_segment(
            ax,
            az,
            dx,
            dz,
            impact,
            peak,
            radius,
            orig_radius,
            kernel_power,
            asymmetry,
            3,
        ));
    }
}

fn generate_tier4(rng: &mut WorldRng, half: f32, count: usize, segments: &mut Vec<PushSegment>) {
    let base_grain = rng.range_f32(0.0, TAU);
    let a1 = rng.range_f32(0.0, TAU);
    let a2 = rng.range_f32(0.0, TAU);
    let p1 = rng.range_f32(0.0, TAU);
    let p2 = rng.range_f32(0.0, TAU);

    for _ in 0..count {
        let mx = rng.range_f32(-half * 0.98, half * 0.98);
        let mz = rng.range_f32(-half * 0.98, half * 0.98);
        let grain_angle = base_grain
            + 0.85 * ((mx * a1.cos() + mz * a1.sin()) * 0.00045 + p1).sin()
            + 0.55 * ((mx * a2.cos() + mz * a2.sin()) * 0.00075 + p2).cos();
        let angle = grain_angle + rng.range_f32(-0.55, 0.55);
        let orig_radius = rng.range_f32(110.0, 270.0);
        let len = if rng.chance(0.05) {
            0.0
        } else {
            orig_radius * rng.range_f32(1.8, 3.5)
        };
        let dx = angle.cos() * len;
        let dz = angle.sin() * len;
        let ax = (mx - 0.5 * dx).clamp(-half * 0.98, half * 0.98);
        let az = (mz - 0.5 * dz).clamp(-half * 0.98, half * 0.98);

        let sign = if rng.chance(0.88) { 1.0 } else { -1.0 };
        let mag = if sign > 0.0 {
            rng.range_f32(4.5, 13.5)
        } else {
            rng.range_f32(2.5, 6.5)
        };
        let age = rng.range_f32(0.24, 0.58);
        let impact = sign * mag;
        let peak = sign * mag * (1.0 - age * 0.42);
        let radius = orig_radius * (1.0 + age * 0.08);
        let kernel_power = 2.0 + age * 0.4;
        let asymmetry = rng.range_f32(-0.22, 0.22);

        segments.push(make_segment(
            ax,
            az,
            dx,
            dz,
            impact,
            peak,
            radius,
            orig_radius,
            kernel_power,
            asymmetry,
            4,
        ));
    }
}

fn is_near_ocean_shelf(x: f32, z: f32, half: f32, coast_mode: CoastMode) -> bool {
    let CoastMode::OceanEdge(edge) = coast_mode else {
        return false;
    };
    let shelf_band = half * 0.35;
    match edge {
        CoastEdge::West => x < -half + shelf_band,
        CoastEdge::East => x > half - shelf_band,
        CoastEdge::North => z < -half + shelf_band,
        CoastEdge::South => z > half - shelf_band,
    }
}

fn base_elevation_and_grad(x: f32, z: f32, half: f32, coast_mode: CoastMode) -> (f32, f32, f32) {
    match coast_mode {
        CoastMode::Landlocked => {
            let inv_h2 = 1.0 / (half * half).max(1.0);
            let r2 = (x * x + z * z) * inv_h2;
            let dome_drop = 95.0;
            let h = 85.0 - dome_drop * r2;
            let gx = -2.0 * dome_drop * x * inv_h2;
            let gz = -2.0 * dome_drop * z * inv_h2;
            (h, gx, gz)
        }
        CoastMode::OceanEdge(edge) => {
            let (coord, sign_dir, cross_coord) = match edge {
                CoastEdge::West => (x + half, 1.0_f32, z),
                CoastEdge::East => (half - x, -1.0_f32, z),
                CoastEdge::North => (z + half, 1.0_f32, x),
                CoastEdge::South => (half - z, -1.0_f32, x),
            };
            let world_span = (2.0 * half).max(1.0);
            let u_ocean = (coord / world_span).clamp(0.0, 1.0);
            let v_cross = cross_coord / half.max(1.0);
            let mut h = -92.0 + 480.0 * u_ocean - 24.0 * v_cross * v_cross;
            let mut g_ocean = (480.0 / world_span) * sign_dir;
            let g_cross = -48.0 * v_cross / half.max(1.0);

            let shelf_width = half * 0.44;
            let t = (coord / shelf_width).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let ds = 6.0 * t * (1.0 - t) / shelf_width;
            h -= 110.0 * (1.0 - s);
            g_ocean += 110.0 * ds * sign_dir;

            match edge {
                CoastEdge::West | CoastEdge::East => (h, g_ocean, g_cross),
                CoastEdge::North | CoastEdge::South => (h, g_cross, g_ocean),
            }
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn soft_cap(x: f32, cap: f32) -> f32 {
    if x <= 0.0 { 0.0 } else { cap * x / (x + cap) }
}

fn outcrop_noise_2d(x: f64, z: f64) -> f32 {
    let n1 = value_noise_2d(x / 22.0, z / 22.0, 0x3C6E_F372);
    let n2 = value_noise_2d(x / 9.0, z / 9.0, 0xBB67_AE85);
    n1 * 0.65 + n2 * 0.35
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
