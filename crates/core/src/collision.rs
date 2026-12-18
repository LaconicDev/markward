use glam::DVec3;

use crate::coords::{VOXEL_SIZE_METERS, VoxelCoord, WorldPos};

pub const COLLISION_SKIN_EPSILON: f64 = 1e-5;
const OVERLAP_TOLERANCE: f64 = 1e-4;
const STEP_UP_MARGIN: f64 = 0.005;
const STEP_IMPROVEMENT_EPSILON: f64 = 1e-8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    pub const fn new(min: DVec3, max: DVec3) -> Self {
        Self { min, max }
    }

    pub fn from_feet(feet: WorldPos, half_width: f64, height: f64) -> Self {
        Self {
            min: DVec3::new(feet.0.x - half_width, feet.0.y, feet.0.z - half_width),
            max: DVec3::new(
                feet.0.x + half_width,
                feet.0.y + height,
                feet.0.z + half_width,
            ),
        }
    }

    pub fn for_voxel(coord: VoxelCoord) -> Self {
        let min = coord.to_world_min().0;
        Self {
            min,
            max: min + DVec3::splat(VOXEL_SIZE_METERS),
        }
    }

    pub fn translated(self, delta: DVec3) -> Self {
        Self {
            min: self.min + delta,
            max: self.max + delta,
        }
    }

    pub fn intersects(self, other: Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }

    pub fn feet_position(self) -> WorldPos {
        WorldPos::new(
            f64::midpoint(self.min.x, self.max.x),
            self.min.y,
            f64::midpoint(self.min.z, self.max.z),
        )
    }
}

pub trait VoxelCollider {
    fn is_voxel_solid(&self, coord: VoxelCoord) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    const fn unit_vec(self, value: f64) -> DVec3 {
        match self {
            Self::X => DVec3::new(value, 0.0, 0.0),
            Self::Y => DVec3::new(0.0, value, 0.0),
            Self::Z => DVec3::new(0.0, 0.0, value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerticalHit {
    None,
    Floor,
    Ceiling,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepAxisResult {
    pub moved: f64,
    pub hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveSlideResult {
    pub aabb: Aabb,
    pub delta: DVec3,
    pub hit_x: bool,
    pub hit_z: bool,
    pub vertical_hit: VerticalHit,
    pub stepped_up: f64,
}

pub fn sweep_axis(
    aabb: Aabb,
    axis: Axis,
    delta: f64,
    collider: &impl VoxelCollider,
) -> SweepAxisResult {
    if delta == 0.0 {
        return SweepAxisResult {
            moved: 0.0,
            hit: false,
        };
    }

    let (qmin, qmax) = query_bounds(aabb, axis, delta);
    let min_v = (qmin / VOXEL_SIZE_METERS).floor().as_ivec3();
    let max_v = (qmax / VOXEL_SIZE_METERS).floor().as_ivec3();

    let axis_idx = axis.index();
    let mut best_delta = delta;
    let mut hit = false;

    for vy in min_v.y..=max_v.y {
        for vz in min_v.z..=max_v.z {
            for vx in min_v.x..=max_v.x {
                let coord = VoxelCoord::new(vx, vy, vz);
                if !collider.is_voxel_solid(coord) {
                    continue;
                }

                let axis_coord = coord.0[axis_idx];
                let voxel_min = f64::from(axis_coord) * VOXEL_SIZE_METERS;
                let voxel_max = voxel_min + VOXEL_SIZE_METERS;

                if delta > 0.0 {
                    let aabb_max = aabb.max[axis_idx];
                    if voxel_min >= aabb_max - OVERLAP_TOLERANCE {
                        let candidate = (voxel_min - aabb_max - COLLISION_SKIN_EPSILON).max(0.0);
                        if candidate < best_delta {
                            best_delta = candidate;
                        }
                        hit = true;
                    }
                } else {
                    let aabb_min = aabb.min[axis_idx];
                    if voxel_max <= aabb_min + OVERLAP_TOLERANCE {
                        let candidate = (voxel_max - aabb_min + COLLISION_SKIN_EPSILON).min(0.0);
                        if candidate > best_delta {
                            best_delta = candidate;
                        }
                        hit = true;
                    }
                }
            }
        }
    }

    SweepAxisResult {
        moved: best_delta,
        hit,
    }
}

pub fn move_and_slide(
    aabb: Aabb,
    delta: DVec3,
    grounded: bool,
    step_height: f64,
    collider: &impl VoxelCollider,
) -> MoveSlideResult {
    let (norm_aabb, norm_dx, norm_dz, norm_hit_x, norm_hit_z) =
        sweep_horizontal(aabb, delta.x, delta.z, collider);

    if grounded
        && step_height > 0.0
        && delta.y <= 0.0
        && (norm_hit_x || norm_hit_z)
        && let Some(stepped) = try_step_up(
            aabb,
            delta.x,
            delta.z,
            step_height,
            norm_dx * norm_dx + norm_dz * norm_dz,
            collider,
        )
    {
        return stepped;
    }

    let vy = sweep_axis(norm_aabb, Axis::Y, delta.y, collider);
    let final_aabb = norm_aabb.translated(DVec3::new(0.0, vy.moved, 0.0));
    let vertical_hit = if !vy.hit {
        VerticalHit::None
    } else if delta.y < 0.0 {
        VerticalHit::Floor
    } else {
        VerticalHit::Ceiling
    };

    MoveSlideResult {
        aabb: final_aabb,
        delta: DVec3::new(norm_dx, vy.moved, norm_dz),
        hit_x: norm_hit_x,
        hit_z: norm_hit_z,
        vertical_hit,
        stepped_up: 0.0,
    }
}

fn query_bounds(aabb: Aabb, axis: Axis, delta: f64) -> (DVec3, DVec3) {
    let mid = (aabb.min + aabb.max) * 0.5;
    let mut qmin = (aabb.min + DVec3::splat(COLLISION_SKIN_EPSILON)).min(mid);
    let mut qmax = (aabb.max - DVec3::splat(COLLISION_SKIN_EPSILON)).max(mid);

    let idx = axis.index();
    if delta > 0.0 {
        qmin[idx] = aabb.max[idx] - OVERLAP_TOLERANCE;
        qmax[idx] = aabb.max[idx] + delta + COLLISION_SKIN_EPSILON;
    } else {
        qmin[idx] = aabb.min[idx] + delta - COLLISION_SKIN_EPSILON;
        qmax[idx] = aabb.min[idx] + OVERLAP_TOLERANCE;
    }

    (qmin, qmax)
}

fn sweep_horizontal(
    aabb: Aabb,
    dx: f64,
    dz: f64,
    collider: &impl VoxelCollider,
) -> (Aabb, f64, f64, bool, bool) {
    let (aabb_xz, mx_first, mz_first, hit_x_first, hit_z_first) =
        sweep_xz_order(aabb, dx, dz, true, collider);

    if dx != 0.0 && dz != 0.0 && (hit_x_first || hit_z_first) {
        let (aabb_zx, mx_second, mz_second, hit_x_second, hit_z_second) =
            sweep_xz_order(aabb, dx, dz, false, collider);
        let dist_first = mx_first * mx_first + mz_first * mz_first;
        let dist_second = mx_second * mx_second + mz_second * mz_second;
        if dist_second > dist_first {
            return (aabb_zx, mx_second, mz_second, hit_x_second, hit_z_second);
        }
    }

    (aabb_xz, mx_first, mz_first, hit_x_first, hit_z_first)
}

fn sweep_xz_order(
    aabb: Aabb,
    dx: f64,
    dz: f64,
    x_first: bool,
    collider: &impl VoxelCollider,
) -> (Aabb, f64, f64, bool, bool) {
    if x_first {
        let sx = sweep_axis(aabb, Axis::X, dx, collider);
        let mid = aabb.translated(Axis::X.unit_vec(sx.moved));
        let sz = sweep_axis(mid, Axis::Z, dz, collider);
        let end = mid.translated(Axis::Z.unit_vec(sz.moved));
        (end, sx.moved, sz.moved, sx.hit, sz.hit)
    } else {
        let sz = sweep_axis(aabb, Axis::Z, dz, collider);
        let mid = aabb.translated(Axis::Z.unit_vec(sz.moved));
        let sx = sweep_axis(mid, Axis::X, dx, collider);
        let end = mid.translated(Axis::X.unit_vec(sx.moved));
        (end, sx.moved, sz.moved, sx.hit, sz.hit)
    }
}

fn try_step_up(
    aabb: Aabb,
    dx: f64,
    dz: f64,
    step_height: f64,
    norm_dist_sq: f64,
    collider: &impl VoxelCollider,
) -> Option<MoveSlideResult> {
    let up = sweep_axis(aabb, Axis::Y, step_height + STEP_UP_MARGIN, collider);
    if up.moved <= COLLISION_SKIN_EPSILON {
        return None;
    }

    let raised = aabb.translated(DVec3::new(0.0, up.moved, 0.0));
    let (step_aabb_xz, step_dx, step_dz, step_hit_x, step_hit_z) =
        sweep_horizontal(raised, dx, dz, collider);
    let step_dist_sq = step_dx * step_dx + step_dz * step_dz;
    if step_dist_sq <= norm_dist_sq + STEP_IMPROVEMENT_EPSILON {
        return None;
    }

    let down = sweep_axis(
        step_aabb_xz,
        Axis::Y,
        -(up.moved + STEP_UP_MARGIN),
        collider,
    );
    let net_up = up.moved + down.moved;
    if !down.hit || net_up <= COLLISION_SKIN_EPSILON || net_up > step_height + STEP_UP_MARGIN {
        return None;
    }

    Some(MoveSlideResult {
        aabb: step_aabb_xz.translated(DVec3::new(0.0, down.moved, 0.0)),
        delta: DVec3::new(step_dx, net_up, step_dz),
        hit_x: step_hit_x,
        hit_z: step_hit_z,
        vertical_hit: VerticalHit::Floor,
        stepped_up: net_up,
    })
}
