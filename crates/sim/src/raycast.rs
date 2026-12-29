use glam::DVec3;
use markward_core::{VOXEL_SIZE_METERS, VoxelCoord, VoxelRegistry, WorldPos};
use serde::{Deserialize, Serialize};

use crate::chunk_map::ChunkMap;

pub const DEFAULT_RAYCAST_MAX_DISTANCE: f64 = 256.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaycastHit {
    pub voxel: [i32; 3],
    pub world_pos: [f64; 3],
    pub face_normal: [i32; 3],
    pub distance_m: f64,
    pub voxel_id: u16,
    pub material_name: String,
    pub has_fluid: bool,
    pub first_fluid_voxel: Option<[i32; 3]>,
}

pub fn raycast_voxels(
    origin: WorldPos,
    direction: DVec3,
    max_distance_m: f64,
    chunks: &ChunkMap,
    registry: &VoxelRegistry,
) -> Option<RaycastHit> {
    if max_distance_m <= 0.0 || direction.length_squared() <= 1e-12 {
        return None;
    }

    let dir = direction.normalize();
    let p = origin.0 / VOXEL_SIZE_METERS;
    let mut vx = p.x.floor() as i32;
    let mut vy = p.y.floor() as i32;
    let mut vz = p.z.floor() as i32;

    let mut first_fluid: Option<[i32; 3]> = None;
    let start_coord = VoxelCoord::new(vx, vy, vz);
    let start_has_fluid = chunks.has_fluid(start_coord);
    if start_has_fluid {
        first_fluid = Some([vx, vy, vz]);
    }
    let start_id = chunks.get_voxel(start_coord);
    if registry.is_solid(start_id) {
        let material_name = registry.get(start_id).name.clone();
        return Some(RaycastHit {
            voxel: [vx, vy, vz],
            world_pos: origin.0.to_array(),
            face_normal: [0, 0, 0],
            distance_m: 0.0,
            voxel_id: start_id.0,
            material_name,
            has_fluid: start_has_fluid,
            first_fluid_voxel: first_fluid,
        });
    }

    let (step_x, mut t_max_x, t_delta_x) = init_axis(origin.0.x, dir.x, vx);
    let (step_y, mut t_max_y, t_delta_y) = init_axis(origin.0.y, dir.y, vy);
    let (step_z, mut t_max_z, t_delta_z) = init_axis(origin.0.z, dir.z, vz);

    loop {
        let (t, face_normal) = if t_max_x <= t_max_y && t_max_x <= t_max_z {
            let t = t_max_x;
            vx += step_x;
            t_max_x += t_delta_x;
            (t, [-step_x, 0, 0])
        } else if t_max_y <= t_max_z {
            let t = t_max_y;
            vy += step_y;
            t_max_y += t_delta_y;
            (t, [0, -step_y, 0])
        } else {
            let t = t_max_z;
            vz += step_z;
            t_max_z += t_delta_z;
            (t, [0, 0, -step_z])
        };

        if t > max_distance_m {
            return None;
        }

        let coord = VoxelCoord::new(vx, vy, vz);
        let has_fluid = chunks.has_fluid(coord);
        if first_fluid.is_none() && has_fluid {
            first_fluid = Some([vx, vy, vz]);
        }

        let id = chunks.get_voxel(coord);
        if registry.is_solid(id) {
            let material_name = registry.get(id).name.clone();
            return Some(RaycastHit {
                voxel: [vx, vy, vz],
                world_pos: (origin.0 + dir * t).to_array(),
                face_normal,
                distance_m: t,
                voxel_id: id.0,
                material_name,
                has_fluid,
                first_fluid_voxel: first_fluid,
            });
        }
    }
}

fn init_axis(origin: f64, dir: f64, voxel: i32) -> (i32, f64, f64) {
    if dir > 0.0 {
        let next_boundary = (f64::from(voxel) + 1.0) * VOXEL_SIZE_METERS;
        (1, (next_boundary - origin) / dir, VOXEL_SIZE_METERS / dir)
    } else if dir < 0.0 {
        let next_boundary = f64::from(voxel) * VOXEL_SIZE_METERS;
        (-1, (next_boundary - origin) / dir, VOXEL_SIZE_METERS / -dir)
    } else {
        (0, f64::INFINITY, f64::INFINITY)
    }
}
