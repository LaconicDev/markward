use markward_core::{
    CHUNK_SIZE, CHUNK_SIZE_I32, COLLISION_SKIN_EPSILON, Chunk, ChunkCoord, LocalVoxelCoord,
    VOXEL_SIZE_METERS, VoxelId, WorldPos,
};

use crate::chunk_map::ChunkMap;

const MIN_CHUNK_XZ: i32 = -4;
const MAX_CHUNK_XZ: i32 = 3;
const MIN_CHUNK_Y: i32 = -1;
const MAX_CHUNK_Y: i32 = 1;
const BASE_VOXEL_Y: i32 = -4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LandscapePalette {
    pub grass: VoxelId,
    pub dirt: VoxelId,
    pub stone: VoxelId,
    pub sand: VoxelId,
    pub stone_brick: VoxelId,
    pub cobblestone: VoxelId,
    pub wood_planks: VoxelId,
}

#[derive(Debug)]
pub struct ManualLandscape {
    pub chunks: ChunkMap,
    pub spawn_position: WorldPos,
    pub spawn_yaw: f32,
    pub spawn_pitch: f32,
}

pub fn build_manual_landscape(palette: LandscapePalette) -> ManualLandscape {
    let mut chunks = ChunkMap::new();

    for cz in MIN_CHUNK_XZ..=MAX_CHUNK_XZ {
        for cx in MIN_CHUNK_XZ..=MAX_CHUNK_XZ {
            for cy in MIN_CHUNK_Y..=MAX_CHUNK_Y {
                let coord = ChunkCoord::new(cx, cy, cz);
                if let Some(chunk) = build_landscape_chunk(coord, palette) {
                    chunks.insert_chunk_bulk(coord, chunk);
                }
            }
        }
    }

    crate::castle::build_playtest_castle(&mut chunks, palette);
    chunks.compact_all();
    chunks.mark_all_dirty();

    let spawn_x = 3.0;
    let spawn_z = 11.0;
    let spawn_y = find_spawn_y(spawn_x, spawn_z);

    ManualLandscape {
        chunks,
        spawn_position: WorldPos::new(spawn_x, spawn_y, spawn_z),
        spawn_yaw: 0.0,
        spawn_pitch: 5.0_f32.to_radians(),
    }
}

fn find_spawn_y(x: f64, z: f64) -> f64 {
    let min_vx = ((x - 0.35) / VOXEL_SIZE_METERS).floor() as i32;
    let max_vx = ((x + 0.35) / VOXEL_SIZE_METERS).floor() as i32;
    let min_vz = ((z - 0.35) / VOXEL_SIZE_METERS).floor() as i32;
    let max_vz = ((z + 0.35) / VOXEL_SIZE_METERS).floor() as i32;

    let mut max_top_y = i32::MIN;
    for vz in min_vz..=max_vz {
        for vx in min_vx..=max_vx {
            max_top_y = max_top_y.max(sample_height(vx, vz));
        }
    }

    f64::from(max_top_y + 1) * VOXEL_SIZE_METERS + COLLISION_SKIN_EPSILON
}

fn build_landscape_chunk(coord: ChunkCoord, palette: LandscapePalette) -> Option<Chunk> {
    let mut chunk = Chunk::new_empty();
    let mut has_voxels = false;
    let chunk_y_min = coord.0.y * CHUNK_SIZE_I32;
    let chunk_x_min = coord.0.x * CHUNK_SIZE_I32;
    let chunk_z_min = coord.0.z * CHUNK_SIZE_I32;

    for lz in 0..CHUNK_SIZE {
        let vz = chunk_z_min + lz as i32;
        for lx in 0..CHUNK_SIZE {
            let vx = chunk_x_min + lx as i32;
            let top_y = sample_height(vx, vz);
            let steepness = sample_steepness(vx, vz);
            let min_vy = BASE_VOXEL_Y.max(chunk_y_min);
            let max_vy = top_y.min(chunk_y_min + CHUNK_SIZE_I32 - 1);
            if min_vy > max_vy {
                continue;
            }
            has_voxels = true;
            for vy in min_vy..=max_vy {
                let ly = (vy - chunk_y_min) as u8;
                let id = classify_voxel(vy, top_y, steepness, palette);
                chunk.set_voxel(LocalVoxelCoord::new_unchecked(lx as u8, ly, lz as u8), id);
            }
        }
    }

    if !has_voxels {
        return None;
    }
    chunk.compact();
    Some(chunk)
}

fn classify_voxel(vy: i32, top_y: i32, steepness: i32, palette: LandscapePalette) -> VoxelId {
    let is_rocky = steepness >= 3 || top_y >= 35;
    if vy == top_y {
        if top_y <= 1 {
            palette.sand
        } else if is_rocky {
            palette.stone
        } else {
            palette.grass
        }
    } else if vy + 2 >= top_y {
        if top_y <= 1 {
            palette.sand
        } else if is_rocky {
            palette.stone
        } else {
            palette.dirt
        }
    } else {
        palette.stone
    }
}

fn sample_steepness(vx: i32, vz: i32) -> i32 {
    let dx = (sample_height(vx + 1, vz) - sample_height(vx - 1, vz)).abs();
    let dz = (sample_height(vx, vz + 1) - sample_height(vx, vz - 1)).abs();
    dx.max(dz)
}

fn sample_height(vx: i32, vz: i32) -> i32 {
    if let Some(east_h) = sample_east_cliff_and_steps(vx, vz) {
        return east_h;
    }

    let x = f64::from(vx) * 0.5;
    let z = f64::from(vz) * 0.5;

    let mut h = 3.5;

    let w_west = smoothstep(-8.0, -24.0, x);
    let west_hills =
        10.0 + 5.0 * (x * 0.11).sin() * (z * 0.10).cos() + 3.0 * ((x + z) * 0.08).sin();
    h += w_west * west_hills;

    let w_se = smoothstep(4.0, 20.0, x) * smoothstep(18.0, 32.0, z);
    let se_hills = 8.0 + 4.0 * (x * 0.12).cos() * (z * 0.12).sin();
    h += w_se * se_hills;

    let d_basin = ((x + 10.0).powi(2) + (z - 20.0).powi(2)).sqrt();
    let basin_dip = 6.0 * (1.0 - smoothstep(4.0, 14.0, d_basin));
    h -= basin_dip;

    let w_ridge = smoothstep(-14.0, -28.0, z);
    let ridge_h = 36.0 + 4.0 * (x * 0.09).cos() + 2.5 * (z * 0.15).sin();
    h = lerp(h, ridge_h, w_ridge);

    if (-6.0..=12.0).contains(&x) && (-30.0..=-22.0).contains(&z) {
        h = 33.0;
    }

    (h.round() as i32).max(BASE_VOXEL_Y + 1)
}

fn sample_east_cliff_and_steps(vx: i32, vz: i32) -> Option<i32> {
    if vx < 28 {
        return None;
    }

    if (8..=20).contains(&vz) {
        let ramp = 4 + (vx - 28) / 2;
        return Some(ramp.min(25));
    }

    if (24..=32).contains(&vz) {
        let stair = 4 + (vx - 28);
        return Some(stair.min(25));
    }

    if (-30..=4).contains(&vz) {
        if vx >= 36 {
            return Some(25);
        }
        if vx >= 34 {
            return Some(10);
        }
    }

    None
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
