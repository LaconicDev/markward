use std::time::Instant;

use markward_core::{ChunkCoord, ColumnCoord, WorldPos};
use markward_render::{CameraFrame, ChunkNeighborhood, MeshedChunk, OffscreenRenderer, mesh_chunk};
use markward_sim::{ChunkMap, DEFAULT_LOAD_RADIUS, MAX_LOAD_RADIUS, MIN_LOAD_RADIUS};
use markward_worldgen::DEFAULT_SUBSURFACE_MARGIN_VOXELS;
use rayon::prelude::*;

use crate::cli::RenderArgs;
use crate::{LoadedWorld, default_out_path};

struct RenderPose {
    position: WorldPos,
    yaw: f32,
    pitch: f32,
    fov_y_radians: f32,
    radius: i32,
    width: u32,
    height: u32,
}

pub fn run(args: &RenderArgs) -> Result<(), String> {
    let started = Instant::now();
    let loaded = LoadedWorld::load(&args.source)?;
    let pose = resolve_render_pose(&loaded, args)?;

    let (col_count, meshed_chunks) = generate_and_mesh(&loaded, pose.position, pose.radius);

    let mut offscreen = pollster::block_on(OffscreenRenderer::new_headless(
        pose.width,
        pose.height,
        &loaded.textures_dir,
        &loaded.texture_names,
    ))
    .map_err(|err| format!("failed to initialize headless wgpu renderer: {err}"))?;

    for meshed in &meshed_chunks {
        offscreen.upload_meshed_chunk(meshed);
    }

    let camera = CameraFrame {
        position: pose.position,
        yaw: pose.yaw,
        pitch: pose.pitch,
        fov_y_radians: pose.fov_y_radians,
        near_plane: 0.05,
    };
    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| default_out_path("render.png"));
    offscreen
        .render_to_png(&camera, &out_path, args.crosshair)
        .map_err(|err| format!("offscreen render failed: {err}"))?;

    println!("=== Offscreen Render ===");
    println!(
        "pose=({:.2}, {:.2}, {:.2}), yaw={:.2} deg, pitch={:.2} deg, fov={:.1} deg, radius={} chunks",
        pose.position.0.x,
        pose.position.0.y,
        pose.position.0.z,
        pose.yaw.to_degrees(),
        pose.pitch.to_degrees(),
        pose.fov_y_radians.to_degrees(),
        pose.radius
    );
    println!(
        "cols={}, chunks={}, gpu_chunks={}, res={}x{}, elapsed={:.2?}",
        col_count,
        meshed_chunks.len(),
        offscreen.loaded_chunk_count(),
        pose.width,
        pose.height,
        started.elapsed()
    );
    println!("saved_png:        {}", out_path.display());

    Ok(())
}

fn resolve_render_pose(loaded: &LoadedWorld, args: &RenderArgs) -> Result<RenderPose, String> {
    let (eye_pos, yaw, pitch, fov_y_radians, default_radius, default_size) =
        if let Some(cap) = loaded.capture.as_ref() {
            (
                WorldPos::new(cap.player_eye[0], cap.player_eye[1], cap.player_eye[2]),
                cap.yaw,
                cap.pitch,
                cap.fov_y_radians,
                cap.load_radius,
                cap.window_size,
            )
        } else if let Some(pos) = args.pos {
            (
                WorldPos::new(pos[0], pos[1], pos[2]),
                0.0_f32,
                0.0_f32,
                70.0_f32.to_radians(),
                DEFAULT_LOAD_RADIUS,
                [1280, 720],
            )
        } else {
            return Err("render requires --from-capture <path> or --pos <x,y,z>".to_owned());
        };

    let position = args
        .pos
        .map_or(eye_pos, |p| WorldPos::new(p[0], p[1], p[2]));
    let (final_yaw, final_pitch) = if let Some([y_deg, p_deg]) = args.look_deg {
        (y_deg.to_radians(), p_deg.to_radians())
    } else {
        (yaw, pitch)
    };
    let fov_y_radians = args.fov_deg.map_or(fov_y_radians, f32::to_radians);
    let radius = args
        .radius
        .unwrap_or(default_radius)
        .clamp(MIN_LOAD_RADIUS, MAX_LOAD_RADIUS);
    let width = args.width.unwrap_or(default_size[0]).max(64);
    let height = args.height.unwrap_or(default_size[1]).max(64);

    Ok(RenderPose {
        position,
        yaw: final_yaw,
        pitch: final_pitch,
        fov_y_radians,
        radius,
        width,
        height,
    })
}

fn generate_and_mesh(
    loaded: &LoadedWorld,
    position: WorldPos,
    radius: i32,
) -> (usize, Vec<MeshedChunk>) {
    let center_col = position.to_chunk_coord().to_column();
    let mut columns = Vec::new();
    let r2 = radius * radius;
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dz * dz <= r2 {
                let col = ColumnCoord::new(center_col.0.x + dx, center_col.0.y + dz);
                if loaded.generator.contains_column(col) {
                    columns.push(col);
                }
            }
        }
    }

    let generated: Vec<(ChunkCoord, markward_core::Chunk)> = columns
        .par_iter()
        .flat_map_iter(|&col| {
            loaded.generator.generate_column(
                col,
                &loaded.materials,
                DEFAULT_SUBSURFACE_MARGIN_VOXELS,
            )
        })
        .collect();

    let mut chunk_map = ChunkMap::new();
    for (coord, chunk) in generated {
        chunk_map.insert_chunk_bulk(coord, chunk);
    }

    let coords: Vec<ChunkCoord> = chunk_map.chunk_coords().collect();
    let meshed = coords
        .par_iter()
        .map(|&coord| {
            let neighborhood = ChunkNeighborhood::new(chunk_map.snapshot_neighborhood(coord));
            let data = mesh_chunk(&neighborhood, &loaded.registry);
            MeshedChunk {
                coord,
                generation: 1,
                data,
            }
        })
        .collect();

    (columns.len(), meshed)
}
