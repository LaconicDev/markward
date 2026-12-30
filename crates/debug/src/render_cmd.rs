use std::fs;
use std::time::Instant;

use image::imageops::FilterType;
use markward_core::{ChunkCoord, ColumnCoord, LodChunkCoord, WorldPos};
use markward_render::{CameraFrame, ChunkNeighborhood, MeshedChunk, OffscreenRenderer, mesh_chunk};
use markward_sim::{
    CAPTURE_SCREENSHOT_FILE, ChunkMap, DEFAULT_LOAD_RADIUS, MAX_LOAD_RADIUS, MIN_LOAD_RADIUS,
};
use markward_worldgen::DEFAULT_SUBSURFACE_MARGIN_VOXELS;
use rayon::prelude::*;

use crate::cli::RenderArgs;
use crate::{LoadedWorld, default_out_path};

const DEFAULT_COMPACT_WIDTH: u32 = 640;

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

    if args.compare {
        let capture_dir = loaded
            .capture_dir
            .as_ref()
            .ok_or_else(|| "--compare requires --from-capture <path>".to_owned())?;
        let before_path = capture_dir.join(CAPTURE_SCREENSHOT_FILE);
        let after_rgba = offscreen
            .render_to_rgba(&camera, args.crosshair)
            .map_err(|err| format!("offscreen render failed: {err}"))?;
        let before_img = image::open(&before_path)
            .map_err(|err| format!("failed to open {}: {err}", before_path.display()))?
            .to_rgba8();
        let before_resized = if before_img.dimensions() == (pose.width, pose.height) {
            before_img
        } else {
            image::imageops::resize(&before_img, pose.width, pose.height, FilterType::Triangle)
        };
        let before_rgba = before_resized.as_raw();

        let (changed_pixels, total_pixels, mean_abs_diff) =
            compute_rgba_diff(before_rgba, &after_rgba);
        let changed_pct = if total_pixels > 0 {
            (changed_pixels as f64) * 100.0 / (total_pixels as f64)
        } else {
            0.0
        };

        let divider_w = 2_u32;
        let out_w = pose.width * 2 + divider_w;
        let out_h = pose.height;
        let mut out_rgba = vec![0u8; (out_w * out_h * 4) as usize];
        for y in 0..out_h as usize {
            let src_row_start = y * (pose.width as usize) * 4;
            let src_row_len = (pose.width as usize) * 4;
            let dst_row_start = y * (out_w as usize) * 4;
            out_rgba[dst_row_start..dst_row_start + src_row_len]
                .copy_from_slice(&before_rgba[src_row_start..src_row_start + src_row_len]);

            let div_start = dst_row_start + src_row_len;
            for dx in 0..divider_w as usize {
                let p = div_start + dx * 4;
                out_rgba[p..p + 4].copy_from_slice(&[48, 48, 48, 255]);
            }

            let right_start = div_start + (divider_w as usize) * 4;
            out_rgba[right_start..right_start + src_row_len]
                .copy_from_slice(&after_rgba[src_row_start..src_row_start + src_row_len]);
        }

        let out_path = args
            .out
            .clone()
            .unwrap_or_else(|| default_out_path("compare.png"));
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create output directory: {err}"))?;
        }
        image::save_buffer(&out_path, &out_rgba, out_w, out_h, image::ColorType::Rgba8)
            .map_err(|err| format!("failed to save compare PNG {}: {err}", out_path.display()))?;

        print_render_summary(&pose, col_count, &meshed_chunks, &offscreen, started);
        println!("compare_before:   {}", before_path.display());
        println!(
            "diff_pixels:      {changed_pixels}/{total_pixels} ({changed_pct:.2}%), mean_abs_diff={mean_abs_diff:.2}"
        );
        println!("saved_png:        {}", out_path.display());
    } else {
        let out_path = args
            .out
            .clone()
            .unwrap_or_else(|| default_out_path("render.png"));
        offscreen
            .render_to_png(&camera, &out_path, args.crosshair)
            .map_err(|err| format!("offscreen render failed: {err}"))?;

        print_render_summary(&pose, col_count, &meshed_chunks, &offscreen, started);
        println!("saved_png:        {}", out_path.display());
    }

    Ok(())
}

fn print_render_summary(
    pose: &RenderPose,
    col_count: usize,
    meshed_chunks: &[MeshedChunk],
    offscreen: &OffscreenRenderer,
    started: Instant,
) {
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
}

fn compute_rgba_diff(a: &[u8], b: &[u8]) -> (usize, usize, f64) {
    let pixel_count = (a.len().min(b.len())) / 4;
    let mut changed = 0usize;
    let mut total_abs = 0u64;
    for i in 0..pixel_count {
        let o = i * 4;
        let dr = a[o].abs_diff(b[o]);
        let dg = a[o + 1].abs_diff(b[o + 1]);
        let db = a[o + 2].abs_diff(b[o + 2]);
        total_abs += u64::from(dr) + u64::from(dg) + u64::from(db);
        if dr.max(dg).max(db) > 4 {
            changed += 1;
        }
    }
    let mean_abs = if pixel_count > 0 {
        (total_abs as f64) / ((pixel_count * 3) as f64)
    } else {
        0.0
    };
    (changed, pixel_count, mean_abs)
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
    let (width, height) = resolve_dimensions(default_size, args.width, args.height, args.full_res);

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

fn resolve_dimensions(
    default_size: [u32; 2],
    req_w: Option<u32>,
    req_h: Option<u32>,
    full_res: bool,
) -> (u32, u32) {
    let base_w = default_size[0].max(64);
    let base_h = default_size[1].max(64);
    match (req_w, req_h) {
        (Some(w), Some(h)) => (w.max(64), h.max(64)),
        (Some(w), None) => {
            let w = w.max(64);
            let h = ((f64::from(w) * f64::from(base_h) / f64::from(base_w)).round() as u32).max(64);
            (w, h)
        }
        (None, Some(h)) => {
            let h = h.max(64);
            let w = ((f64::from(h) * f64::from(base_w) / f64::from(base_h)).round() as u32).max(64);
            (w, h)
        }
        (None, None) => {
            if full_res || base_w <= DEFAULT_COMPACT_WIDTH {
                (base_w, base_h)
            } else {
                let w = DEFAULT_COMPACT_WIDTH;
                let h =
                    ((f64::from(w) * f64::from(base_h) / f64::from(base_w)).round() as u32).max(64);
                (w, h)
            }
        }
    }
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
                coord: LodChunkCoord::from_lod0(coord),
                generation: 1,
                data,
            }
        })
        .collect();

    (columns.len(), meshed)
}
