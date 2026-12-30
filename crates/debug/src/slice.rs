use std::collections::HashMap;
use std::fs;

use markward_core::{
    CHUNK_SIZE_I32, Chunk, ChunkCoord, LocalVoxelCoord, VOXEL_SIZE_METERS, VOXEL_SIZE_METERS_F32,
    VoxelId, WorldPos,
};
use markward_worldgen::ChunkGenMode;

use crate::cli::{OutputFormat, SliceArgs, SliceAxis};
use crate::palette::{draw_cross_marker, material_ascii, material_color, set_pixel};
use crate::{LoadedWorld, default_out_path};

struct SliceColumn {
    x: f64,
    z: f64,
    bedrock_y: f32,
    uncarved_y: f32,
    carved_y: f32,
    groundwater_y: f32,
    water_y: Option<f32>,
}

struct SliceGrid {
    center_x: f64,
    center_z: f64,
    dir_x: f64,
    dir_z: f64,
    half_len: f64,
    step_m: f64,
    min_vy: i32,
    max_vy: i32,
    columns: Vec<SliceColumn>,
    chunk_cache: HashMap<ChunkCoord, Option<Chunk>>,
}

pub fn run(args: &SliceArgs) -> Result<(), String> {
    let loaded = LoadedWorld::load(&args.source)?;
    let (center_x, center_z, source_label) = loaded.resolve_xz(args.x, args.z, args.target)?;
    let (dir_x, dir_z, axis_label) = resolve_axis_dir(&loaded, args.axis, args.yaw_deg);
    let grid = build_slice_grid_params(
        &loaded,
        center_x,
        center_z,
        dir_x,
        dir_z,
        args.length,
        args.y_min,
        args.y_max,
    )?;

    println!("=== Vertical Slice [{axis_label}] ===");
    println!(
        "center=({center_x:.1}, {center_z:.1}) [{source_label}], dir=({dir_x:.3}, {dir_z:.3}), cols={}, vy=[{}..={}] ({:.1}..{:.1}m)",
        grid.columns.len(),
        grid.min_vy,
        grid.max_vy,
        grid.min_vy as f32 * VOXEL_SIZE_METERS_F32,
        grid.max_vy as f32 * VOXEL_SIZE_METERS_F32,
    );

    if matches!(args.format, OutputFormat::Ascii | OutputFormat::Both) {
        print_ascii_slice(&loaded, &grid, 96, 36);
    }

    if matches!(args.format, OutputFormat::Png | OutputFormat::Both) {
        write_slice_png(&loaded, args, &grid)?;
    }

    Ok(())
}

pub(crate) fn print_compact_ascii_slice(
    loaded: &LoadedWorld,
    center: [f64; 2],
    axis: SliceAxis,
    yaw_deg: Option<f32>,
    length: f64,
    max_cols: usize,
    max_rows: usize,
) -> Result<(), String> {
    let (dir_x, dir_z, axis_label) = resolve_axis_dir(loaded, axis, yaw_deg);
    let grid = build_slice_grid_params(
        loaded, center[0], center[1], dir_x, dir_z, length, None, None,
    )?;
    println!(
        "slice [{axis_label}] len={length:.0}m dir=({dir_x:.2},{dir_z:.2}) vy=[{}..={}] ({:.1}..{:.1}m):",
        grid.min_vy,
        grid.max_vy,
        grid.min_vy as f32 * VOXEL_SIZE_METERS_F32,
        grid.max_vy as f32 * VOXEL_SIZE_METERS_F32,
    );
    print_ascii_slice(loaded, &grid, max_cols, max_rows);
    Ok(())
}

fn resolve_axis_dir(
    loaded: &LoadedWorld,
    axis: SliceAxis,
    yaw_deg: Option<f32>,
) -> (f64, f64, &'static str) {
    let resolved_axis = match axis {
        SliceAxis::Auto => {
            if loaded.capture.is_some() {
                SliceAxis::Ray
            } else {
                SliceAxis::X
            }
        }
        other => other,
    };

    match resolved_axis {
        SliceAxis::X => (1.0_f64, 0.0_f64, "X"),
        SliceAxis::Z => (0.0_f64, 1.0_f64, "Z"),
        SliceAxis::Ray | SliceAxis::Auto => {
            let yaw = yaw_deg.map_or_else(
                || loaded.capture.as_ref().map_or(0.0, |c| c.yaw),
                f32::to_radians,
            );
            (f64::from(yaw.sin()), f64::from(-yaw.cos()), "Ray")
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_slice_grid_params(
    loaded: &LoadedWorld,
    center_x: f64,
    center_z: f64,
    dir_x: f64,
    dir_z: f64,
    length: f64,
    y_min: Option<f32>,
    y_max: Option<f32>,
) -> Result<SliceGrid, String> {
    let world_gen = &loaded.generator;
    let half_len = (length.max(4.0)) * 0.5;
    let step_m = VOXEL_SIZE_METERS;
    let num_cols = ((length.max(4.0) / step_m).round() as usize).max(8);

    let mut columns = Vec::with_capacity(num_cols);
    let mut min_terrain_y = f32::INFINITY;
    let mut max_terrain_y = f32::NEG_INFINITY;

    for i in 0..num_cols {
        let s = -half_len + (i as f64 + 0.5) * step_m;
        let wx = center_x + dir_x * s;
        let wz = center_z + dir_z * s;
        if !world_gen.config().contains_world_xz(wx, wz) {
            continue;
        }
        let terrain = world_gen.sample_terrain(wx, wz);
        let gw = world_gen.sample_groundwater_y(wx, wz);
        let water_y = if terrain.carve.in_channel {
            Some(terrain.carve.river_water_y)
        } else if let Some(ly) = terrain.carve.lake_water_y {
            Some(ly)
        } else if terrain.carve.carved_surface_y < 0.0 {
            Some(0.0)
        } else {
            None
        };

        min_terrain_y = min_terrain_y
            .min(terrain.effective_bedrock_y)
            .min(terrain.carve.carved_surface_y)
            .min(gw);
        max_terrain_y = max_terrain_y
            .max(terrain.push.surface_y)
            .max(terrain.carve.carved_surface_y)
            .max(water_y.unwrap_or(f32::NEG_INFINITY));

        columns.push(SliceColumn {
            x: wx,
            z: wz,
            bedrock_y: terrain.effective_bedrock_y,
            uncarved_y: terrain.push.surface_y,
            carved_y: terrain.carve.carved_surface_y,
            groundwater_y: gw,
            water_y,
        });
    }

    if columns.is_empty() {
        return Err("slice lies completely outside world bounds".to_owned());
    }

    let y_min_val = y_min.unwrap_or((min_terrain_y - 8.0).floor());
    let y_max_val = y_max.unwrap_or((max_terrain_y + 8.0).ceil());
    let min_vy = (y_min_val / VOXEL_SIZE_METERS_F32).floor() as i32;
    let max_vy = ((y_max_val / VOXEL_SIZE_METERS_F32).ceil() as i32).max(min_vy + 4);

    let min_cy = min_vy.div_euclid(CHUNK_SIZE_I32);
    let max_cy = max_vy.div_euclid(CHUNK_SIZE_I32);
    let mut chunk_cache: HashMap<ChunkCoord, Option<Chunk>> = HashMap::new();
    for col in &columns {
        let vox = WorldPos::new(col.x, 0.0, col.z).to_voxel_coord();
        let col_coord = vox.to_chunk_coord().to_column();
        for cy in min_cy..=max_cy {
            let cc = col_coord.with_y(cy);
            chunk_cache.entry(cc).or_insert_with(|| {
                world_gen.generate_chunk(cc, &loaded.materials, ChunkGenMode::SubsurfaceOnDemand)
            });
        }
    }

    Ok(SliceGrid {
        center_x,
        center_z,
        dir_x,
        dir_z,
        half_len,
        step_m,
        min_vy,
        max_vy,
        columns,
        chunk_cache,
    })
}

fn print_ascii_slice(loaded: &LoadedWorld, grid: &SliceGrid, max_cols: usize, max_rows: usize) {
    let rows = (grid.max_vy - grid.min_vy + 1) as usize;
    let max_cols_ascii = grid.columns.len().min(max_cols.max(8));
    let col_step = (grid.columns.len() / max_cols_ascii).max(1);
    let row_step = (rows / max_rows.max(8)).max(1);

    println!(
        "ascii_slice (legend: .=air ~=fluid G=grass d=soil s=sand g=gravel R/S/L/T/N/H/M/P=rock):"
    );
    let mut vy = grid.max_vy;
    while vy >= grid.min_vy {
        let y_m = vy as f32 * VOXEL_SIZE_METERS_F32;
        let mut line = format!("{y_m:6.1}m |");
        let mut ci = 0usize;
        while ci < grid.columns.len() {
            let col = &grid.columns[ci];
            let (id, has_fluid) = sample_voxel(&grid.chunk_cache, col.x, col.z, vy);
            let ch = if id != VoxelId::AIR {
                material_ascii(loaded.registry.get(id).name.as_str())
            } else if has_fluid {
                '~'
            } else {
                '.'
            };
            line.push(ch);
            ci += col_step;
        }
        println!("{line}");
        vy -= row_step as i32;
    }
}

fn write_slice_png(loaded: &LoadedWorld, args: &SliceArgs, grid: &SliceGrid) -> Result<(), String> {
    let scale = 4u32;
    let img_w = grid.columns.len() as u32 * scale;
    let num_rows = (grid.max_vy - grid.min_vy + 1) as u32;
    let img_h = num_rows * scale;
    let mut rgb_buf = vec![0u8; img_w as usize * img_h as usize * 3];

    for (ci, col) in grid.columns.iter().enumerate() {
        for r in 0..num_rows {
            let vy = grid.max_vy - r as i32;
            let (id, has_fluid) = sample_voxel(&grid.chunk_cache, col.x, col.z, vy);
            let rgb = if id != VoxelId::AIR {
                material_color(loaded.registry.get(id).name.as_str())
            } else if has_fluid {
                [34, 118, 224]
            } else {
                [22, 26, 34]
            };
            for dy in 0..scale {
                for dx in 0..scale {
                    set_pixel(
                        &mut rgb_buf,
                        img_w,
                        img_h,
                        (ci as u32 * scale + dx) as i32,
                        (r * scale + dy) as i32,
                        rgb,
                    );
                }
            }
        }
    }

    let plot_curve = |buf: &mut [u8], y_m: f32, ci: usize, rgb: [u8; 3]| {
        let vy_f = y_m / VOXEL_SIZE_METERS_F32;
        let py = ((grid.max_vy as f32 - vy_f) * scale as f32).round() as i32;
        for dx in 0..scale as i32 {
            set_pixel(buf, img_w, img_h, ci as i32 * scale as i32 + dx, py, rgb);
        }
    };

    for (ci, col) in grid.columns.iter().enumerate() {
        plot_curve(&mut rgb_buf, col.bedrock_y, ci, [255, 148, 36]);
        plot_curve(&mut rgb_buf, col.uncarved_y, ci, [246, 226, 68]);
        plot_curve(&mut rgb_buf, col.carved_y, ci, [255, 255, 255]);
        plot_curve(&mut rgb_buf, col.groundwater_y, ci, [48, 226, 240]);
        if let Some(wy) = col.water_y {
            plot_curve(&mut rgb_buf, wy, ci, [64, 152, 255]);
        }
    }

    if let Some(cap) = loaded.capture.as_ref() {
        let s_cam = (cap.player_eye[0] - grid.center_x) * grid.dir_x
            + (cap.player_eye[2] - grid.center_z) * grid.dir_z;
        let cam_px = (((s_cam + grid.half_len) / grid.step_m) * f64::from(scale)).round() as i32;
        let cam_py = ((grid.max_vy as f32 - (cap.player_eye[1] as f32 / VOXEL_SIZE_METERS_F32))
            * scale as f32)
            .round() as i32;
        draw_cross_marker(&mut rgb_buf, img_w, img_h, cam_px, cam_py, 5, [0, 255, 255]);

        if let Some(hit) = cap.raycast_hit.as_ref() {
            let s_hit = (hit.world_pos[0] - grid.center_x) * grid.dir_x
                + (hit.world_pos[2] - grid.center_z) * grid.dir_z;
            let hit_px =
                (((s_hit + grid.half_len) / grid.step_m) * f64::from(scale)).round() as i32;
            let hit_py = ((grid.max_vy as f32 - (hit.world_pos[1] as f32 / VOXEL_SIZE_METERS_F32))
                * scale as f32)
                .round() as i32;
            draw_cross_marker(&mut rgb_buf, img_w, img_h, hit_px, hit_py, 5, [255, 0, 255]);
        }
    }

    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| default_out_path("slice.png"));
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create output directory: {err}"))?;
    }
    image::save_buffer(&out_path, &rgb_buf, img_w, img_h, image::ColorType::Rgb8)
        .map_err(|err| format!("failed to save slice PNG {}: {err}", out_path.display()))?;
    println!(
        "curves_legend:    orange=bedrock_y, yellow=uncarved_y, white=carved_y, cyan=groundwater_y, blue=water_y"
    );
    println!("saved_png:        {}", out_path.display());
    Ok(())
}

fn sample_voxel(
    cache: &HashMap<ChunkCoord, Option<Chunk>>,
    x: f64,
    z: f64,
    vy: i32,
) -> (VoxelId, bool) {
    let vox = WorldPos::new(x, 0.0, z).to_voxel_coord();
    let cy = vy.div_euclid(CHUNK_SIZE_I32);
    let cc = vox.to_chunk_coord().to_column().with_y(cy);
    let Some(Some(chunk)) = cache.get(&cc) else {
        return (VoxelId::AIR, false);
    };
    let lx = vox.0.x.rem_euclid(CHUNK_SIZE_I32) as u8;
    let ly = vy.rem_euclid(CHUNK_SIZE_I32) as u8;
    let lz = vox.0.z.rem_euclid(CHUNK_SIZE_I32) as u8;
    let local = LocalVoxelCoord::new_unchecked(lx, ly, lz);
    (chunk.get_voxel(local), chunk.has_fluid(local))
}
