use std::collections::BTreeMap;
use std::path::PathBuf;

use markward_core::VOXEL_SIZE_METERS;
use markward_sim::CaptureMeta;

use crate::LoadedWorld;
use crate::cli::{CaptureTarget, DiffArgs};
use crate::point::{PointSnapshot, sample_snapshot};

const EPS: f32 = 1e-3;

pub fn run(args: &DiffArgs) -> Result<(), String> {
    let capture = if let Some(cap_path) = args.from_capture.as_ref() {
        let (meta, _) = CaptureMeta::load_from_path(cap_path)
            .map_err(|err| format!("failed to load capture {}: {err}", cap_path.display()))?;
        Some(meta)
    } else {
        None
    };

    let world_a_dir = if let Some(dir) = args.world_a.as_ref() {
        dir.clone()
    } else if let Some(cap) = capture.as_ref() {
        cap.world_dir.clone()
    } else {
        PathBuf::from("world")
    };

    let loaded_a = LoadedWorld::load_world_dir(&world_a_dir)?;
    let loaded_b = LoadedWorld::load_world_dir(&args.world_b)?;

    let (x, z, hit_voxel_y) = resolve_diff_target(args, capture.as_ref())?;

    println!("=== Point Diff (x={x:.2}, z={z:.2}) ===");
    println!("A: {}", world_a_dir.display());
    println!("B: {}", args.world_b.display());

    let snap_a = sample_snapshot(&loaded_a, x, z, hit_voxel_y, args.y_window)
        .ok_or_else(|| "target lies out of world bounds in A".to_owned())?;
    let snap_b = sample_snapshot(&loaded_b, x, z, hit_voxel_y, args.y_window)
        .ok_or_else(|| "target lies out of world bounds in B".to_owned())?;

    let mut diffs = compare_fields(&snap_a, &snap_b);
    diffs += compare_voxels(&snap_a, &snap_b);

    if diffs == 0 {
        println!("No differences.");
    }

    Ok(())
}

fn resolve_diff_target(
    args: &DiffArgs,
    capture: Option<&CaptureMeta>,
) -> Result<(f64, f64, Option<i32>), String> {
    if let (Some(x), Some(z)) = (args.x, args.z) {
        return Ok((x, z, None));
    }
    if args.x.is_some() || args.z.is_some() {
        return Err("both --x and --z must be provided together".to_owned());
    }
    let Some(cap) = capture else {
        return Err("provide --x and --z, or --from-capture <path>".to_owned());
    };
    match args.target {
        CaptureTarget::Hit => {
            let hit = cap
                .raycast_hit
                .as_ref()
                .ok_or_else(|| "capture has no raycast_hit; use --target camera".to_owned())?;
            Ok((hit.world_pos[0], hit.world_pos[2], Some(hit.voxel[1])))
        }
        CaptureTarget::Camera => Ok((cap.player_eye[0], cap.player_eye[2], None)),
        CaptureTarget::Auto | CaptureTarget::Both => {
            if let Some(hit) = cap.raycast_hit.as_ref() {
                Ok((hit.world_pos[0], hit.world_pos[2], Some(hit.voxel[1])))
            } else {
                Ok((cap.player_eye[0], cap.player_eye[2], None))
            }
        }
    }
}

fn diff_f32(label: &str, a: f32, b: f32, count: &mut usize) {
    let both_nan = a.is_nan() && b.is_nan();
    if both_nan {
        return;
    }
    let same = if a.is_finite() && b.is_finite() {
        (a - b).abs() <= EPS
    } else {
        a.to_bits() == b.to_bits()
    };
    if !same {
        if a.is_finite() && b.is_finite() {
            println!("  {label}: {a:.3} -> {b:.3} ({:+.3})", b - a);
        } else {
            println!("  {label}: {a} -> {b}");
        }
        *count += 1;
    }
}

fn diff_opt_f32(label: &str, a: Option<f32>, b: Option<f32>, count: &mut usize) {
    match (a, b) {
        (None, None) => {}
        (Some(va), Some(vb)) if (va - vb).abs() <= EPS => {}
        _ => {
            println!("  {label}: {a:?} -> {b:?}");
            *count += 1;
        }
    }
}

fn diff_disp<T: PartialEq + std::fmt::Display>(label: &str, a: &T, b: &T, count: &mut usize) {
    if a != b {
        println!("  {label}: {a} -> {b}");
        *count += 1;
    }
}

fn diff_dbg<T: PartialEq + std::fmt::Debug>(label: &str, a: &T, b: &T, count: &mut usize) {
    if a != b {
        println!("  {label}: {a:?} -> {b:?}");
        *count += 1;
    }
}

fn compare_fields(a: &PointSnapshot, b: &PointSnapshot) -> usize {
    let mut count = 0usize;
    compare_terrain_fields(a, b, &mut count);
    compare_trait_fields(a, b, &mut count);
    count
}

fn compare_terrain_fields(a: &PointSnapshot, b: &PointSnapshot, count: &mut usize) {
    let pa = a.terrain.push;
    let pb = b.terrain.push;
    let ca = a.terrain.carve;
    let cb = b.terrain.carve;

    diff_f32("bedrock_y", pa.bedrock_y, pb.bedrock_y, count);
    diff_f32("uncarved_surface_y", pa.surface_y, pb.surface_y, count);
    diff_f32(
        "loose_thickness",
        pa.loose_thickness,
        pb.loose_thickness,
        count,
    );
    diff_f32("strata_shift", pa.strata_shift, pb.strata_shift, count);
    diff_f32("slope", pa.slope(), pb.slope(), count);

    diff_f32(
        "carved_surface_y",
        ca.carved_surface_y,
        cb.carved_surface_y,
        count,
    );
    diff_f32("carve_depth", ca.carve_depth, cb.carve_depth, count);
    diff_disp("in_channel", &ca.in_channel, &cb.in_channel, count);
    diff_f32("river_water_y", ca.river_water_y, cb.river_water_y, count);
    diff_f32("river_slope", ca.river_slope, cb.river_slope, count);
    diff_opt_f32("lake_water_y", ca.lake_water_y, cb.lake_water_y, count);
    diff_disp("on_shore", &ca.on_shore, &cb.on_shore, count);
    diff_f32("shore_dist", ca.shore_dist, cb.shore_dist, count);
    diff_f32("bank_dist", ca.bank_dist, cb.bank_dist, count);
    diff_f32(
        "headwall_loose_scale",
        ca.headwall_loose_scale,
        cb.headwall_loose_scale,
        count,
    );
}

fn compare_trait_fields(a: &PointSnapshot, b: &PointSnapshot, count: &mut usize) {
    diff_f32("groundwater_y", a.groundwater_y, b.groundwater_y, count);
    diff_disp(
        "rock_province",
        &a.traits.rock_province,
        &b.traits.rock_province,
        count,
    );
    diff_disp(
        "surface_rock",
        &a.surface_rock.voxel_name(),
        &b.surface_rock.voxel_name(),
        count,
    );
    diff_f32(
        "soil_sandiness",
        a.traits.soil_sandiness,
        b.traits.soil_sandiness,
        count,
    );
    diff_f32(
        "clay_deposit",
        a.traits.clay_deposit,
        b.traits.clay_deposit,
        count,
    );
    diff_f32(
        "peat_deposit",
        a.traits.peat_deposit,
        b.traits.peat_deposit,
        count,
    );
    diff_f32("fertility", a.traits.fertility, b.traits.fertility, count);
    diff_f32("moisture", a.traits.moisture, b.traits.moisture, count);

    diff_disp("horizon16_mat", &a.horizon_mat, &b.horizon_mat, count);
    diff_f32(
        "horizon16_height",
        a.horizon.height,
        b.horizon.height,
        count,
    );
    diff_disp(
        "horizon16_water_depth_dm",
        &a.horizon.water_depth_dm,
        &b.horizon.water_depth_dm,
        count,
    );
    diff_dbg(
        "max_water_voxel_y",
        &a.column_meta.max_water_voxel_y,
        &b.column_meta.max_water_voxel_y,
        count,
    );
}

type VoxelCell<'a> = Option<(&'a str, bool)>;
type VoxelPair<'a> = (VoxelCell<'a>, VoxelCell<'a>);

fn compare_voxels(a: &PointSnapshot, b: &PointSnapshot) -> usize {
    let mut map: BTreeMap<i32, VoxelPair<'_>> = BTreeMap::new();
    for (vy, name, fluid) in &a.voxels {
        map.entry(*vy).or_default().0 = Some((name.as_str(), *fluid));
    }
    for (vy, name, fluid) in &b.voxels {
        map.entry(*vy).or_default().1 = Some((name.as_str(), *fluid));
    }

    let mut changed = Vec::new();
    for (vy, (va, vb)) in map {
        if va != vb {
            changed.push((vy, va, vb));
        }
    }

    if changed.is_empty() {
        return 0;
    }

    println!("voxels_changed: {}", changed.len());
    for (vy, va, vb) in changed.iter().rev() {
        let y_m = f64::from(*vy) * VOXEL_SIZE_METERS;
        let fmt_cell = |opt: Option<(&str, bool)>| match opt {
            Some((name, true)) => format!("{name}[FLUID]"),
            Some((name, false)) => name.to_owned(),
            None => "-".to_owned(),
        };
        println!(
            "  vy={vy:5} ({y_m:7.2}m): {} -> {}",
            fmt_cell(*va),
            fmt_cell(*vb)
        );
    }

    changed.len()
}
