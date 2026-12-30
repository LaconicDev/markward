use std::fmt::Write;

use markward_core::VOXEL_SIZE_METERS;
use markward_worldgen::DEFAULT_SUBSURFACE_MARGIN_VOXELS;

use crate::LoadedWorld;
use crate::cli::{CaptureTarget, TriageArgs};
use crate::point::{PointSnapshot, dist_and_t_river_seg, sample_snapshot};
use crate::slice::print_compact_ascii_slice;

pub fn run(args: &TriageArgs) -> Result<(), String> {
    let loaded = LoadedWorld::load(&args.source)?;

    if let Some(cap) = loaded.capture.as_ref() {
        print_capture_header(cap);
    }

    let (x, z, label) = loaded.resolve_xz(args.x, args.z, args.target)?;
    let hit_voxel_y = if args.x.is_none() && args.z.is_none() {
        match args.target {
            CaptureTarget::Camera => None,
            CaptureTarget::Auto | CaptureTarget::Hit | CaptureTarget::Both => loaded
                .capture
                .as_ref()
                .and_then(|c| c.raycast_hit.as_ref().map(|h| h.voxel[1])),
        }
    } else {
        None
    };

    println!("target [{label}]: x={x:.2} z={z:.2}");
    let Some(snap) = sample_snapshot(&loaded, x, z, hit_voxel_y, args.y_window) else {
        println!("OUT OF WORLD BOUNDS");
        return Ok(());
    };

    print_digest(&loaded, &snap, hit_voxel_y);
    print_compact_ascii_slice(
        &loaded,
        [x, z],
        args.axis,
        args.yaw_deg,
        args.length,
        72,
        20,
    )?;

    Ok(())
}

fn print_capture_header(cap: &markward_sim::CaptureMeta) {
    println!(
        "capture: world={} seed={} coast={:?} radius={}",
        cap.world_dir.display(),
        cap.seed,
        cap.coast_mode,
        cap.load_radius
    );
    println!(
        "pose: eye=({:.2},{:.2},{:.2}) yaw={:.1}deg pitch={:.1}deg mode={:?} grounded={}",
        cap.player_eye[0],
        cap.player_eye[1],
        cap.player_eye[2],
        cap.yaw.to_degrees(),
        cap.pitch.to_degrees(),
        cap.move_mode,
        cap.grounded
    );
    if let Some(hit) = cap.raycast_hit.as_ref() {
        println!(
            "hit: voxel=({},{},{}) world=({:.2},{:.2},{:.2}) n={:?} dist={:.1}m mat={} fluid={}",
            hit.voxel[0],
            hit.voxel[1],
            hit.voxel[2],
            hit.world_pos[0],
            hit.world_pos[1],
            hit.world_pos[2],
            hit.face_normal,
            hit.distance_m,
            hit.material_name,
            hit.has_fluid
        );
    } else {
        println!("hit: none");
    }
    if let Some(note) = cap.note.as_deref() {
        println!("note: {note}");
    }
}

fn print_digest(loaded: &LoadedWorld, snap: &PointSnapshot, hit_voxel_y: Option<i32>) {
    let push = snap.terrain.push;
    let carve = snap.terrain.carve;
    let gw = snap.groundwater_y;
    let traits = snap.traits;

    println!(
        "terrain: bedrock={:.2} uncarved={:.2} carved={:.2} carve_d={:.2} loose={:.2} slope={:.3} strata={:+.2} gw={:.2} d2w={:+.2}",
        push.bedrock_y,
        push.surface_y,
        carve.carved_surface_y,
        carve.carve_depth,
        push.loose_thickness,
        push.slope(),
        push.strata_shift,
        gw,
        carve.carved_surface_y - gw
    );

    print_hydrology_digest(loaded, snap);

    println!(
        "materials: prov={} rock={} horizon16={}@{:.2}m(wd={}dm) traits=(sand={:.2} clay={:.2} peat={:.2} fert={:.2} moist={:.2})",
        traits.rock_province,
        snap.surface_rock.voxel_name(),
        snap.horizon_mat,
        snap.horizon.height,
        snap.horizon.water_depth_dm,
        traits.soil_sandiness,
        traits.clay_deposit,
        traits.peat_deposit,
        traits.fertility,
        traits.moisture
    );

    let meta = &snap.column_meta;
    println!(
        "column {:?}: active_cy={:?} hard_floor_vy={} max_water_vy={:?}",
        snap.column_coord.0,
        meta.active_chunk_y_range(DEFAULT_SUBSURFACE_MARGIN_VOXELS),
        meta.hard_floor_voxel_y(),
        meta.max_water_voxel_y
    );

    print_compact_voxels(snap, hit_voxel_y);
}

fn print_hydrology_digest(loaded: &LoadedWorld, snap: &PointSnapshot) {
    let carve = snap.terrain.carve;
    let mut hydro = String::new();
    if carve.in_channel {
        let _ = write!(
            hydro,
            " in_channel=true river_wy={:.2} river_slope={:.4}",
            carve.river_water_y, carve.river_slope
        );
    }
    if let Some(ly) = carve.lake_water_y {
        let _ = write!(hydro, " lake_wy={ly:.2}");
    }
    if carve.on_shore {
        let _ = write!(hydro, " on_shore=true shore_dist={:.2}", carve.shore_dist);
        if carve.shore_water_y.is_finite() {
            let _ = write!(hydro, " shore_wy={:.2}", carve.shore_water_y);
        }
    }
    if carve.bank_dist.is_finite() {
        let _ = write!(
            hydro,
            " bank_dist={:.2} bank_wy={:.2} chw={:.1}",
            carve.bank_dist, carve.bank_water_y, carve.bank_channel_half_width
        );
    }
    if carve.headwall_loose_scale < 0.999 {
        let _ = write!(
            hydro,
            " headwall_loose_scale={:.2}",
            carve.headwall_loose_scale
        );
    }
    if hydro.is_empty() {
        println!("hydrology: dry/uncarved");
    } else {
        println!("hydrology:{hydro}");
    }

    let mut nearby_rivers = loaded.generator.hydrology().nearby_segments(snap.x, snap.z);
    let px = snap.x as f32;
    let pz = snap.z as f32;
    nearby_rivers.sort_by(|a, b| {
        dist_and_t_river_seg(px, pz, &a.1)
            .0
            .total_cmp(&dist_and_t_river_seg(px, pz, &b.1).0)
    });
    for (idx, seg) in nearby_rivers.into_iter().take(2) {
        let (dist, t) = dist_and_t_river_seg(px, pz, &seg);
        let bed_y = seg.bed_y_a + (seg.bed_y_b - seg.bed_y_a) * t;
        let water_y = seg.water_y_a + (seg.water_y_b - seg.water_y_a) * t;
        println!(
            "river[{idx}]: dist={dist:.1}m t={t:.2} bed={bed_y:.2} wy={water_y:.2} chw={:.1} vhw={:.1}",
            seg.channel_half_width, seg.valley_half_width
        );
    }

    if let Some((idx, site, dist)) = snap.nearest_spring {
        let kind_label = if site.is_seep_swale() {
            "SeepSwale"
        } else {
            "RockyAlcove"
        };
        println!(
            "spring[{idx}]: {kind_label} dist={dist:.1}m wy={:.2} bed={:.2} len={:.1} hw={:.1}",
            site.water_y, site.bed_y, site.length, site.half_width
        );
    }
}

fn print_compact_voxels(snap: &PointSnapshot, hit_voxel_y: Option<i32>) {
    println!("voxels:");
    let mut run_start: Option<(i32, &str)> = None;
    let mut run_end = 0_i32;

    let flush_run = |start: &mut Option<(i32, &str)>, end: i32| {
        if let Some((top_vy, mat)) = start.take() {
            let count = top_vy - end + 1;
            if count == 1 {
                let y_m = f64::from(top_vy) * VOXEL_SIZE_METERS;
                println!("  vy={top_vy:5} ({y_m:7.2}m)  {mat}");
            } else {
                println!("  vy={end}..={top_vy}  {mat} ({count} vox)");
            }
        }
    };

    for (vy, name, has_fluid) in snap.voxels.iter().rev() {
        let vy = *vy;
        let has_fluid = *has_fluid;
        let is_hit = hit_voxel_y == Some(vy);
        if name == "air" && !has_fluid && vy > snap.surface_vy + 3 && !is_hit {
            continue;
        }
        let collapsible = vy < snap.surface_vy - 3 && !has_fluid && !is_hit && name != "air";
        if collapsible {
            match run_start {
                Some((_, mat)) if mat == name.as_str() => {
                    run_end = vy;
                }
                _ => {
                    flush_run(&mut run_start, run_end);
                    run_start = Some((vy, name.as_str()));
                    run_end = vy;
                }
            }
            continue;
        }

        flush_run(&mut run_start, run_end);
        let mut tags = String::new();
        if has_fluid {
            tags.push_str(" [FLUID]");
        }
        if vy == snap.surface_vy {
            tags.push_str(" <-- surf");
        }
        if is_hit {
            tags.push_str(" <-- HIT");
        }
        let y_m = f64::from(vy) * VOXEL_SIZE_METERS;
        println!("  vy={vy:5} ({y_m:7.2}m)  {name:<12}{tags}");
    }
    flush_run(&mut run_start, run_end);
}
