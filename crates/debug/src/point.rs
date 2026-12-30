use std::sync::Arc;

use markward_core::{
    CHUNK_SIZE_I32, ClipmapSample, ColumnCoord, LocalVoxelCoord, VOXEL_SIZE_METERS,
    VOXEL_SIZE_METERS_F32, VoxelId, WorldPos,
};
use markward_worldgen::hydrology::SpringSite;
use markward_worldgen::{
    BedrockKind, ChunkGenMode, ColumnMeta, DEFAULT_SUBSURFACE_MARGIN_VOXELS, SampledHeatmapTraits,
    TerrainSample,
};

use crate::LoadedWorld;
use crate::cli::{CaptureTarget, PointArgs};

pub(crate) struct PointSnapshot {
    pub x: f64,
    pub z: f64,
    pub terrain: TerrainSample,
    pub groundwater_y: f32,
    pub traits: SampledHeatmapTraits,
    pub surface_rock: BedrockKind,
    pub horizon: ClipmapSample,
    pub horizon_mat: String,
    pub nearest_spring: Option<(usize, SpringSite, f32)>,
    pub column_coord: ColumnCoord,
    pub column_meta: Arc<ColumnMeta>,
    pub surface_vy: i32,
    pub voxels: Vec<(i32, String, bool)>,
}

struct PointTarget {
    label: &'static str,
    x: f64,
    z: f64,
    hit_voxel_y: Option<i32>,
}

pub fn run(args: &PointArgs) -> Result<(), String> {
    let loaded = LoadedWorld::load(&args.source)?;

    if let Some(cap) = loaded.capture.as_ref() {
        print_capture_context(cap);
    }

    let targets = resolve_targets(&loaded, args)?;
    for target in targets {
        inspect_point(&loaded, &target, args.y_window);
    }

    Ok(())
}

fn print_capture_context(cap: &markward_sim::CaptureMeta) {
    println!("=== Capture Context ===");
    println!("world_dir:    {}", cap.world_dir.display());
    println!(
        "seed={}, coast={:?}, world_size={}m, load_radius={} chunks",
        cap.seed, cap.coast_mode, cap.world_size_meters, cap.load_radius
    );
    println!(
        "player_feet:  ({:.2}, {:.2}, {:.2}) | mode={:?}, grounded={}",
        cap.player_feet[0], cap.player_feet[1], cap.player_feet[2], cap.move_mode, cap.grounded
    );
    println!(
        "player_eye:   ({:.2}, {:.2}, {:.2}) | yaw={:.2} deg, pitch={:.2} deg, fov={:.1} deg",
        cap.player_eye[0],
        cap.player_eye[1],
        cap.player_eye[2],
        cap.yaw.to_degrees(),
        cap.pitch.to_degrees(),
        cap.fov_y_radians.to_degrees()
    );
    if let Some(hit) = cap.raycast_hit.as_ref() {
        println!(
            "raycast_hit:  voxel=({}, {}, {}), world=({:.2}, {:.2}, {:.2}), normal={:?}, dist={:.2}m, mat={} ({}), has_fluid={}, first_fluid={:?}",
            hit.voxel[0],
            hit.voxel[1],
            hit.voxel[2],
            hit.world_pos[0],
            hit.world_pos[1],
            hit.world_pos[2],
            hit.face_normal,
            hit.distance_m,
            hit.material_name,
            hit.voxel_id,
            hit.has_fluid,
            hit.first_fluid_voxel
        );
    } else {
        println!("raycast_hit:  none");
    }
    if let Some(note) = cap.note.as_deref() {
        println!("note:         {note}");
    }
}

fn resolve_targets(loaded: &LoadedWorld, args: &PointArgs) -> Result<Vec<PointTarget>, String> {
    if args.x.is_some() || args.z.is_some() {
        let (x, z, label) = loaded.resolve_xz(args.x, args.z, args.target)?;
        return Ok(vec![PointTarget {
            label,
            x,
            z,
            hit_voxel_y: None,
        }]);
    }
    let Some(cap) = loaded.capture.as_ref() else {
        return Err("provide --x and --z, or --from-capture <path>".to_owned());
    };
    match args.target {
        CaptureTarget::Hit => {
            let hit = cap
                .raycast_hit
                .as_ref()
                .ok_or_else(|| "capture has no raycast_hit; use --target camera".to_owned())?;
            Ok(vec![PointTarget {
                label: "raycast_hit",
                x: hit.world_pos[0],
                z: hit.world_pos[2],
                hit_voxel_y: Some(hit.voxel[1]),
            }])
        }
        CaptureTarget::Camera => Ok(vec![PointTarget {
            label: "camera_eye",
            x: cap.player_eye[0],
            z: cap.player_eye[2],
            hit_voxel_y: None,
        }]),
        CaptureTarget::Auto | CaptureTarget::Both => {
            let mut out = Vec::new();
            if let Some(hit) = cap.raycast_hit.as_ref() {
                out.push(PointTarget {
                    label: "raycast_hit",
                    x: hit.world_pos[0],
                    z: hit.world_pos[2],
                    hit_voxel_y: Some(hit.voxel[1]),
                });
                let dx = hit.world_pos[0] - cap.player_eye[0];
                let dz = hit.world_pos[2] - cap.player_eye[2];
                if (dx * dx + dz * dz).sqrt() > 1.0 {
                    out.push(PointTarget {
                        label: "camera_eye",
                        x: cap.player_eye[0],
                        z: cap.player_eye[2],
                        hit_voxel_y: None,
                    });
                }
            } else {
                out.push(PointTarget {
                    label: "camera_eye",
                    x: cap.player_eye[0],
                    z: cap.player_eye[2],
                    hit_voxel_y: None,
                });
            }
            Ok(out)
        }
    }
}

pub(crate) fn sample_snapshot(
    loaded: &LoadedWorld,
    x: f64,
    z: f64,
    hit_voxel_y: Option<i32>,
    y_window: i32,
) -> Option<PointSnapshot> {
    let world_gen = &loaded.generator;
    if !world_gen.config().contains_world_xz(x, z) {
        return None;
    }

    let terrain = world_gen.sample_terrain(x, z);
    let groundwater_y = world_gen.sample_groundwater_y(x, z);
    let traits = world_gen.sample_traits(x, z, terrain.carve.carved_surface_y, groundwater_y);
    let surface_rock = world_gen.sample_bedrock(
        x,
        terrain.carve.carved_surface_y,
        z,
        terrain.push.strata_shift,
        traits.rock_province,
    );
    let horizon = world_gen.sample_horizon(x, z, 16.0, &loaded.materials);
    let horizon_mat = loaded.registry.get(horizon.dominant_voxel()).name.clone();

    let px = x as f32;
    let pz = z as f32;
    let mut nearest_spring: Option<(usize, SpringSite, f32)> = None;
    for (idx, &site) in world_gen.hydrology().springs().iter().enumerate() {
        let dx = px - site.x;
        let dz = pz - site.z;
        let dist = (dx * dx + dz * dz).sqrt();
        if dist <= 256.0 && nearest_spring.is_none_or(|(_, _, best)| dist < best) {
            nearest_spring = Some((idx, site, dist));
        }
    }

    let vox_xz = WorldPos::new(x, 0.0, z).to_voxel_coord();
    let column_coord = vox_xz.to_chunk_coord().to_column();
    let column_meta = world_gen.column_meta(column_coord);

    let surface_vy = (terrain.carve.carved_surface_y / VOXEL_SIZE_METERS_F32).floor() as i32;
    let mut min_vy = surface_vy - y_window;
    let mut max_vy = surface_vy + y_window;
    if let Some(hy) = hit_voxel_y {
        min_vy = min_vy.min(hy - 6);
        max_vy = max_vy.max(hy + 6);
    }

    let min_cy = min_vy.div_euclid(CHUNK_SIZE_I32);
    let max_cy = max_vy.div_euclid(CHUNK_SIZE_I32);
    let mut chunks = Vec::new();
    for cy in min_cy..=max_cy {
        let cc = column_coord.with_y(cy);
        let chunk =
            world_gen.generate_chunk(cc, &loaded.materials, ChunkGenMode::SubsurfaceOnDemand);
        chunks.push((cy, chunk));
    }

    let local_x = vox_xz.0.x.rem_euclid(CHUNK_SIZE_I32) as u8;
    let local_z = vox_xz.0.z.rem_euclid(CHUNK_SIZE_I32) as u8;
    let mut voxels = Vec::with_capacity((max_vy - min_vy + 1).max(0) as usize);
    for vy in min_vy..=max_vy {
        let cy = vy.div_euclid(CHUNK_SIZE_I32);
        let local_y = vy.rem_euclid(CHUNK_SIZE_I32) as u8;
        let local = LocalVoxelCoord::new_unchecked(local_x, local_y, local_z);
        let (id, has_fluid) = chunks
            .iter()
            .find(|(c, _)| *c == cy)
            .and_then(|(_, opt)| opt.as_ref())
            .map_or((VoxelId::AIR, false), |chunk| {
                (chunk.get_voxel(local), chunk.has_fluid(local))
            });
        let name = loaded.registry.get(id).name.clone();
        voxels.push((vy, name, has_fluid));
    }

    Some(PointSnapshot {
        x,
        z,
        terrain,
        groundwater_y,
        traits,
        surface_rock,
        horizon,
        horizon_mat,
        nearest_spring,
        column_coord,
        column_meta,
        surface_vy,
        voxels,
    })
}

fn inspect_point(loaded: &LoadedWorld, target: &PointTarget, y_window: i32) {
    let x = target.x;
    let z = target.z;
    println!();
    println!(
        "=== Point Inspection [{}] at (x={x:.2}, z={z:.2}) ===",
        target.label
    );

    let Some(snap) = sample_snapshot(loaded, x, z, target.hit_voxel_y, y_window) else {
        println!("OUT OF WORLD BOUNDS");
        return;
    };

    print_analytical_layers(loaded, &snap);
    print_voxel_column(&snap, target.hit_voxel_y);
}

fn print_analytical_layers(loaded: &LoadedWorld, snap: &PointSnapshot) {
    let world_gen = &loaded.generator;
    let x = snap.x;
    let z = snap.z;
    let push = snap.terrain.push;
    let carve = snap.terrain.carve;
    let gw = snap.groundwater_y;
    let traits = snap.traits;

    println!(
        "PushSample:       bedrock_y={:.2} m, uncarved_surface_y={:.2} m, loose_thickness={:.2} m, strata_shift={:.2} m, grad=({:.4}, {:.4}), slope={:.4}",
        push.bedrock_y,
        push.surface_y,
        push.loose_thickness,
        push.strata_shift,
        push.grad_x,
        push.grad_z,
        push.slope()
    );

    let mut nearby_push = world_gen.push_array().nearby_segments(x, z);
    nearby_push.sort_by(|a, b| b.1.impact.abs().total_cmp(&a.1.impact.abs()));
    println!(
        "Nearby PushSegs:  {} in cell (showing up to 6):",
        nearby_push.len()
    );
    for (idx, seg) in nearby_push.into_iter().take(6) {
        let len = (seg.dx * seg.dx + seg.dz * seg.dz).sqrt();
        println!(
            "  seg[{idx}] tier={} a=({:.0},{:.0}) len={:.0}m r={:.0}m impact={:+.1}m peak={:.2} asym={:.2}",
            seg.tier, seg.ax, seg.az, len, seg.radius, seg.impact, seg.peak, seg.asymmetry
        );
    }

    print_hydrology_layers(world_gen, snap);

    println!(
        "WaterTable:       groundwater_y={:.2} m, depth_to_water={:.2} m",
        gw,
        carve.carved_surface_y - gw
    );

    println!(
        "HeatmapTraits:    province={}, sandiness={:.2}, clay={:.2}, peat={:.2}, fertility={:.2}, moisture_bias={:.2}, moisture={:.2}",
        traits.rock_province,
        traits.soil_sandiness,
        traits.clay_deposit,
        traits.peat_deposit,
        traits.fertility,
        traits.moisture_bias,
        traits.moisture
    );

    println!(
        "Horizon (16m):    height={:.2} m, mat={}, water_depth_dm={}",
        snap.horizon.height, snap.horizon_mat, snap.horizon.water_depth_dm
    );

    let top_rock = snap.surface_rock;
    print!("Geology Strata:   surface_rock={}", top_rock.voxel_name());
    let mut prev_rock = top_rock;
    for depth in [4.0_f32, 8.0, 12.0, 16.0, 24.0, 32.0] {
        let ry = carve.carved_surface_y - depth;
        let kind = world_gen.sample_bedrock(x, ry, z, push.strata_shift, traits.rock_province);
        if kind != prev_rock {
            print!(" -> @-{depth:.0}m({ry:.1}m): {}", kind.voxel_name());
            prev_rock = kind;
        }
    }
    println!();
}

fn print_hydrology_layers(world_gen: &markward_worldgen::WorldGenerator, snap: &PointSnapshot) {
    let x = snap.x;
    let z = snap.z;
    let carve = snap.terrain.carve;

    let shore_wy_str = if carve.shore_water_y.is_finite() {
        format!(", shore_water_y={:.2} m", carve.shore_water_y)
    } else {
        String::new()
    };
    let bank_dist_str = if carve.bank_dist.is_finite() {
        format!(", bank_dist={:.2} m", carve.bank_dist)
    } else {
        String::new()
    };
    let headwall_str = if carve.headwall_loose_scale < 0.999 {
        format!(", headwall_loose_scale={:.2}", carve.headwall_loose_scale)
    } else {
        String::new()
    };
    println!(
        "Hydrology:        carved_y={:.2} m, carve_depth={:.2} m, in_channel={}, river_water_y={:.2} m, river_slope={:.4}, lake_water_y={:?}, on_shore={}, shore_dist={:.2} m{shore_wy_str}{bank_dist_str}{headwall_str}",
        carve.carved_surface_y,
        carve.carve_depth,
        carve.in_channel,
        carve.river_water_y,
        carve.river_slope,
        carve.lake_water_y,
        carve.on_shore,
        carve.shore_dist
    );

    if let Some((idx, site, dist)) = snap.nearest_spring {
        let kind_label = if site.is_seep_swale() {
            "SeepSwale"
        } else {
            "RockyAlcove"
        };
        println!(
            "Nearest Spring:   spring[{idx}] {kind_label} dist={dist:.1}m water_y={:.2}m bed_y={:.2}m len={:.1}m half_w={:.1}m",
            site.water_y, site.bed_y, site.length, site.half_width
        );
    }

    let mut nearby_rivers = world_gen.hydrology().nearby_segments(x, z);
    let px = x as f32;
    let pz = z as f32;
    nearby_rivers.sort_by(|a, b| {
        dist_and_t_river_seg(px, pz, &a.1)
            .0
            .total_cmp(&dist_and_t_river_seg(px, pz, &b.1).0)
    });
    println!(
        "Nearby RiverSegs: {} in cell (showing up to 5):",
        nearby_rivers.len()
    );
    for (idx, seg) in nearby_rivers.into_iter().take(5) {
        let (dist, t) = dist_and_t_river_seg(px, pz, &seg);
        let bed_y = seg.bed_y_a + (seg.bed_y_b - seg.bed_y_a) * t;
        let water_y = seg.water_y_a + (seg.water_y_b - seg.water_y_a) * t;
        println!(
            "  river[{idx}] dist={dist:.1}m t={t:.2} bed_y={bed_y:.2}m water_y={water_y:.2}m ch_half={:.1}m val_half={:.1}m slope={:.4}",
            seg.channel_half_width, seg.valley_half_width, seg.slope
        );
    }
}

fn print_voxel_column(snap: &PointSnapshot, hit_voxel_y: Option<i32>) {
    let meta = &snap.column_meta;
    let active_cy = meta.active_chunk_y_range(DEFAULT_SUBSURFACE_MARGIN_VOXELS);
    println!(
        "ColumnMeta {:?}: surface_y=[{:.2}, {:.2}], bedrock_y=[{:.2}, {:.2}], gw_y=[{:.2}, {:.2}], hard_floor_vy={}, max_water_vy={:?}, active_cy={:?}",
        snap.column_coord.0,
        meta.min_surface_y,
        meta.max_surface_y,
        meta.min_bedrock_y,
        meta.max_bedrock_y,
        meta.min_groundwater_y,
        meta.max_groundwater_y,
        meta.hard_floor_voxel_y(),
        meta.max_water_voxel_y,
        active_cy
    );

    let vox_xz = WorldPos::new(snap.x, 0.0, snap.z).to_voxel_coord();
    let min_vy = snap.voxels.first().map_or(0, |(vy, _, _)| *vy);
    let max_vy = snap.voxels.last().map_or(0, |(vy, _, _)| *vy);
    println!(
        "Voxel Column (vx={}, vz={}, y_vox={min_vy}..={max_vy}):",
        vox_xz.0.x, vox_xz.0.z
    );
    for (vy, name, has_fluid) in snap.voxels.iter().rev() {
        let vy = *vy;
        let has_fluid = *has_fluid;
        if name == "air" && !has_fluid && vy > snap.surface_vy + 4 && hit_voxel_y != Some(vy) {
            continue;
        }
        let mut tags = String::new();
        if has_fluid {
            tags.push_str(" [FLUID]");
        }
        if vy == snap.surface_vy {
            tags.push_str(" <-- carved_surface");
        }
        if hit_voxel_y == Some(vy) {
            tags.push_str(" <-- HIT");
        }
        let y_m = f64::from(vy) * VOXEL_SIZE_METERS;
        println!("  vy={vy:5} ({y_m:7.2}m)  {name:<12}{tags}");
    }
}

pub(crate) fn dist_and_t_river_seg(
    px: f32,
    pz: f32,
    seg: &markward_worldgen::RiverSegment,
) -> (f32, f32) {
    let vx = px - seg.ax;
    let vz = pz - seg.az;
    let t = ((vx * seg.dx + vz * seg.dz) * seg.inv_len_sq).clamp(0.0, 1.0);
    let del_x = vx - t * seg.dx;
    let del_z = vz - t * seg.dz;
    ((del_x * del_x + del_z * del_z).sqrt(), t)
}
