use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::LoadedWorld;
use crate::cli::{CommonSourceArgs, SummaryArgs};

pub fn run(args: &SummaryArgs) -> Result<(), String> {
    let loaded = LoadedWorld::load(&CommonSourceArgs {
        world_dir: args.world_dir.clone(),
        from_capture: None,
    })?;
    print_world_overview(&loaded);
    print_hydrology_stats(&loaded);
    print_elevation_and_materials(&loaded);
    Ok(())
}

fn print_world_overview(loaded: &LoadedWorld) {
    let world_gen = &loaded.generator;
    let cfg = world_gen.config();

    println!("=== World Summary ===");
    println!("world_dir:        {}", loaded.world_dir.display());
    println!("seed:             {}", cfg.seed);
    println!(
        "world_size_m:     {} x {}",
        cfg.world_size_meters, cfg.world_size_meters
    );
    println!("coast_mode:       {:?}", cfg.coast_mode);
    println!("micro_detail_amp: {:.3} m", cfg.micro_detail_amplitude);

    let segments = world_gen.push_array().segments();
    let mut tier_counts = [0usize; 5];
    for seg in segments {
        let idx = usize::from(seg.tier).min(4);
        tier_counts[idx] += 1;
    }
    println!(
        "push_segments:    total={} (T1={}, T2={}, T3={}, T4={})",
        segments.len(),
        tier_counts[1],
        tier_counts[2],
        tier_counts[3],
        tier_counts[4],
    );

    let geology = world_gen.geology().data();
    let mut pocket_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for p in &geology.rare_pockets {
        *pocket_counts.entry(p.kind.voxel_name()).or_default() += 1;
    }
    println!(
        "geology:          provinces={}, rare_pockets={} ({pocket_counts:?})",
        geology.provinces.len(),
        geology.rare_pockets.len(),
    );
}

fn print_hydrology_stats(loaded: &LoadedWorld) {
    let world_gen = &loaded.generator;
    let hydro = world_gen.hydrology();
    let river_segs = hydro.segments();
    let mut total_len = 0.0_f64;
    let mut max_ch_half = 0.0_f32;
    let mut max_val_half = 0.0_f32;
    let mut max_slope = 0.0_f32;
    for seg in river_segs {
        let len = f64::from((seg.dx * seg.dx + seg.dz * seg.dz).sqrt());
        total_len += len;
        max_ch_half = max_ch_half.max(seg.channel_half_width);
        max_val_half = max_val_half.max(seg.valley_half_width);
        max_slope = max_slope.max(seg.slope);
    }

    let lake_dim = hydro.lake_dim();
    let mut lake_cells = 0usize;
    let mut lake_min_y = f32::INFINITY;
    let mut lake_max_y = f32::NEG_INFINITY;
    for cz in 0..lake_dim {
        for cx in 0..lake_dim {
            if let Some(wy) = hydro.lake_water_y_at_cell(cx, cz) {
                lake_cells += 1;
                lake_min_y = lake_min_y.min(wy);
                lake_max_y = lake_max_y.max(wy);
            }
        }
    }
    let lake_pct = if lake_dim > 0 {
        (lake_cells as f64) * 100.0 / ((lake_dim * lake_dim) as f64)
    } else {
        0.0
    };
    println!(
        "rivers:           segments={}, total_len={:.1} km, max_ch_w={:.1} m, max_val_w={:.1} m, max_slope={max_slope:.4}",
        river_segs.len(),
        total_len / 1000.0,
        max_ch_half * 2.0,
        max_val_half * 2.0,
    );
    if lake_cells > 0 {
        println!(
            "lakes:            cells={lake_cells} ({lake_pct:.2}%), water_y=[{lake_min_y:.1}, {lake_max_y:.1}] m"
        );
    } else {
        println!("lakes:            none");
    }

    let wt_cells = world_gen.water_table().cells();
    if !wt_cells.is_empty() {
        let mut wt_min = f32::INFINITY;
        let mut wt_max = f32::NEG_INFINITY;
        let mut wt_sum = 0.0_f64;
        for &raw in wt_cells {
            let y = f32::from(raw) * 0.1;
            wt_min = wt_min.min(y);
            wt_max = wt_max.max(y);
            wt_sum += f64::from(y);
        }
        println!(
            "water_table:      cells={}, range=[{wt_min:.1}, {wt_max:.1}] m, mean={:.1} m",
            wt_cells.len(),
            wt_sum / (wt_cells.len() as f64)
        );
    }
}

fn print_elevation_and_materials(loaded: &LoadedWorld) {
    let world_gen = &loaded.generator;
    let cfg = world_gen.config();
    let sample_n = 128usize;
    let half = f64::from(cfg.world_size_meters) * 0.5;
    let step = f64::from(cfg.world_size_meters) / (sample_n as f64);
    let samples: Vec<(f32, f32, f32, &'static str)> = (0..(sample_n * sample_n))
        .into_par_iter()
        .map(|idx| {
            let ix = idx % sample_n;
            let iz = idx / sample_n;
            let x = -half + (ix as f64 + 0.5) * step;
            let z = -half + (iz as f64 + 0.5) * step;
            let terrain = world_gen.sample_terrain(x, z);
            let carved = terrain.carve.carved_surface_y;
            let gw = world_gen.sample_groundwater_y(x, z);
            let traits = world_gen.sample_traits(x, z, carved, gw);
            let prov = traits.rock_province;
            let top_name = estimate_surface_material(world_gen, x, z, &terrain, gw, &traits, prov);
            (
                terrain.push.bedrock_y,
                terrain.push.surface_y,
                carved,
                top_name,
            )
        })
        .collect();

    let mut bed_vals: Vec<f32> = samples.iter().map(|s| s.0).collect();
    let mut uncarved_vals: Vec<f32> = samples.iter().map(|s| s.1).collect();
    let mut carved_vals: Vec<f32> = samples.iter().map(|s| s.2).collect();
    bed_vals.sort_by(f32::total_cmp);
    uncarved_vals.sort_by(f32::total_cmp);
    carved_vals.sort_by(f32::total_cmp);

    let ocean_count = carved_vals.iter().filter(|&&y| y < 0.0).count();
    let ocean_pct = (ocean_count as f64) * 100.0 / (carved_vals.len() as f64);
    println!(
        "bedrock_y ({}k): min={:.1}, p05={:.1}, p50={:.1}, p95={:.1}, max={:.1} m",
        samples.len() / 1000,
        pct(&bed_vals, 0.0),
        pct(&bed_vals, 0.05),
        pct(&bed_vals, 0.50),
        pct(&bed_vals, 0.95),
        pct(&bed_vals, 1.0),
    );
    println!(
        "uncarved_y:       min={:.1}, p05={:.1}, p50={:.1}, p95={:.1}, max={:.1} m",
        pct(&uncarved_vals, 0.0),
        pct(&uncarved_vals, 0.05),
        pct(&uncarved_vals, 0.50),
        pct(&uncarved_vals, 0.95),
        pct(&uncarved_vals, 1.0),
    );
    println!(
        "carved_y:         min={:.1}, p05={:.1}, p50={:.1}, p95={:.1}, max={:.1} m (ocean<0m: {ocean_pct:.1}%)",
        pct(&carved_vals, 0.0),
        pct(&carved_vals, 0.05),
        pct(&carved_vals, 0.50),
        pct(&carved_vals, 0.95),
        pct(&carved_vals, 1.0),
    );

    let mut mat_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for &(_, _, _, name) in &samples {
        *mat_counts.entry(name).or_default() += 1;
    }
    print!("surface_mats:    ");
    for (i, (name, count)) in mat_counts.iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        let p = (*count as f64) * 100.0 / (samples.len() as f64);
        print!("{name}={p:.1}%");
    }
    println!();
}

fn pct(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

pub fn estimate_surface_material(
    world_gen: &markward_worldgen::WorldGenerator,
    x: f64,
    z: f64,
    terrain: &markward_worldgen::TerrainSample,
    gw: f32,
    traits: &markward_worldgen::SampledHeatmapTraits,
    province_id: u8,
) -> &'static str {
    let carved_y = terrain.carve.carved_surface_y;
    let bedrock_y = terrain.effective_bedrock_y;
    let slope = terrain.push.slope();
    let loose_thickness = terrain.push.loose_thickness;

    if terrain.carve.in_channel {
        if terrain.carve.river_slope > 0.015 {
            return "gravel";
        } else if terrain.carve.river_slope > 0.004 || traits.soil_sandiness > 0.52 {
            return "sand";
        }
        return "soil";
    }

    if terrain.carve.lake_water_y.is_some() {
        if slope > 0.22 {
            return "gravel";
        } else if traits.soil_sandiness > 0.48 {
            return "sand";
        }
        return "soil";
    }

    if (carved_y - bedrock_y) < 0.25 || loose_thickness < 0.25 {
        return world_gen
            .sample_bedrock(x, carved_y, z, terrain.push.strata_shift, province_id)
            .voxel_name();
    }

    if terrain.carve.on_shore {
        return if slope > 0.22 { "gravel" } else { "sand" };
    }
    if slope > 0.38 {
        return "gravel";
    }
    if carved_y < 20.0 && slope < 0.18 && traits.soil_sandiness > 0.68 && traits.peat_deposit < 0.35
    {
        return "sand";
    }

    let water_y = terrain.carve.lake_water_y.unwrap_or(if carved_y < 0.0 {
        0.0
    } else {
        f32::NEG_INFINITY
    });
    if carved_y > water_y + 0.5 && slope < 0.36 && traits.fertility > 0.15 && carved_y - gw > 0.2 {
        return "grass";
    }

    "soil"
}
