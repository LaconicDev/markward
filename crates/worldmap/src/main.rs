mod cli;
mod render;

use std::fs;
use std::process;
use std::time::Instant;

use markward_worldgen::WorldGenerator;

use crate::cli::{MapSelection, ParseOutcome, RegionCrop};

fn main() {
    if let Err(err) = run() {
        eprintln!("markward-worldmap error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = match cli::parse_args(std::env::args())? {
        ParseOutcome::Help => {
            println!("{}", cli::usage());
            return Ok(());
        }
        ParseOutcome::Run(args) => args,
    };

    let t0 = Instant::now();
    let world_gen = WorldGenerator::load_from_dir(&args.world_dir).map_err(|err| {
        format!(
            "failed to load world from {}: {err}",
            args.world_dir.display()
        )
    })?;
    let seed = world_gen.config().seed;

    let bounds = render::compute_bounds(&world_gen, args.size, args.region);
    let sampled = render::sample_world(&world_gen, bounds);

    fs::create_dir_all(&args.out_dir).map_err(|err| {
        format!(
            "failed to create output directory {}: {err}",
            args.out_dir.display()
        )
    })?;

    let prefix = filename_prefix(seed, args.region);
    let w = sampled.bounds.width;
    let h = sampled.bounds.height;

    println!("world_dir:  {}", args.world_dir.display());
    println!("seed:       {seed}");
    println!(
        "bounds_x:   [{:.1}, {:.1}] m",
        sampled.bounds.min_x, sampled.bounds.max_x
    );
    println!(
        "bounds_z:   [{:.1}, {:.1}] m",
        sampled.bounds.min_z, sampled.bounds.max_z
    );
    println!(
        "resolution: {w}x{h} ({:.2} m/px)",
        sampled.bounds.m_per_px_x
    );
    println!("elev_range: [{:.1}, {:.1}] m", sampled.min_y, sampled.max_y);
    println!(
        "land_range: [{:.1}, {:.1}] m",
        sampled.land_min_y, sampled.land_max_y
    );

    if matches!(args.selection, MapSelection::Both | MapSelection::Topology) {
        let rgb = render::render_topology(&sampled, args.contour_interval_m);
        let path = args.out_dir.join(format!("{prefix}_topology.png"));
        image::save_buffer(&path, &rgb, w, h, image::ColorType::Rgb8)
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
        println!("saved:      {}", path.display());
    }

    if matches!(args.selection, MapSelection::Both | MapSelection::Surface) {
        let rgb = render::render_surface(&sampled);
        let path = args.out_dir.join(format!("{prefix}_surface.png"));
        image::save_buffer(&path, &rgb, w, h, image::ColorType::Rgb8)
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
        println!("saved:      {}", path.display());
    }

    println!("elapsed:    {:.2} s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn filename_prefix(seed: u64, region: Option<RegionCrop>) -> String {
    match region {
        Some(c) => format!(
            "seed_{seed}_x{}_z{}_r{}",
            c.x.round() as i64,
            c.z.round() as i64,
            c.radius.round() as i64
        ),
        None => format!("seed_{seed}"),
    }
}
