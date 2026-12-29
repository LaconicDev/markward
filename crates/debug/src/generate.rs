use std::time::Instant;

use markward_sim::{WorldOpenOptions, open_or_create_world};

use crate::cli::GenerateArgs;

pub fn run(args: &GenerateArgs) -> Result<(), String> {
    let started = Instant::now();
    let options = WorldOpenOptions {
        world_dir: args.world_dir.clone(),
        new_world: true,
        seed: args.seed,
        coast_mode: args.coast_mode,
    };

    let outcome = open_or_create_world(&options).map_err(|err| {
        format!(
            "failed to generate world at '{}': {err}",
            args.world_dir.display()
        )
    })?;

    let cfg = outcome.generator.config();
    let rivers = outcome.generator.hydrology().segments().len();
    let push_segments = outcome.generator.push_array().segments().len();

    println!(
        "Generated world at '{}' in {:.2?} (seed={}, coast={:?}, size={}x{}m, push_segments={}, rivers={})",
        args.world_dir.display(),
        started.elapsed(),
        cfg.seed,
        cfg.coast_mode,
        cfg.world_size_meters,
        cfg.world_size_meters,
        push_segments,
        rivers
    );

    Ok(())
}
