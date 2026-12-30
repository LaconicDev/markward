mod cli;
mod diff;
mod generate;
mod map;
mod palette;
mod point;
mod render_cmd;
mod slice;
mod summary;
mod triage;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use markward_core::VoxelRegistry;
use markward_sim::CaptureMeta;
use markward_worldgen::{WorldGenMaterials, WorldGenerator};

use crate::cli::{CaptureTarget, Command, CommonSourceArgs};

pub struct LoadedWorld {
    pub world_dir: PathBuf,
    pub generator: Arc<WorldGenerator>,
    pub registry: Arc<VoxelRegistry>,
    pub materials: WorldGenMaterials,
    pub texture_names: Vec<String>,
    pub textures_dir: PathBuf,
    pub capture: Option<CaptureMeta>,
    pub capture_dir: Option<PathBuf>,
}

impl LoadedWorld {
    pub fn load_world_dir(world_dir: &Path) -> Result<Self, String> {
        Self::load(&CommonSourceArgs {
            world_dir: Some(world_dir.to_path_buf()),
            from_capture: None,
        })
    }

    pub fn load(source: &CommonSourceArgs) -> Result<Self, String> {
        let (capture, capture_dir) = if let Some(cap_path) = source.from_capture.as_ref() {
            let (meta, meta_path) = CaptureMeta::load_from_path(cap_path)
                .map_err(|err| format!("failed to load capture {}: {err}", cap_path.display()))?;
            let dir = meta_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
            (Some(meta), Some(dir))
        } else {
            (None, None)
        };

        let world_dir = if let Some(dir) = source.world_dir.as_ref() {
            dir.clone()
        } else if let Some(cap) = capture.as_ref() {
            cap.world_dir.clone()
        } else {
            PathBuf::from("world")
        };

        let assets_dir = resolve_assets_dir();
        let materials_path = assets_dir.join("materials").join("voxels.ron");
        let loaded = VoxelRegistry::load_from_ron_file(&materials_path).map_err(|err| {
            format!(
                "failed to load voxel materials from {}: {err}",
                materials_path.display()
            )
        })?;
        let materials = WorldGenMaterials::from_registry(&loaded.registry)
            .map_err(|err| format!("missing worldgen material: {err}"))?;

        let generator = WorldGenerator::load_from_dir(&world_dir).map_err(|err| {
            format!(
                "failed to load saved world at '{}': {err}",
                world_dir.display()
            )
        })?;

        Ok(Self {
            world_dir,
            generator: Arc::new(generator),
            registry: Arc::new(loaded.registry),
            materials,
            texture_names: loaded.texture_names,
            textures_dir: assets_dir.join("textures"),
            capture,
            capture_dir,
        })
    }

    pub fn resolve_xz(
        &self,
        x: Option<f64>,
        z: Option<f64>,
        target: CaptureTarget,
    ) -> Result<(f64, f64, &'static str), String> {
        if let (Some(x), Some(z)) = (x, z) {
            return Ok((x, z, "explicit"));
        }
        if x.is_some() || z.is_some() {
            return Err("both --x and --z must be provided together".to_owned());
        }
        let Some(cap) = self.capture.as_ref() else {
            return Err("provide --x and --z, or --from-capture <path>".to_owned());
        };
        match target {
            CaptureTarget::Hit => {
                let hit = cap
                    .raycast_hit
                    .as_ref()
                    .ok_or_else(|| "capture has no raycast_hit; use --target camera".to_owned())?;
                Ok((hit.world_pos[0], hit.world_pos[2], "raycast_hit"))
            }
            CaptureTarget::Camera => Ok((cap.player_eye[0], cap.player_eye[2], "camera_eye")),
            CaptureTarget::Auto | CaptureTarget::Both => {
                if let Some(hit) = cap.raycast_hit.as_ref() {
                    Ok((hit.world_pos[0], hit.world_pos[2], "raycast_hit"))
                } else {
                    Ok((cap.player_eye[0], cap.player_eye[2], "camera_eye"))
                }
            }
        }
    }
}

fn resolve_assets_dir() -> PathBuf {
    let cwd_assets = PathBuf::from("assets");
    if cwd_assets.join("materials").join("voxels.ron").is_file() {
        return cwd_assets;
    }
    if let Ok(exe_path) = std::env::current_exe()
        && let Some(exe_dir) = exe_path.parent()
    {
        for ancestor in exe_dir.ancestors().take(4) {
            let candidate = ancestor.join("assets");
            if candidate.join("materials").join("voxels.ron").is_file() {
                return candidate;
            }
        }
    }
    cwd_assets
}

pub fn default_out_path(filename: &str) -> PathBuf {
    Path::new("debug").join("out").join(filename)
}

fn main() -> ExitCode {
    let command = match cli::parse_args(std::env::args()) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("Error: {err}\n\n{}", cli::top_usage());
            return ExitCode::FAILURE;
        }
    };

    let result = match command {
        Command::Help => {
            println!("{}", cli::top_usage());
            Ok(())
        }
        Command::Generate(args) => generate::run(&args),
        Command::Summary(args) => summary::run(&args),
        Command::Triage(args) => triage::run(&args),
        Command::Diff(args) => diff::run(&args),
        Command::Point(args) => point::run(&args),
        Command::Map(args) => map::run(&args),
        Command::Slice(args) => slice::run(&args),
        Command::Render(args) => render_cmd::run(&args),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
