use std::path::PathBuf;

use markward_sim::{CoastEdge, CoastMode};

pub const DEFAULT_GENERATE_WORLD_DIR: &str = "target/debug_world";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureTarget {
    Auto,
    Hit,
    Camera,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Png,
    Ascii,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceAxis {
    Auto,
    X,
    Z,
    Ray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapLayer {
    Composite,
    Elevation,
    Bedrock,
    CarveDepth,
    Slope,
    LooseThickness,
    StrataShift,
    Hydrology,
    WaterTable,
    WaterDepth,
    Geology,
    Sandiness,
    Clay,
    Peat,
    Fertility,
    Moisture,
    Materials,
}

impl MapLayer {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "composite" => Ok(Self::Composite),
            "elevation" => Ok(Self::Elevation),
            "bedrock" => Ok(Self::Bedrock),
            "carve-depth" | "carve_depth" => Ok(Self::CarveDepth),
            "slope" => Ok(Self::Slope),
            "loose-thickness" | "loose_thickness" => Ok(Self::LooseThickness),
            "strata-shift" | "strata_shift" => Ok(Self::StrataShift),
            "hydrology" => Ok(Self::Hydrology),
            "water-table" | "water_table" => Ok(Self::WaterTable),
            "water-depth" | "water_depth" => Ok(Self::WaterDepth),
            "geology" => Ok(Self::Geology),
            "sandiness" => Ok(Self::Sandiness),
            "clay" => Ok(Self::Clay),
            "peat" => Ok(Self::Peat),
            "fertility" => Ok(Self::Fertility),
            "moisture" => Ok(Self::Moisture),
            "materials" => Ok(Self::Materials),
            _ => Err(format!("unknown --layer '{raw}'")),
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Composite => "composite",
            Self::Elevation => "elevation",
            Self::Bedrock => "bedrock",
            Self::CarveDepth => "carve-depth",
            Self::Slope => "slope",
            Self::LooseThickness => "loose-thickness",
            Self::StrataShift => "strata-shift",
            Self::Hydrology => "hydrology",
            Self::WaterTable => "water-table",
            Self::WaterDepth => "water-depth",
            Self::Geology => "geology",
            Self::Sandiness => "sandiness",
            Self::Clay => "clay",
            Self::Peat => "peat",
            Self::Fertility => "fertility",
            Self::Moisture => "moisture",
            Self::Materials => "materials",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CommonSourceArgs {
    pub world_dir: Option<PathBuf>,
    pub from_capture: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct SummaryArgs {
    pub world_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct PointArgs {
    pub source: CommonSourceArgs,
    pub x: Option<f64>,
    pub z: Option<f64>,
    pub target: CaptureTarget,
    pub y_window: i32,
}

#[derive(Debug, Clone)]
pub struct MapArgs {
    pub source: CommonSourceArgs,
    pub layer: MapLayer,
    pub x: Option<f64>,
    pub z: Option<f64>,
    pub target: CaptureTarget,
    pub radius: f64,
    pub whole_world: bool,
    pub size: Option<u32>,
    pub step: Option<f64>,
    pub format: OutputFormat,
    pub chunk_grid: bool,
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct SliceArgs {
    pub source: CommonSourceArgs,
    pub x: Option<f64>,
    pub z: Option<f64>,
    pub target: CaptureTarget,
    pub axis: SliceAxis,
    pub yaw_deg: Option<f32>,
    pub length: f64,
    pub y_min: Option<f32>,
    pub y_max: Option<f32>,
    pub format: OutputFormat,
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct TriageArgs {
    pub source: CommonSourceArgs,
    pub x: Option<f64>,
    pub z: Option<f64>,
    pub target: CaptureTarget,
    pub axis: SliceAxis,
    pub yaw_deg: Option<f32>,
    pub length: f64,
    pub y_window: i32,
}

#[derive(Debug, Clone)]
pub struct DiffArgs {
    pub from_capture: Option<PathBuf>,
    pub world_a: Option<PathBuf>,
    pub world_b: PathBuf,
    pub x: Option<f64>,
    pub z: Option<f64>,
    pub target: CaptureTarget,
    pub y_window: i32,
}

#[derive(Debug, Clone)]
pub struct RenderArgs {
    pub source: CommonSourceArgs,
    pub pos: Option<[f64; 3]>,
    pub look_deg: Option<[f32; 2]>,
    pub fov_deg: Option<f32>,
    pub radius: Option<i32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub crosshair: bool,
    pub compare: bool,
    pub full_res: bool,
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct GenerateArgs {
    pub world_dir: PathBuf,
    pub seed: Option<u64>,
    pub coast_mode: Option<CoastMode>,
}

#[derive(Debug, Clone)]
pub enum Command {
    Help,
    Generate(GenerateArgs),
    Summary(SummaryArgs),
    Triage(TriageArgs),
    Diff(DiffArgs),
    Point(PointArgs),
    Map(MapArgs),
    Slice(SliceArgs),
    Render(RenderArgs),
}

pub fn top_usage() -> &'static str {
    concat!(
        "Usage: markward-debug <COMMAND> [OPTIONS]\n\n",
        "Commands:\n",
        "  triage    Compact 1-shot capture/point digest + ASCII ray slice\n",
        "  diff      Compare analytical layers and voxel column between two worlds\n",
        "  generate  Generate and save a new world headlessly (default dir: target/debug_world)\n",
        "  summary   Whole-world overview and layer statistics\n",
        "  point     Full vertical layer breakdown at a world point or capture\n",
        "  map       Top-down 2D layer visualization (PNG and/or ASCII)\n",
        "  slice     Vertical 2D cross-section with synthesized voxels and analytical curves\n",
        "  render    Headless offscreen wgpu re-render from a capture or explicit pose\n\n",
        "Run 'markward-debug <COMMAND> --help' for command-specific options."
    )
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut iter = args.into_iter();
    let _exe = iter.next();
    let Some(cmd) = iter.next() else {
        return Ok(Command::Help);
    };
    let rest: Vec<String> = iter.collect();
    match cmd.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "triage" => parse_triage(&rest),
        "diff" => parse_diff(&rest),
        "generate" => parse_generate(&rest),
        "summary" => parse_summary(&rest),
        "point" => parse_point(&rest),
        "map" => parse_map(&rest),
        "slice" => parse_slice(&rest),
        "render" => parse_render(&rest),
        _ => Err(format!("unknown command '{cmd}'")),
    }
}

fn parse_triage(args: &[String]) -> Result<Command, String> {
    let mut parsed = TriageArgs {
        source: CommonSourceArgs {
            world_dir: None,
            from_capture: None,
        },
        x: None,
        z: None,
        target: CaptureTarget::Auto,
        axis: SliceAxis::Auto,
        yaw_deg: None,
        length: 48.0,
        y_window: 6,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug triage [--world-dir <path>] [--from-capture <path>] [--x <f64> --z <f64>] [--target auto|hit|camera] [--axis auto|x|z|ray] [--yaw <deg>] [--length <m>] [--y-window <voxels>]"
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.source.world_dir =
                    Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            "--from-capture" => {
                parsed.source.from_capture =
                    Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--x" => parsed.x = Some(parse_f64(next_val(args, &mut idx, "--x")?, "--x")?),
            "--z" => parsed.z = Some(parse_f64(next_val(args, &mut idx, "--z")?, "--z")?),
            "--target" => parsed.target = parse_target(next_val(args, &mut idx, "--target")?)?,
            "--axis" => parsed.axis = parse_axis(next_val(args, &mut idx, "--axis")?)?,
            "--yaw" => {
                parsed.yaw_deg = Some(parse_f32(next_val(args, &mut idx, "--yaw")?, "--yaw")?);
            }
            "--length" => {
                parsed.length = parse_f64(next_val(args, &mut idx, "--length")?, "--length")?;
            }
            "--y-window" => {
                parsed.y_window = parse_i32(next_val(args, &mut idx, "--y-window")?, "--y-window")?;
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.source.world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    parsed.source.from_capture =
                        Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    parsed.x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    parsed.z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    parsed.target = parse_target(val)?;
                } else if let Some(val) = arg.strip_prefix("--axis=") {
                    parsed.axis = parse_axis(val)?;
                } else if let Some(val) = arg.strip_prefix("--yaw=") {
                    parsed.yaw_deg = Some(parse_f32(val, "--yaw")?);
                } else if let Some(val) = arg.strip_prefix("--length=") {
                    parsed.length = parse_f64(val, "--length")?;
                } else if let Some(val) = arg.strip_prefix("--y-window=") {
                    parsed.y_window = parse_i32(val, "--y-window")?;
                } else {
                    return Err(format!("unknown option '{arg}' for triage"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Triage(parsed))
}

fn parse_diff(args: &[String]) -> Result<Command, String> {
    let mut from_capture = None;
    let mut world_a = None;
    let mut world_b = None;
    let mut x = None;
    let mut z = None;
    let mut target = CaptureTarget::Auto;
    let mut y_window = 12;

    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug diff --world-b <path> [--world-a <path>] [--from-capture <path>] [--x <f64> --z <f64>] [--target auto|hit|camera] [--y-window <voxels>]"
                );
                return Ok(Command::Help);
            }
            "--from-capture" => {
                from_capture = Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--world-a" => {
                world_a = Some(PathBuf::from(next_val(args, &mut idx, "--world-a")?));
            }
            "--world-b" => {
                world_b = Some(PathBuf::from(next_val(args, &mut idx, "--world-b")?));
            }
            "--x" => x = Some(parse_f64(next_val(args, &mut idx, "--x")?, "--x")?),
            "--z" => z = Some(parse_f64(next_val(args, &mut idx, "--z")?, "--z")?),
            "--target" => target = parse_target(next_val(args, &mut idx, "--target")?)?,
            "--y-window" => {
                y_window = parse_i32(next_val(args, &mut idx, "--y-window")?, "--y-window")?;
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--from-capture=") {
                    from_capture = Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--world-a=") {
                    world_a = Some(PathBuf::from(non_empty(val, "--world-a")?));
                } else if let Some(val) = arg.strip_prefix("--world-b=") {
                    world_b = Some(PathBuf::from(non_empty(val, "--world-b")?));
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    target = parse_target(val)?;
                } else if let Some(val) = arg.strip_prefix("--y-window=") {
                    y_window = parse_i32(val, "--y-window")?;
                } else {
                    return Err(format!("unknown option '{arg}' for diff"));
                }
            }
        }
        idx += 1;
    }

    let Some(world_b) = world_b else {
        return Err("diff requires --world-b <path>".to_owned());
    };

    Ok(Command::Diff(DiffArgs {
        from_capture,
        world_a,
        world_b,
        x,
        z,
        target,
        y_window,
    }))
}

fn parse_generate(args: &[String]) -> Result<Command, String> {
    let mut parsed = GenerateArgs {
        world_dir: PathBuf::from(DEFAULT_GENERATE_WORLD_DIR),
        seed: None,
        coast_mode: None,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug generate [--world-dir <path>] [--seed <u64>] [--coast west|east|north|south|landlocked]\n\nGenerates and saves a fresh world headlessly (default --world-dir: target/debug_world). Random seed if --seed is omitted."
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.world_dir = PathBuf::from(next_val(args, &mut idx, "--world-dir")?);
            }
            "--seed" => {
                parsed.seed = Some(parse_u64(next_val(args, &mut idx, "--seed")?, "--seed")?);
            }
            "--coast" => {
                parsed.coast_mode = Some(parse_coast(next_val(args, &mut idx, "--coast")?)?);
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.world_dir = PathBuf::from(non_empty(val, "--world-dir")?);
                } else if let Some(val) = arg.strip_prefix("--seed=") {
                    parsed.seed = Some(parse_u64(val, "--seed")?);
                } else if let Some(val) = arg.strip_prefix("--coast=") {
                    parsed.coast_mode = Some(parse_coast(val)?);
                } else {
                    return Err(format!("unknown option '{arg}' for generate"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Generate(parsed))
}

fn parse_summary(args: &[String]) -> Result<Command, String> {
    let mut world_dir = None;
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug summary [--world-dir <path>]\n\nPrints whole-world config, PushArray, elevation, hydrology, water table, geology, and surface material stats."
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                world_dir = Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else {
                    return Err(format!("unknown option '{arg}' for summary"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Summary(SummaryArgs { world_dir }))
}

fn parse_point(args: &[String]) -> Result<Command, String> {
    let mut parsed = PointArgs {
        source: CommonSourceArgs {
            world_dir: None,
            from_capture: None,
        },
        x: None,
        z: None,
        target: CaptureTarget::Auto,
        y_window: 16,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug point [--world-dir <path>] [--from-capture <path>] [--x <f64> --z <f64>] [--target auto|hit|camera|both] [--y-window <voxels>]"
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.source.world_dir =
                    Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            "--from-capture" => {
                parsed.source.from_capture =
                    Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--x" => parsed.x = Some(parse_f64(next_val(args, &mut idx, "--x")?, "--x")?),
            "--z" => parsed.z = Some(parse_f64(next_val(args, &mut idx, "--z")?, "--z")?),
            "--target" => parsed.target = parse_target(next_val(args, &mut idx, "--target")?)?,
            "--y-window" => {
                parsed.y_window = parse_i32(next_val(args, &mut idx, "--y-window")?, "--y-window")?;
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.source.world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    parsed.source.from_capture =
                        Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    parsed.x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    parsed.z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    parsed.target = parse_target(val)?;
                } else if let Some(val) = arg.strip_prefix("--y-window=") {
                    parsed.y_window = parse_i32(val, "--y-window")?;
                } else {
                    return Err(format!("unknown option '{arg}' for point"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Point(parsed))
}

fn parse_map(args: &[String]) -> Result<Command, String> {
    let mut parsed = MapArgs {
        source: CommonSourceArgs {
            world_dir: None,
            from_capture: None,
        },
        layer: MapLayer::Composite,
        x: None,
        z: None,
        target: CaptureTarget::Auto,
        radius: 256.0,
        whole_world: false,
        size: None,
        step: None,
        format: OutputFormat::Png,
        chunk_grid: false,
        out: None,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug map [--layer <name>] [--world-dir <path>] [--from-capture <path>] [--x <f64> --z <f64>] [--target auto|hit|camera] [--radius <m>] [--whole-world] [--size <px>] [--step <m>] [--format png|ascii|both] [--chunk-grid] [--out <path>]\n\nLayers: composite, elevation, bedrock, carve-depth, slope, loose-thickness, strata-shift, hydrology, water-table, water-depth, geology, sandiness, clay, peat, fertility, moisture, materials"
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.source.world_dir =
                    Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            "--from-capture" => {
                parsed.source.from_capture =
                    Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--layer" => parsed.layer = MapLayer::parse(next_val(args, &mut idx, "--layer")?)?,
            "--x" => parsed.x = Some(parse_f64(next_val(args, &mut idx, "--x")?, "--x")?),
            "--z" => parsed.z = Some(parse_f64(next_val(args, &mut idx, "--z")?, "--z")?),
            "--target" => parsed.target = parse_target(next_val(args, &mut idx, "--target")?)?,
            "--radius" => {
                parsed.radius = parse_f64(next_val(args, &mut idx, "--radius")?, "--radius")?;
            }
            "--whole-world" => parsed.whole_world = true,
            "--size" => {
                parsed.size = Some(parse_u32(next_val(args, &mut idx, "--size")?, "--size")?);
            }
            "--step" => {
                parsed.step = Some(parse_f64(next_val(args, &mut idx, "--step")?, "--step")?);
            }
            "--format" => parsed.format = parse_format(next_val(args, &mut idx, "--format")?)?,
            "--chunk-grid" => parsed.chunk_grid = true,
            "--out" => parsed.out = Some(PathBuf::from(next_val(args, &mut idx, "--out")?)),
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.source.world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    parsed.source.from_capture =
                        Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--layer=") {
                    parsed.layer = MapLayer::parse(val)?;
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    parsed.x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    parsed.z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    parsed.target = parse_target(val)?;
                } else if let Some(val) = arg.strip_prefix("--radius=") {
                    parsed.radius = parse_f64(val, "--radius")?;
                } else if let Some(val) = arg.strip_prefix("--size=") {
                    parsed.size = Some(parse_u32(val, "--size")?);
                } else if let Some(val) = arg.strip_prefix("--step=") {
                    parsed.step = Some(parse_f64(val, "--step")?);
                } else if let Some(val) = arg.strip_prefix("--format=") {
                    parsed.format = parse_format(val)?;
                } else if let Some(val) = arg.strip_prefix("--out=") {
                    parsed.out = Some(PathBuf::from(non_empty(val, "--out")?));
                } else {
                    return Err(format!("unknown option '{arg}' for map"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Map(parsed))
}

fn parse_slice(args: &[String]) -> Result<Command, String> {
    let mut parsed = SliceArgs {
        source: CommonSourceArgs {
            world_dir: None,
            from_capture: None,
        },
        x: None,
        z: None,
        target: CaptureTarget::Auto,
        axis: SliceAxis::Auto,
        yaw_deg: None,
        length: 64.0,
        y_min: None,
        y_max: None,
        format: OutputFormat::Both,
        out: None,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug slice [--world-dir <path>] [--from-capture <path>] [--x <f64> --z <f64>] [--target auto|hit|camera] [--axis auto|x|z|ray] [--yaw <deg>] [--length <m>] [--y-min <m>] [--y-max <m>] [--format ascii|png|both] [--out <path>]"
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.source.world_dir =
                    Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            "--from-capture" => {
                parsed.source.from_capture =
                    Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--x" => parsed.x = Some(parse_f64(next_val(args, &mut idx, "--x")?, "--x")?),
            "--z" => parsed.z = Some(parse_f64(next_val(args, &mut idx, "--z")?, "--z")?),
            "--target" => parsed.target = parse_target(next_val(args, &mut idx, "--target")?)?,
            "--axis" => parsed.axis = parse_axis(next_val(args, &mut idx, "--axis")?)?,
            "--yaw" => {
                parsed.yaw_deg = Some(parse_f32(next_val(args, &mut idx, "--yaw")?, "--yaw")?);
            }
            "--length" => {
                parsed.length = parse_f64(next_val(args, &mut idx, "--length")?, "--length")?;
            }
            "--y-min" => {
                parsed.y_min = Some(parse_f32(next_val(args, &mut idx, "--y-min")?, "--y-min")?);
            }
            "--y-max" => {
                parsed.y_max = Some(parse_f32(next_val(args, &mut idx, "--y-max")?, "--y-max")?);
            }
            "--format" => parsed.format = parse_format(next_val(args, &mut idx, "--format")?)?,
            "--out" => parsed.out = Some(PathBuf::from(next_val(args, &mut idx, "--out")?)),
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.source.world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    parsed.source.from_capture =
                        Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    parsed.x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    parsed.z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    parsed.target = parse_target(val)?;
                } else if let Some(val) = arg.strip_prefix("--axis=") {
                    parsed.axis = parse_axis(val)?;
                } else if let Some(val) = arg.strip_prefix("--yaw=") {
                    parsed.yaw_deg = Some(parse_f32(val, "--yaw")?);
                } else if let Some(val) = arg.strip_prefix("--length=") {
                    parsed.length = parse_f64(val, "--length")?;
                } else if let Some(val) = arg.strip_prefix("--y-min=") {
                    parsed.y_min = Some(parse_f32(val, "--y-min")?);
                } else if let Some(val) = arg.strip_prefix("--y-max=") {
                    parsed.y_max = Some(parse_f32(val, "--y-max")?);
                } else if let Some(val) = arg.strip_prefix("--format=") {
                    parsed.format = parse_format(val)?;
                } else if let Some(val) = arg.strip_prefix("--out=") {
                    parsed.out = Some(PathBuf::from(non_empty(val, "--out")?));
                } else {
                    return Err(format!("unknown option '{arg}' for slice"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Slice(parsed))
}

fn parse_render(args: &[String]) -> Result<Command, String> {
    let mut parsed = RenderArgs {
        source: CommonSourceArgs {
            world_dir: None,
            from_capture: None,
        },
        pos: None,
        look_deg: None,
        fov_deg: None,
        radius: None,
        width: None,
        height: None,
        crosshair: false,
        compare: false,
        full_res: false,
        out: None,
    };
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: markward-debug render [--world-dir <path>] [--from-capture <path>] [--pos <x,y,z>] [--look <yaw_deg,pitch_deg>] [--fov <deg>] [--radius <chunks>] [--width <px>] [--height <px>] [--crosshair] [--compare] [--full-res] [--out <path>]"
                );
                return Ok(Command::Help);
            }
            "--world-dir" => {
                parsed.source.world_dir =
                    Some(PathBuf::from(next_val(args, &mut idx, "--world-dir")?));
            }
            "--from-capture" => {
                parsed.source.from_capture =
                    Some(PathBuf::from(next_val(args, &mut idx, "--from-capture")?));
            }
            "--pos" => parsed.pos = Some(parse_vec3(next_val(args, &mut idx, "--pos")?)?),
            "--look" => parsed.look_deg = Some(parse_vec2(next_val(args, &mut idx, "--look")?)?),
            "--fov" => {
                parsed.fov_deg = Some(parse_f32(next_val(args, &mut idx, "--fov")?, "--fov")?);
            }
            "--radius" => {
                parsed.radius = Some(parse_i32(
                    next_val(args, &mut idx, "--radius")?,
                    "--radius",
                )?);
            }
            "--width" => {
                parsed.width = Some(parse_u32(next_val(args, &mut idx, "--width")?, "--width")?);
            }
            "--height" => {
                parsed.height = Some(parse_u32(
                    next_val(args, &mut idx, "--height")?,
                    "--height",
                )?);
            }
            "--crosshair" => parsed.crosshair = true,
            "--compare" => parsed.compare = true,
            "--full-res" => parsed.full_res = true,
            "--out" => parsed.out = Some(PathBuf::from(next_val(args, &mut idx, "--out")?)),
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    parsed.source.world_dir = Some(PathBuf::from(non_empty(val, "--world-dir")?));
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    parsed.source.from_capture =
                        Some(PathBuf::from(non_empty(val, "--from-capture")?));
                } else if let Some(val) = arg.strip_prefix("--pos=") {
                    parsed.pos = Some(parse_vec3(val)?);
                } else if let Some(val) = arg.strip_prefix("--look=") {
                    parsed.look_deg = Some(parse_vec2(val)?);
                } else if let Some(val) = arg.strip_prefix("--fov=") {
                    parsed.fov_deg = Some(parse_f32(val, "--fov")?);
                } else if let Some(val) = arg.strip_prefix("--radius=") {
                    parsed.radius = Some(parse_i32(val, "--radius")?);
                } else if let Some(val) = arg.strip_prefix("--width=") {
                    parsed.width = Some(parse_u32(val, "--width")?);
                } else if let Some(val) = arg.strip_prefix("--height=") {
                    parsed.height = Some(parse_u32(val, "--height")?);
                } else if let Some(val) = arg.strip_prefix("--out=") {
                    parsed.out = Some(PathBuf::from(non_empty(val, "--out")?));
                } else {
                    return Err(format!("unknown option '{arg}' for render"));
                }
            }
        }
        idx += 1;
    }
    Ok(Command::Render(parsed))
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn non_empty<'a>(val: &'a str, flag: &str) -> Result<&'a str, String> {
    if val.is_empty() {
        Err(format!("{flag} requires a non-empty value"))
    } else {
        Ok(val)
    }
}

fn parse_target(raw: &str) -> Result<CaptureTarget, String> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(CaptureTarget::Auto),
        "hit" => Ok(CaptureTarget::Hit),
        "camera" => Ok(CaptureTarget::Camera),
        "both" => Ok(CaptureTarget::Both),
        _ => Err(format!(
            "invalid --target '{raw}': expected auto, hit, camera, or both"
        )),
    }
}

fn parse_format(raw: &str) -> Result<OutputFormat, String> {
    match raw.to_ascii_lowercase().as_str() {
        "png" => Ok(OutputFormat::Png),
        "ascii" => Ok(OutputFormat::Ascii),
        "both" => Ok(OutputFormat::Both),
        _ => Err(format!(
            "invalid --format '{raw}': expected png, ascii, or both"
        )),
    }
}

fn parse_axis(raw: &str) -> Result<SliceAxis, String> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(SliceAxis::Auto),
        "x" => Ok(SliceAxis::X),
        "z" => Ok(SliceAxis::Z),
        "ray" => Ok(SliceAxis::Ray),
        _ => Err(format!(
            "invalid --axis '{raw}': expected auto, x, z, or ray"
        )),
    }
}

fn parse_f64(raw: &str, flag: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected float"))
}

fn parse_f32(raw: &str, flag: &str) -> Result<f32, String> {
    raw.parse::<f32>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected float"))
}

fn parse_i32(raw: &str, flag: &str) -> Result<i32, String> {
    raw.parse::<i32>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected integer"))
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected unsigned 64-bit integer"))
}

fn parse_coast(raw: &str) -> Result<CoastMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "west" => Ok(CoastMode::OceanEdge(CoastEdge::West)),
        "east" => Ok(CoastMode::OceanEdge(CoastEdge::East)),
        "north" => Ok(CoastMode::OceanEdge(CoastEdge::North)),
        "south" => Ok(CoastMode::OceanEdge(CoastEdge::South)),
        "landlocked" => Ok(CoastMode::Landlocked),
        _ => Err(format!(
            "invalid --coast '{raw}': expected west, east, north, south, or landlocked"
        )),
    }
}

fn parse_u32(raw: &str, flag: &str) -> Result<u32, String> {
    raw.parse::<u32>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected unsigned integer"))
}

fn parse_vec3(raw: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("invalid --pos '{raw}': expected x,y,z"));
    }
    Ok([
        parse_f64(parts[0].trim(), "--pos x")?,
        parse_f64(parts[1].trim(), "--pos y")?,
        parse_f64(parts[2].trim(), "--pos z")?,
    ])
}

fn parse_vec2(raw: &str) -> Result<[f32; 2], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid --look '{raw}': expected yaw_deg,pitch_deg"
        ));
    }
    Ok([
        parse_f32(parts[0].trim(), "--look yaw")?,
        parse_f32(parts[1].trim(), "--look pitch")?,
    ])
}
