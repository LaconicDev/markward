use std::path::PathBuf;

use markward_sim::{CoastEdge, CoastMode, MAX_LOAD_RADIUS, MIN_LOAD_RADIUS};

#[derive(Debug, Clone)]
pub struct LaunchOptions {
    pub world_dir: PathBuf,
    pub world_dir_explicit: bool,
    pub new_world: bool,
    pub seed: Option<u64>,
    pub coast_mode: Option<CoastMode>,
    pub load_radius: Option<i32>,
    pub from_capture: Option<PathBuf>,
    pub pos: Option<[f64; 3]>,
    pub look_deg: Option<[f32; 2]>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            world_dir: PathBuf::from("world"),
            world_dir_explicit: false,
            new_world: false,
            seed: None,
            coast_mode: None,
            load_radius: None,
            from_capture: None,
            pos: None,
            look_deg: None,
        }
    }
}

pub fn usage() -> &'static str {
    concat!(
        "Usage: markward [OPTIONS]\n\n",
        "Options:\n",
        "  --new-world                 Recreate the world folder in place (random seed if --seed is omitted)\n",
        "  --seed <u64>                World generation seed (requires --new-world if world already exists)\n",
        "  --world-dir <path>          Saved world directory (default: world)\n",
        "  --radius <chunks>           Override LOD 0 radius in 16m chunks (2..=32, default: 8 / 128m; LOD 1=320m, LOD 2=1024m)\n",
        "  --coast <mode>              Coast mode: west | east | north | south | landlocked\n",
        "  --from-capture <path>       Spawn at a saved capture bundle's world, position, and look in Fly mode\n",
        "  --pos <x,y,z>               Spawn at explicit world coordinates (starts in Fly mode)\n",
        "  --look <yaw_deg,pitch_deg>  Initial camera yaw/pitch in degrees\n",
        "  -h, --help                  Show this help message"
    )
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<LaunchOptions>, String> {
    let mut options = LaunchOptions::default();
    let mut iter = args.into_iter();
    let _exe = iter.next();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--new-world" => options.new_world = true,
            "--seed" => {
                let val = next_value(&mut iter, "--seed")?;
                options.seed = Some(parse_seed(&val)?);
            }
            "--world-dir" => {
                let val = next_value(&mut iter, "--world-dir")?;
                options.world_dir = PathBuf::from(val);
                options.world_dir_explicit = true;
            }
            "--radius" => {
                let val = next_value(&mut iter, "--radius")?;
                options.load_radius = Some(parse_radius(&val)?);
            }
            "--coast" => {
                let val = next_value(&mut iter, "--coast")?;
                options.coast_mode = Some(parse_coast(&val)?);
            }
            "--from-capture" => {
                let val = next_value(&mut iter, "--from-capture")?;
                options.from_capture = Some(PathBuf::from(val));
            }
            "--pos" => {
                let val = next_value(&mut iter, "--pos")?;
                options.pos = Some(parse_vec3(&val)?);
            }
            "--look" => {
                let val = next_value(&mut iter, "--look")?;
                options.look_deg = Some(parse_vec2(&val)?);
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--seed=") {
                    options.seed = Some(parse_seed(val)?);
                } else if let Some(val) = arg.strip_prefix("--world-dir=") {
                    if val.is_empty() {
                        return Err("--world-dir requires a non-empty path".to_owned());
                    }
                    options.world_dir = PathBuf::from(val);
                    options.world_dir_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--radius=") {
                    options.load_radius = Some(parse_radius(val)?);
                } else if let Some(val) = arg.strip_prefix("--coast=") {
                    options.coast_mode = Some(parse_coast(val)?);
                } else if let Some(val) = arg.strip_prefix("--from-capture=") {
                    if val.is_empty() {
                        return Err("--from-capture requires a non-empty path".to_owned());
                    }
                    options.from_capture = Some(PathBuf::from(val));
                } else if let Some(val) = arg.strip_prefix("--pos=") {
                    options.pos = Some(parse_vec3(val)?);
                } else if let Some(val) = arg.strip_prefix("--look=") {
                    options.look_deg = Some(parse_vec2(val)?);
                } else {
                    return Err(format!("unknown argument '{arg}'"));
                }
            }
        }
    }

    Ok(Some(options))
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_seed(raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid --seed '{raw}': expected an unsigned 64-bit integer"))
}

fn parse_radius(raw: &str) -> Result<i32, String> {
    let radius = raw
        .parse::<i32>()
        .map_err(|_| format!("invalid --radius '{raw}': expected an integer"))?;
    if !(MIN_LOAD_RADIUS..=MAX_LOAD_RADIUS).contains(&radius) {
        return Err(format!(
            "invalid --radius '{raw}': must be in {MIN_LOAD_RADIUS}..={MAX_LOAD_RADIUS}"
        ));
    }
    Ok(radius)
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

fn parse_vec3(raw: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("invalid --pos '{raw}': expected x,y,z"));
    }
    let x = parts[0]
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid --pos x '{}'", parts[0]))?;
    let y = parts[1]
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid --pos y '{}'", parts[1]))?;
    let z = parts[2]
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid --pos z '{}'", parts[2]))?;
    Ok([x, y, z])
}

fn parse_vec2(raw: &str) -> Result<[f32; 2], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid --look '{raw}': expected yaw_deg,pitch_deg"
        ));
    }
    let yaw = parts[0]
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid --look yaw '{}'", parts[0]))?;
    let pitch = parts[1]
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid --look pitch '{}'", parts[1]))?;
    Ok([yaw, pitch])
}
