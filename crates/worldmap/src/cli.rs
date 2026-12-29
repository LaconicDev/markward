use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapSelection {
    Both,
    Topology,
    Surface,
}

#[derive(Debug, Clone, Copy)]
pub struct RegionCrop {
    pub x: f64,
    pub z: f64,
    pub radius: f64,
}

#[derive(Debug, Clone)]
pub struct Args {
    pub world_dir: PathBuf,
    pub out_dir: PathBuf,
    pub size: u32,
    pub selection: MapSelection,
    pub contour_interval_m: f32,
    pub region: Option<RegionCrop>,
}

pub enum ParseOutcome {
    Run(Args),
    Help,
}

pub fn usage() -> &'static str {
    concat!(
        "Usage: markward-worldmap [OPTIONS]\n\n",
        "Generates pure-map PNGs (topology and top-layer surface/water/river maps)\n",
        "for a saved Markward world.\n\n",
        "Options:\n",
        "  --world-dir <path>         Saved world directory (default: world)\n",
        "  --out-dir <path>           Output directory (default: debug/maps)\n",
        "  --size <px>                Output image resolution, clamped 128..=8192 (default: 4096)\n",
        "  --only topology|surface    Generate only one map instead of both\n",
        "  --contours <meters>        Contour interval in meters, 0 disables (default: 50)\n",
        "  --x <meters>               Region crop center X (requires --radius)\n",
        "  --z <meters>               Region crop center Z (requires --radius)\n",
        "  --radius <meters>          Region crop half-extent in meters\n",
        "  -h, --help                 Show this help message"
    )
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<ParseOutcome, String> {
    let mut world_dir = PathBuf::from("world");
    let mut out_dir = PathBuf::from("debug/maps");
    let mut size: u32 = 4096;
    let mut selection = MapSelection::Both;
    let mut contour_interval_m: f32 = 50.0;
    let mut region_x: Option<f64> = None;
    let mut region_z: Option<f64> = None;
    let mut region_radius: Option<f64> = None;

    let raw: Vec<String> = args.into_iter().skip(1).collect();
    let mut idx = 0;
    while idx < raw.len() {
        let arg = &raw[idx];
        match arg.as_str() {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--world-dir" => {
                world_dir = PathBuf::from(next_val(&raw, &mut idx, "--world-dir")?);
            }
            "--out-dir" => {
                out_dir = PathBuf::from(next_val(&raw, &mut idx, "--out-dir")?);
            }
            "--size" => {
                size = parse_u32(next_val(&raw, &mut idx, "--size")?, "--size")?.clamp(128, 8192);
            }
            "--only" => {
                selection = parse_selection(next_val(&raw, &mut idx, "--only")?)?;
            }
            "--contours" => {
                contour_interval_m =
                    parse_f32(next_val(&raw, &mut idx, "--contours")?, "--contours")?;
            }
            "--x" => {
                region_x = Some(parse_f64(next_val(&raw, &mut idx, "--x")?, "--x")?);
            }
            "--z" => {
                region_z = Some(parse_f64(next_val(&raw, &mut idx, "--z")?, "--z")?);
            }
            "--radius" => {
                region_radius = Some(parse_f64(
                    next_val(&raw, &mut idx, "--radius")?,
                    "--radius",
                )?);
            }
            _ => {
                if let Some(val) = arg.strip_prefix("--world-dir=") {
                    world_dir = PathBuf::from(non_empty(val, "--world-dir")?);
                } else if let Some(val) = arg.strip_prefix("--out-dir=") {
                    out_dir = PathBuf::from(non_empty(val, "--out-dir")?);
                } else if let Some(val) = arg.strip_prefix("--size=") {
                    size = parse_u32(val, "--size")?.clamp(128, 8192);
                } else if let Some(val) = arg.strip_prefix("--only=") {
                    selection = parse_selection(val)?;
                } else if let Some(val) = arg.strip_prefix("--contours=") {
                    contour_interval_m = parse_f32(val, "--contours")?;
                } else if let Some(val) = arg.strip_prefix("--x=") {
                    region_x = Some(parse_f64(val, "--x")?);
                } else if let Some(val) = arg.strip_prefix("--z=") {
                    region_z = Some(parse_f64(val, "--z")?);
                } else if let Some(val) = arg.strip_prefix("--radius=") {
                    region_radius = Some(parse_f64(val, "--radius")?);
                } else {
                    return Err(format!("unknown option '{arg}'"));
                }
            }
        }
        idx += 1;
    }

    let region = if region_x.is_some() || region_z.is_some() || region_radius.is_some() {
        let radius = region_radius.ok_or("--x/--z region crop requires --radius <meters>")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err("--radius must be a positive finite number".to_owned());
        }
        Some(RegionCrop {
            x: region_x.unwrap_or(0.0),
            z: region_z.unwrap_or(0.0),
            radius,
        })
    } else {
        None
    };

    Ok(ParseOutcome::Run(Args {
        world_dir,
        out_dir,
        size,
        selection,
        contour_interval_m,
        region,
    }))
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

fn parse_selection(raw: &str) -> Result<MapSelection, String> {
    match raw.to_ascii_lowercase().as_str() {
        "topology" => Ok(MapSelection::Topology),
        "surface" => Ok(MapSelection::Surface),
        _ => Err(format!(
            "invalid --only '{raw}': expected topology or surface"
        )),
    }
}

fn parse_u32(raw: &str, flag: &str) -> Result<u32, String> {
    raw.parse::<u32>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected unsigned integer"))
}

fn parse_f32(raw: &str, flag: &str) -> Result<f32, String> {
    raw.parse::<f32>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected float"))
}

fn parse_f64(raw: &str, flag: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .map_err(|_| format!("invalid {flag} '{raw}': expected float"))
}
