use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use markward_worldgen::CoastMode;
use serde::{Deserialize, Serialize};

use crate::player::PlayerMoveMode;
use crate::raycast::RaycastHit;

pub const CAPTURE_FORMAT_VERSION: u32 = 1;
pub const CAPTURE_META_FILE: &str = "capture.ron";
pub const CAPTURE_SCREENSHOT_FILE: &str = "screenshot.png";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureMeta {
    pub format_version: u32,
    pub world_dir: PathBuf,
    pub seed: u64,
    pub coast_mode: CoastMode,
    pub world_size_meters: u32,
    pub load_radius: i32,
    pub player_feet: [f64; 3],
    pub player_eye: [f64; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_radians: f32,
    pub move_mode: PlayerMoveMode,
    pub grounded: bool,
    pub window_size: [u32; 2],
    pub raycast_hit: Option<RaycastHit>,
    pub loaded_columns: usize,
    pub loaded_sim_chunks: usize,
    pub loaded_gpu_chunks: usize,
    pub note: Option<String>,
}

#[derive(Debug)]
pub enum CaptureError {
    Io(std::io::Error),
    RonParse(ron::error::SpannedError),
    RonSerialize(ron::Error),
    UnsupportedVersion(u32),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "capture I/O error: {err}"),
            Self::RonParse(err) => write!(f, "failed to parse capture RON: {err}"),
            Self::RonSerialize(err) => write!(f, "failed to serialize capture RON: {err}"),
            Self::UnsupportedVersion(version) => write!(
                f,
                "unsupported capture format version {version} (expected {CAPTURE_FORMAT_VERSION})"
            ),
        }
    }
}

impl std::error::Error for CaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::RonParse(err) => Some(err),
            Self::RonSerialize(err) => Some(err),
            Self::UnsupportedVersion(_) => None,
        }
    }
}

impl From<std::io::Error> for CaptureError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ron::error::SpannedError> for CaptureError {
    fn from(err: ron::error::SpannedError) -> Self {
        Self::RonParse(err)
    }
}

impl From<ron::Error> for CaptureError {
    fn from(err: ron::Error) -> Self {
        Self::RonSerialize(err)
    }
}

impl CaptureMeta {
    pub fn save_to_file(&self, path: &Path) -> Result<(), CaptureError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let encoded = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        fs::write(path, encoded)?;
        Ok(())
    }

    pub fn load_from_path(path: &Path) -> Result<(Self, PathBuf), CaptureError> {
        let meta_path = if path.is_dir() {
            path.join(CAPTURE_META_FILE)
        } else {
            path.to_path_buf()
        };
        let raw = fs::read_to_string(&meta_path)?;
        let meta: Self = ron::from_str(&raw)?;
        if meta.format_version != CAPTURE_FORMAT_VERSION {
            return Err(CaptureError::UnsupportedVersion(meta.format_version));
        }
        Ok((meta, meta_path))
    }
}

pub fn format_capture_timestamp() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}{month:02}{day:02}_{hour:02}{minute:02}{second:02}_{millis:03}")
}

pub fn create_unique_capture_dir(base_dir: &Path) -> std::io::Result<PathBuf> {
    fs::create_dir_all(base_dir)?;
    let stamp = format_capture_timestamp();
    let primary = base_dir.join(&stamp);
    if !primary.exists() {
        fs::create_dir_all(&primary)?;
        return Ok(primary);
    }
    for idx in 1..10_000u32 {
        let candidate = base_dir.join(format!("{stamp}_{idx}"));
        if !candidate.exists() {
            fs::create_dir_all(&candidate)?;
            return Ok(candidate);
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique capture directory",
    ))
}

const fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m, d)
}
