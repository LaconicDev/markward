use std::fmt;
use std::fs;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::config::{ConfigError, WorldGenConfig};
use crate::geology::{Geology, GeologyData};
use crate::heatmaps::{HEATMAP_CELL_METERS, HeatmapCell, HeatmapGrid};
use crate::hydrology::{Hydrology, LAKE_CELL_METERS, RiverSegment, SpringSite};
use crate::push_array::{PushArray, PushSegment};
use crate::water_table::{WATER_TABLE_CELL_METERS, WaterTable};

pub const WORLD_FORMAT_VERSION: u32 = 5;

const META_FILE: &str = "meta.ron";
const GEOLOGY_FILE: &str = "geology.ron";
const PUSH_ARRAY_FILE: &str = "push_array.bin";
const HYDROLOGY_FILE: &str = "hydrology.bin";
const WATER_TABLE_FILE: &str = "water_table.bin";
const HEATMAPS_FILE: &str = "heatmaps.bin";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorldMetaRon {
    format_version: u32,
    config: WorldGenConfig,
}

#[derive(Debug)]
pub enum WorldStorageError {
    Io(std::io::Error),
    RonParse(ron::error::SpannedError),
    RonSerialize(ron::Error),
    UnsupportedFormatVersion(u32),
    InvalidBinarySize {
        file: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidConfig(ConfigError),
}

impl fmt::Display for WorldStorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "world storage I/O error: {err}"),
            Self::RonParse(err) => write!(f, "failed to parse world RON metadata: {err}"),
            Self::RonSerialize(err) => write!(f, "failed to serialize world RON metadata: {err}"),
            Self::UnsupportedFormatVersion(version) => write!(
                f,
                "unsupported world format version {version} (expected {WORLD_FORMAT_VERSION})"
            ),
            Self::InvalidBinarySize {
                file,
                expected,
                actual,
            } => write!(
                f,
                "invalid binary size for {file}: expected {expected} bytes, got {actual}"
            ),
            Self::InvalidConfig(err) => write!(f, "invalid saved world config: {err}"),
        }
    }
}

impl std::error::Error for WorldStorageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::RonParse(err) => Some(err),
            Self::RonSerialize(err) => Some(err),
            Self::InvalidConfig(err) => Some(err),
            Self::UnsupportedFormatVersion(_) | Self::InvalidBinarySize { .. } => None,
        }
    }
}

impl From<std::io::Error> for WorldStorageError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ron::error::SpannedError> for WorldStorageError {
    fn from(err: ron::error::SpannedError) -> Self {
        Self::RonParse(err)
    }
}

impl From<ron::Error> for WorldStorageError {
    fn from(err: ron::Error) -> Self {
        Self::RonSerialize(err)
    }
}

impl From<ConfigError> for WorldStorageError {
    fn from(err: ConfigError) -> Self {
        Self::InvalidConfig(err)
    }
}

pub fn save_world(
    dir: &Path,
    config: &WorldGenConfig,
    push_array: &PushArray,
    geology: &Geology,
    hydrology: &Hydrology,
    water_table: &WaterTable,
    heatmaps: &HeatmapGrid,
) -> Result<(), WorldStorageError> {
    fs::create_dir_all(dir)?;

    let meta = WorldMetaRon {
        format_version: WORLD_FORMAT_VERSION,
        config: config.clone(),
    };
    let pretty = ron::ser::PrettyConfig::default();
    let meta_str = ron::ser::to_string_pretty(&meta, pretty.clone())?;
    fs::write(dir.join(META_FILE), meta_str)?;

    let geology_str = ron::ser::to_string_pretty(geology.data(), pretty)?;
    fs::write(dir.join(GEOLOGY_FILE), geology_str)?;

    fs::write(
        dir.join(PUSH_ARRAY_FILE),
        bytemuck::cast_slice(push_array.segments()),
    )?;
    save_hydrology(&dir.join(HYDROLOGY_FILE), hydrology)?;
    fs::write(
        dir.join(WATER_TABLE_FILE),
        bytemuck::cast_slice(water_table.cells()),
    )?;
    fs::write(
        dir.join(HEATMAPS_FILE),
        bytemuck::cast_slice(heatmaps.cells()),
    )?;

    Ok(())
}

fn save_hydrology(path: &Path, hydrology: &Hydrology) -> Result<(), WorldStorageError> {
    let segs = hydrology.segments();
    let lakes = hydrology.lake_water_y_cells();
    let springs = hydrology.springs();
    let seg_bytes = bytemuck::cast_slice::<RiverSegment, u8>(segs);
    let lake_bytes = bytemuck::cast_slice::<i16, u8>(lakes);
    let spring_bytes = bytemuck::cast_slice::<SpringSite, u8>(springs);
    let mut buf = Vec::with_capacity(24 + seg_bytes.len() + lake_bytes.len() + spring_bytes.len());
    buf.extend_from_slice(&(segs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(lakes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(springs.len() as u64).to_le_bytes());
    buf.extend_from_slice(seg_bytes);
    buf.extend_from_slice(lake_bytes);
    buf.extend_from_slice(spring_bytes);
    fs::write(path, buf)?;
    Ok(())
}

pub fn load_world(
    dir: &Path,
) -> Result<
    (
        WorldGenConfig,
        PushArray,
        Geology,
        Hydrology,
        WaterTable,
        HeatmapGrid,
    ),
    WorldStorageError,
> {
    let meta_str = fs::read_to_string(dir.join(META_FILE))?;
    let meta: WorldMetaRon = ron::from_str(&meta_str)?;
    if meta.format_version != WORLD_FORMAT_VERSION {
        return Err(WorldStorageError::UnsupportedFormatVersion(
            meta.format_version,
        ));
    }
    meta.config.validate()?;

    let geology_str = fs::read_to_string(dir.join(GEOLOGY_FILE))?;
    let geology_data: GeologyData = ron::from_str(&geology_str)?;

    let segments: Vec<PushSegment> = read_pod_vec(
        &dir.join(PUSH_ARRAY_FILE),
        PUSH_ARRAY_FILE,
        meta.config.push_segment_count as usize,
    )?;

    let lake_dim = (meta.config.world_size_meters / LAKE_CELL_METERS).max(1) as usize;
    let (river_segments, lake_water_y, springs) =
        load_hydrology(&dir.join(HYDROLOGY_FILE), lake_dim * lake_dim)?;

    let wt_dim = (meta.config.world_size_meters / WATER_TABLE_CELL_METERS) as usize;
    let wt_cells: Vec<i16> = read_pod_vec(
        &dir.join(WATER_TABLE_FILE),
        WATER_TABLE_FILE,
        wt_dim * wt_dim,
    )?;

    let hm_dim = (meta.config.world_size_meters / HEATMAP_CELL_METERS) as usize;
    let hm_cells: Vec<HeatmapCell> =
        read_pod_vec(&dir.join(HEATMAPS_FILE), HEATMAPS_FILE, hm_dim * hm_dim)?;

    let world_size_meters = meta.config.world_size_meters as f32;
    let push_array = PushArray::from_segments(segments, &meta.config);
    let geology = Geology::from_data(geology_data, &meta.config);
    let hydrology = Hydrology::from_data(
        river_segments,
        lake_water_y,
        springs,
        world_size_meters,
        &push_array,
    );
    let water_table = WaterTable::from_cells(wt_cells, world_size_meters);
    let heatmaps = HeatmapGrid::from_cells(hm_cells, world_size_meters);

    Ok((
        meta.config,
        push_array,
        geology,
        hydrology,
        water_table,
        heatmaps,
    ))
}

type LoadedHydrology = (Vec<RiverSegment>, Vec<i16>, Vec<SpringSite>);

fn load_hydrology(
    path: &Path,
    expected_lake_len: usize,
) -> Result<LoadedHydrology, WorldStorageError> {
    let bytes = fs::read(path)?;
    if bytes.len() < 24 {
        return Err(WorldStorageError::InvalidBinarySize {
            file: HYDROLOGY_FILE,
            expected: 24,
            actual: bytes.len(),
        });
    }
    let seg_count = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let lake_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let spring_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let seg_bytes_len = seg_count * std::mem::size_of::<RiverSegment>();
    let lake_bytes_len = lake_len * std::mem::size_of::<i16>();
    let spring_bytes_len = spring_count * std::mem::size_of::<SpringSite>();
    let expected_total = 24 + seg_bytes_len + lake_bytes_len + spring_bytes_len;

    if bytes.len() != expected_total || lake_len != expected_lake_len {
        return Err(WorldStorageError::InvalidBinarySize {
            file: HYDROLOGY_FILE,
            expected: 24
                + seg_bytes_len
                + expected_lake_len * std::mem::size_of::<i16>()
                + spring_bytes_len,
            actual: bytes.len(),
        });
    }

    let mut segments = vec![RiverSegment::zeroed(); seg_count];
    bytemuck::cast_slice_mut::<RiverSegment, u8>(&mut segments)
        .copy_from_slice(&bytes[24..(24 + seg_bytes_len)]);
    let mut lakes = vec![0i16; lake_len];
    bytemuck::cast_slice_mut::<i16, u8>(&mut lakes)
        .copy_from_slice(&bytes[(24 + seg_bytes_len)..(24 + seg_bytes_len + lake_bytes_len)]);
    let mut springs = vec![SpringSite::zeroed(); spring_count];
    bytemuck::cast_slice_mut::<SpringSite, u8>(&mut springs)
        .copy_from_slice(&bytes[(24 + seg_bytes_len + lake_bytes_len)..expected_total]);
    Ok((segments, lakes, springs))
}

pub fn world_exists(dir: &Path) -> bool {
    dir.join(META_FILE).is_file()
}

fn read_pod_vec<T: Pod + Zeroable>(
    path: &Path,
    file: &'static str,
    expected_len: usize,
) -> Result<Vec<T>, WorldStorageError> {
    let bytes = fs::read(path)?;
    let expected_bytes = expected_len * std::mem::size_of::<T>();
    if bytes.len() != expected_bytes {
        return Err(WorldStorageError::InvalidBinarySize {
            file,
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); expected_len];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes);
    Ok(out)
}
