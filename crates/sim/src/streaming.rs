use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, Sender};
use markward_core::{
    COLLISION_SKIN_EPSILON, Chunk, ChunkCoord, ColumnCoord, VOXEL_SIZE_METERS, VoxelCoord,
    VoxelRegistry, WorldPos,
};
use markward_worldgen::storage::world_exists;
use markward_worldgen::{
    CoastMode, ColumnMeta, DEFAULT_SUBSURFACE_MARGIN_VOXELS, MissingMaterialError, TerrainSample,
    WorldGenConfig, WorldGenMaterials, WorldGenerator, WorldStorageError,
};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::chunk_map::ChunkMap;
use crate::column_map::{ColumnEntry, ColumnMap};

pub const DEFAULT_LOAD_RADIUS: i32 = 24;
pub const DEFAULT_UNLOAD_HYSTERESIS: i32 = 2;
pub const DEFAULT_MAX_IN_FLIGHT: usize = 64;
pub const DEFAULT_INITIAL_SYNC_RADIUS: i32 = 2;
pub const MIN_LOAD_RADIUS: i32 = 2;
pub const MAX_LOAD_RADIUS: i32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingConfig {
    pub load_radius: i32,
    pub unload_hysteresis: i32,
    pub subsurface_margin_voxels: i32,
    pub max_in_flight: usize,
    pub initial_sync_radius: i32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            load_radius: DEFAULT_LOAD_RADIUS,
            unload_hysteresis: DEFAULT_UNLOAD_HYSTERESIS,
            subsurface_margin_voxels: DEFAULT_SUBSURFACE_MARGIN_VOXELS,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            initial_sync_radius: DEFAULT_INITIAL_SYNC_RADIUS,
        }
    }
}

impl StreamingConfig {
    pub fn clamped_load_radius(&self) -> i32 {
        self.load_radius.clamp(MIN_LOAD_RADIUS, MAX_LOAD_RADIUS)
    }

    pub fn unload_radius(&self) -> i32 {
        self.clamped_load_radius() + self.unload_hysteresis.max(1)
    }
}

#[derive(Debug, Clone)]
pub struct WorldOpenOptions {
    pub world_dir: PathBuf,
    pub new_world: bool,
    pub seed: Option<u64>,
    pub coast_mode: Option<CoastMode>,
}

#[derive(Debug)]
pub struct WorldOpenOutcome {
    pub generator: Arc<WorldGenerator>,
    pub created_new: bool,
    pub ignored_overrides_warning: Option<String>,
}

pub fn open_or_create_world(
    options: &WorldOpenOptions,
) -> Result<WorldOpenOutcome, WorldStorageError> {
    if !options.new_world && world_exists(&options.world_dir) {
        let generator = Arc::new(WorldGenerator::load_from_dir(&options.world_dir)?);
        let ignored_overrides_warning = if options.seed.is_some() || options.coast_mode.is_some() {
            let loaded_cfg = generator.config();
            Some(format!(
                "Warning: existing world at '{}' was loaded without overwriting (seed={}, coast={:?}); pass --new-world to recreate it.",
                options.world_dir.display(),
                loaded_cfg.seed,
                loaded_cfg.coast_mode
            ))
        } else {
            None
        };
        return Ok(WorldOpenOutcome {
            generator,
            created_new: false,
            ignored_overrides_warning,
        });
    }

    let mut config = WorldGenConfig::default();
    config.seed = match (options.seed, options.new_world) {
        (Some(seed), _) => seed,
        (None, true) => generate_random_seed(),
        (None, false) => config.seed,
    };
    if let Some(coast) = options.coast_mode {
        config.coast_mode = coast;
    }

    let generator = Arc::new(WorldGenerator::create(config)?);
    generator.save_to_dir(&options.world_dir)?;
    Ok(WorldOpenOutcome {
        generator,
        created_new: true,
        ignored_overrides_warning: None,
    })
}

fn generate_random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut z = (nanos as u64)
        ^ ((nanos >> 64) as u64)
        ^ u64::from(std::process::id()).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct GeneratedColumn {
    coord: ColumnCoord,
    meta: Arc<ColumnMeta>,
    chunks: Vec<(ChunkCoord, Chunk)>,
}

fn generate_column_bundle(
    generator: &WorldGenerator,
    coord: ColumnCoord,
    materials: WorldGenMaterials,
    subsurface_margin_voxels: i32,
) -> GeneratedColumn {
    let meta = generator.column_meta(coord);
    let chunks = generator.generate_column(coord, &materials, subsurface_margin_voxels);
    GeneratedColumn {
        coord,
        meta,
        chunks,
    }
}

pub struct ChunkStreamer {
    generator: Arc<WorldGenerator>,
    materials: WorldGenMaterials,
    config: StreamingConfig,
    pool: ThreadPool,
    sender: Sender<GeneratedColumn>,
    receiver: Receiver<GeneratedColumn>,
    in_flight: HashSet<ColumnCoord>,
    desired_offsets: Vec<ColumnCoord>,
    last_center: Option<ColumnCoord>,
}

impl ChunkStreamer {
    pub fn new(
        generator: Arc<WorldGenerator>,
        registry: &VoxelRegistry,
        mut config: StreamingConfig,
    ) -> Result<Self, MissingMaterialError> {
        config.load_radius = config.clamped_load_radius();
        config.unload_hysteresis = config.unload_hysteresis.max(1);
        config.max_in_flight = config.max_in_flight.max(1);
        config.initial_sync_radius = config.initial_sync_radius.clamp(0, config.load_radius);

        let materials = WorldGenMaterials::from_registry(registry)?;
        let total_cpus = std::thread::available_parallelism().map_or(2, NonZeroUsize::get);
        let worker_count = total_cpus.saturating_sub(2).clamp(1, 6);
        let pool = ThreadPoolBuilder::new()
            .num_threads(worker_count)
            .thread_name(|idx| format!("markward-worldgen-{idx}"))
            .build()
            .expect("failed to build rayon worldgen thread pool");
        let (sender, receiver) = crossbeam_channel::unbounded();
        let desired_offsets = build_sorted_disk_offsets(config.load_radius);

        Ok(Self {
            generator,
            materials,
            config,
            pool,
            sender,
            receiver,
            in_flight: HashSet::new(),
            desired_offsets,
            last_center: None,
        })
    }

    pub fn generator(&self) -> &Arc<WorldGenerator> {
        &self.generator
    }

    pub fn config(&self) -> &StreamingConfig {
        &self.config
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn contains_column(&self, column: ColumnCoord) -> bool {
        self.generator.contains_column(column)
    }

    pub fn populate_initial_area(
        &mut self,
        center: ColumnCoord,
        chunks: &mut ChunkMap,
        columns: &mut ColumnMap,
    ) {
        let offsets = build_sorted_disk_offsets(self.config.initial_sync_radius);
        let target_cols: Vec<ColumnCoord> = offsets
            .into_iter()
            .map(|off| ColumnCoord::new(center.0.x + off.0.x, center.0.y + off.0.y))
            .filter(|&col| self.generator.contains_column(col) && !columns.contains(col))
            .collect();

        let materials = self.materials;
        let margin = self.config.subsurface_margin_voxels;
        let generator = &self.generator;
        let generated: Vec<GeneratedColumn> = self.pool.install(|| {
            target_cols
                .into_par_iter()
                .map(|col| generate_column_bundle(generator, col, materials, margin))
                .collect()
        });

        for bundle in generated {
            let mut loaded_ys = Vec::with_capacity(bundle.chunks.len());
            for (chunk_coord, chunk) in bundle.chunks {
                loaded_ys.push(chunk_coord.0.y);
                chunks.insert_chunk_bulk(chunk_coord, chunk);
            }
            columns.insert(bundle.coord, ColumnEntry::new(bundle.meta, loaded_ys));
        }

        chunks.mark_all_dirty();
        self.last_center = Some(center);
    }

    pub fn update(&mut self, center: ColumnCoord, chunks: &mut ChunkMap, columns: &mut ColumnMap) {
        let unload_r2 = i64::from(self.config.unload_radius()).pow(2);

        while let Ok(generated) = self.receiver.try_recv() {
            self.in_flight.remove(&generated.coord);
            if column_dist_sq(generated.coord, center) > unload_r2 {
                self.generator.column_cache().remove(generated.coord);
                continue;
            }
            if columns.contains(generated.coord) {
                continue;
            }
            let mut loaded_ys = Vec::with_capacity(generated.chunks.len());
            for (chunk_coord, chunk) in generated.chunks {
                loaded_ys.push(chunk_coord.0.y);
                chunks.insert_chunk(chunk_coord, chunk);
            }
            columns.insert(generated.coord, ColumnEntry::new(generated.meta, loaded_ys));
        }

        if self.last_center != Some(center) {
            self.last_center = Some(center);
            let evicted: Vec<ColumnCoord> = columns
                .coords()
                .filter(|&col| column_dist_sq(col, center) > unload_r2)
                .collect();
            for col in evicted {
                if let Some(entry) = columns.remove(col) {
                    for &cy in entry.loaded_chunk_ys() {
                        chunks.unload_chunk(col.with_y(cy));
                    }
                }
                self.generator.column_cache().remove(col);
            }
        }

        if self.in_flight.len() < self.config.max_in_flight {
            for &offset in &self.desired_offsets {
                if self.in_flight.len() >= self.config.max_in_flight {
                    break;
                }
                let col = ColumnCoord::new(center.0.x + offset.0.x, center.0.y + offset.0.y);
                if columns.contains(col)
                    || self.in_flight.contains(&col)
                    || !self.generator.contains_column(col)
                {
                    continue;
                }
                self.in_flight.insert(col);
                let generator = Arc::clone(&self.generator);
                let materials = self.materials;
                let margin = self.config.subsurface_margin_voxels;
                let sender = self.sender.clone();
                self.pool.spawn(move || {
                    let _ = sender.send(generate_column_bundle(&generator, col, materials, margin));
                });
            }
        }
    }
}

pub fn choose_spawn_xz(generator: &WorldGenerator) -> (f64, f64) {
    const STEP_METERS: f64 = 32.0;

    let sample_center = generator.sample_terrain(0.0, 0.0);
    if is_good_spawn(sample_center) {
        return (0.0, 0.0);
    }

    let mut best_dry: Option<(f32, f64, f64)> = None;
    if is_dry_land(sample_center) {
        best_dry = Some((spawn_penalty(sample_center), 0.0, 0.0));
    }

    for ring in 1..=128_i32 {
        for dz in -ring..=ring {
            for dx in -ring..=ring {
                if dx.abs() != ring && dz.abs() != ring {
                    continue;
                }
                let x = f64::from(dx) * STEP_METERS;
                let z = f64::from(dz) * STEP_METERS;
                if !generator.config().contains_world_xz(x, z) {
                    continue;
                }
                let sample = generator.sample_terrain(x, z);
                if is_good_spawn(sample) {
                    return (x, z);
                }
                if is_dry_land(sample) {
                    let score = spawn_penalty(sample);
                    if best_dry.is_none_or(|(best_score, _, _)| score < best_score) {
                        best_dry = Some((score, x, z));
                    }
                }
            }
        }
    }

    best_dry.map_or((0.0, 0.0), |(_, x, z)| (x, z))
}

pub fn compute_spawn_position(
    x: f64,
    z: f64,
    generator: &WorldGenerator,
    chunks: &ChunkMap,
    registry: &VoxelRegistry,
    player_half_width: f64,
) -> WorldPos {
    let r = player_half_width + 0.05;
    let min_vx = ((x - r) / VOXEL_SIZE_METERS).floor() as i32;
    let max_vx = ((x + r) / VOXEL_SIZE_METERS).floor() as i32;
    let min_vz = ((z - r) / VOXEL_SIZE_METERS).floor() as i32;
    let max_vz = ((z + r) / VOXEL_SIZE_METERS).floor() as i32;

    let approx_vy = (f64::from(generator.sample_terrain(x, z).carve.carved_surface_y)
        / VOXEL_SIZE_METERS)
        .floor() as i32;

    let mut max_top_vy: Option<i32> = None;
    for vz in min_vz..=max_vz {
        for vx in min_vx..=max_vx {
            for vy in ((approx_vy - 16)..=(approx_vy + 16)).rev() {
                if chunks.is_solid(VoxelCoord::new(vx, vy, vz), registry) {
                    max_top_vy = Some(max_top_vy.map_or(vy, |prev| prev.max(vy)));
                    break;
                }
            }
        }
    }

    let top_vy = max_top_vy.unwrap_or(approx_vy);
    WorldPos::new(
        x,
        f64::from(top_vy + 1) * VOXEL_SIZE_METERS + COLLISION_SKIN_EPSILON,
        z,
    )
}

fn is_dry_land(sample: TerrainSample) -> bool {
    sample.carve.carved_surface_y > 0.0
        && sample.carve.lake_water_y.is_none()
        && !sample.carve.on_shore
        && !sample.carve.in_channel
}

fn is_good_spawn(sample: TerrainSample) -> bool {
    !sample.carve.in_channel
        && sample.carve.lake_water_y.is_none()
        && !sample.carve.on_shore
        && sample.carve.carved_surface_y >= 2.0
        && sample.carve.carved_surface_y <= 260.0
        && sample.push.slope() <= 0.40
}

fn spawn_penalty(sample: TerrainSample) -> f32 {
    sample.push.slope() * 100.0 + (sample.carve.carved_surface_y - 15.0).abs()
}

fn column_dist_sq(a: ColumnCoord, b: ColumnCoord) -> i64 {
    let dx = i64::from(a.0.x - b.0.x);
    let dz = i64::from(a.0.y - b.0.y);
    dx * dx + dz * dz
}

fn build_sorted_disk_offsets(radius: i32) -> Vec<ColumnCoord> {
    let r = radius.max(0);
    let r2 = i64::from(r) * i64::from(r);
    let mut offsets = Vec::new();
    for dz in -r..=r {
        for dx in -r..=r {
            let d2 = i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
            if d2 <= r2 {
                offsets.push(ColumnCoord::new(dx, dz));
            }
        }
    }
    offsets.sort_unstable_by_key(|c| {
        let d2 = i64::from(c.0.x) * i64::from(c.0.x) + i64::from(c.0.y) * i64::from(c.0.y);
        let manhattan = c.0.x.abs() + c.0.y.abs();
        (d2, manhattan, c.0.x, c.0.y)
    });
    offsets
}
