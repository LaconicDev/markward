use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, Sender};
use glam::{DVec2, IVec2};
use markward_core::{
    CHUNK_SIZE_METERS_F32, COLLISION_SKIN_EPSILON, Chunk, ChunkCoord, ColumnCoord, LodChunkCoord,
    LodColumnCoord, LodConfig, LodLevel, VOXEL_SIZE_METERS, VoxelCoord, VoxelRegistry, WorldPos,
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
use crate::lod_map::LodChunkMap;

pub const DEFAULT_LOAD_RADIUS: i32 = 8;
pub const DEFAULT_UNLOAD_HYSTERESIS: i32 = 2;
pub const DEFAULT_MAX_IN_FLIGHT: usize = 64;
pub const DEFAULT_INITIAL_SYNC_RADIUS: i32 = 2;
pub const MIN_LOAD_RADIUS: i32 = 2;
pub const MAX_LOAD_RADIUS: i32 = 32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingConfig {
    pub lod: LodConfig,
    pub subsurface_margin_voxels: i32,
    pub max_in_flight: usize,
    pub initial_sync_radius: i32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            lod: LodConfig::default(),
            subsurface_margin_voxels: DEFAULT_SUBSURFACE_MARGIN_VOXELS,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            initial_sync_radius: DEFAULT_INITIAL_SYNC_RADIUS,
        }
        .sanitized()
    }
}

impl StreamingConfig {
    pub fn with_lod0_chunks(mut self, chunks: i32) -> Self {
        let clamped = chunks.clamp(MIN_LOAD_RADIUS, MAX_LOAD_RADIUS);
        self.lod.lod0_radius_meters = clamped as f32 * CHUNK_SIZE_METERS_F32;
        self.sanitized()
    }

    pub fn sanitized(mut self) -> Self {
        self.lod = self.lod.sanitized();
        self.lod.lod0_hysteresis_meters = self.lod.lod0_hysteresis_meters.max(16.0);
        self.lod.lod1_hysteresis_meters = self.lod.lod1_hysteresis_meters.max(32.0);
        self.lod.lod2_hysteresis_meters = self.lod.lod2_hysteresis_meters.max(64.0);
        self.lod.lod1_radius_meters = self
            .lod
            .lod1_radius_meters
            .max(self.lod.lod0_radius_meters + self.lod.lod0_hysteresis_meters + 64.0);
        self.lod.lod2_radius_meters = self
            .lod
            .lod2_radius_meters
            .max(self.lod.lod1_radius_meters + self.lod.lod1_hysteresis_meters + 128.0);
        self.lod.far_horizon_radius_meters = self
            .lod
            .far_horizon_radius_meters
            .max(self.lod.lod2_radius_meters + 128.0);
        self.max_in_flight = self.max_in_flight.max(1);
        self.initial_sync_radius = self
            .initial_sync_radius
            .clamp(0, self.lod.load_radius_chunks(LodLevel::Lod0));
        self
    }

    pub fn lod0_radius_chunks(&self) -> i32 {
        self.lod.load_radius_chunks(LodLevel::Lod0)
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

enum GeneratedColumn {
    Lod0 {
        coord: ColumnCoord,
        meta: Arc<ColumnMeta>,
        chunks: Vec<(ChunkCoord, Chunk)>,
    },
    Coarse {
        coord: LodColumnCoord,
        chunks: Vec<(LodChunkCoord, Chunk)>,
    },
}

fn generate_lod0_bundle(
    generator: &WorldGenerator,
    coord: ColumnCoord,
    materials: WorldGenMaterials,
    subsurface_margin_voxels: i32,
) -> GeneratedColumn {
    let meta = generator.column_meta(coord);
    let chunks = generator.generate_column(coord, &materials, subsurface_margin_voxels);
    GeneratedColumn::Lod0 {
        coord,
        meta,
        chunks,
    }
}

fn generate_coarse_bundle(
    generator: &WorldGenerator,
    coord: LodColumnCoord,
    materials: WorldGenMaterials,
    subsurface_margin_voxels: i32,
) -> GeneratedColumn {
    let chunks = generator.generate_lod_column(coord, &materials, subsurface_margin_voxels);
    GeneratedColumn::Coarse { coord, chunks }
}

#[derive(Debug, Clone, Copy, Default)]
struct ChunkMeshStatus {
    min_ready_gen: Option<u64>,
    ready: bool,
}

struct BandRadiiSq {
    lod0_load: f64,
    lod0_unload: f64,
    lod1_load: f64,
    lod1_unload: f64,
    lod2_load: f64,
    lod2_unload: f64,
}

impl BandRadiiSq {
    fn from_lod(lod: LodConfig) -> Self {
        let sq = |r: f32| -> f64 {
            let d = f64::from(r);
            d * d
        };
        Self {
            lod0_load: sq(lod.load_radius_meters(LodLevel::Lod0)),
            lod0_unload: sq(lod.unload_radius_meters(LodLevel::Lod0)),
            lod1_load: sq(lod.load_radius_meters(LodLevel::Lod1)),
            lod1_unload: sq(lod.unload_radius_meters(LodLevel::Lod1)),
            lod2_load: sq(lod.load_radius_meters(LodLevel::Lod2)),
            lod2_unload: sq(lod.unload_radius_meters(LodLevel::Lod2)),
        }
    }
}

pub struct ChunkStreamer {
    generator: Arc<WorldGenerator>,
    materials: WorldGenMaterials,
    config: StreamingConfig,
    pool: ThreadPool,
    sender: Sender<GeneratedColumn>,
    receiver: Receiver<GeneratedColumn>,
    in_flight: HashSet<LodColumnCoord>,
    lod2_offsets: Vec<IVec2>,
    lod1_parent_offsets: Vec<IVec2>,
    lod0_parent_offsets: Vec<IVec2>,
    lod0_safety_offsets: Vec<IVec2>,
    chunk_readiness: HashMap<LodChunkCoord, ChunkMeshStatus>,
    split_lod2: HashSet<LodColumnCoord>,
    split_lod1: HashSet<LodColumnCoord>,
    visible_columns: HashSet<LodColumnCoord>,
    dispatch_cursor: usize,
}

impl ChunkStreamer {
    pub fn new(
        generator: Arc<WorldGenerator>,
        registry: &VoxelRegistry,
        config: StreamingConfig,
    ) -> Result<Self, MissingMaterialError> {
        let config = config.sanitized();
        let materials = WorldGenMaterials::from_registry(registry)?;
        let total_cpus = std::thread::available_parallelism().map_or(2, NonZeroUsize::get);
        let worker_count = total_cpus.saturating_sub(2).clamp(1, 6);
        let pool = ThreadPoolBuilder::new()
            .num_threads(worker_count)
            .thread_name(|idx| format!("markward-worldgen-{idx}"))
            .build()
            .expect("failed to build rayon worldgen thread pool");
        let (sender, receiver) = crossbeam_channel::unbounded();

        let lod2_chunk_r =
            ((config.lod.load_radius_meters(LodLevel::Lod2) + 64.0) / 64.0).ceil() as i32;
        let lod1_parent_r =
            ((config.lod.load_radius_meters(LodLevel::Lod1) + 64.0) / 64.0).ceil() as i32;
        let lod0_parent_r =
            ((config.lod.load_radius_meters(LodLevel::Lod0) + 32.0) / 32.0).ceil() as i32;

        Ok(Self {
            generator,
            materials,
            config,
            pool,
            sender,
            receiver,
            in_flight: HashSet::new(),
            lod2_offsets: build_sorted_disk_offsets(lod2_chunk_r),
            lod1_parent_offsets: build_sorted_disk_offsets(lod1_parent_r),
            lod0_parent_offsets: build_sorted_disk_offsets(lod0_parent_r),
            lod0_safety_offsets: build_sorted_disk_offsets(2),
            chunk_readiness: HashMap::new(),
            split_lod2: HashSet::new(),
            split_lod1: HashSet::new(),
            visible_columns: HashSet::new(),
            dispatch_cursor: 0,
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

    pub fn notify_chunk_submitted(&mut self, coord: LodChunkCoord, generation: u64) {
        if let Some(status) = self.chunk_readiness.get_mut(&coord) {
            status.min_ready_gen.get_or_insert(generation);
        }
    }

    pub fn is_column_visible(&self, col: LodColumnCoord) -> bool {
        self.visible_columns.contains(&col)
    }

    pub fn visible_column_counts_by_lod(&self) -> [usize; LodLevel::COUNT] {
        let mut counts = [0usize; LodLevel::COUNT];
        for col in &self.visible_columns {
            counts[col.level.index()] += 1;
        }
        counts
    }

    pub fn populate_initial_area(
        &mut self,
        center: ColumnCoord,
        chunks: &mut ChunkMap,
        columns: &mut ColumnMap,
    ) {
        let offsets = build_sorted_disk_offsets(self.config.initial_sync_radius);
        let mut parent_set = HashSet::new();
        for off in offsets {
            let col =
                LodColumnCoord::from_lod0(ColumnCoord::new(center.0.x + off.x, center.0.y + off.y));
            if let Some(parent) = col.parent() {
                parent_set.insert(parent);
            }
        }

        let mut target_cols = Vec::new();
        for parent in parent_set {
            if let Some(children) = parent.children() {
                for child in children {
                    let col0 = child.to_lod0_origin();
                    if self.generator.contains_column(col0) && !columns.contains(col0) {
                        target_cols.push(col0);
                    }
                }
            }
        }

        let materials = self.materials;
        let margin = self.config.subsurface_margin_voxels;
        let generator = &self.generator;
        let generated: Vec<GeneratedColumn> = self.pool.install(|| {
            target_cols
                .into_par_iter()
                .map(|col| generate_lod0_bundle(generator, col, materials, margin))
                .collect()
        });

        for bundle in generated {
            if let GeneratedColumn::Lod0 {
                coord,
                meta,
                chunks: col_chunks,
            } = bundle
            {
                let mut loaded_ys = Vec::with_capacity(col_chunks.len());
                for (chunk_coord, chunk) in col_chunks {
                    loaded_ys.push(chunk_coord.0.y);
                    self.chunk_readiness.insert(
                        LodChunkCoord::from_lod0(chunk_coord),
                        ChunkMeshStatus::default(),
                    );
                    chunks.insert_chunk_bulk(chunk_coord, chunk);
                }
                columns.insert(coord, ColumnEntry::new(meta, loaded_ys));
            }
        }

        chunks.mark_all_dirty();
    }

    pub fn update(
        &mut self,
        player_pos: WorldPos,
        ready_meshes: &[(LodChunkCoord, u64)],
        chunks: &mut ChunkMap,
        columns: &mut ColumnMap,
        lod_chunks: &mut LodChunkMap,
    ) -> Vec<(LodChunkCoord, bool)> {
        let player_xz = DVec2::new(player_pos.0.x, player_pos.0.z);
        let radii = BandRadiiSq::from_lod(self.config.lod);

        for &(coord, generation) in ready_meshes {
            if let Some(status) = self.chunk_readiness.get_mut(&coord)
                && status
                    .min_ready_gen
                    .is_some_and(|min_g| generation >= min_g)
            {
                status.ready = true;
            }
        }

        self.drain_generated_columns(player_xz, &radii, chunks, columns, lod_chunks);
        self.update_quadtree_splits(player_xz, &radii, columns, lod_chunks);
        let visibility_changes = self.sync_visible_columns(columns, lod_chunks);
        self.evict_out_of_range(player_xz, &radii, chunks, columns, lod_chunks);
        self.dispatch_missing_columns(player_xz, &radii, columns, lod_chunks);

        visibility_changes
    }

    fn drain_generated_columns(
        &mut self,
        player_xz: DVec2,
        radii: &BandRadiiSq,
        chunks: &mut ChunkMap,
        columns: &mut ColumnMap,
        lod_chunks: &mut LodChunkMap,
    ) {
        while let Ok(generated) = self.receiver.try_recv() {
            match generated {
                GeneratedColumn::Lod0 {
                    coord,
                    meta,
                    chunks: col_chunks,
                } => {
                    let lod_col = LodColumnCoord::from_lod0(coord);
                    self.in_flight.remove(&lod_col);
                    let parent_out = lod_col
                        .parent()
                        .is_some_and(|p1| col_dist_sq(p1, player_xz) > radii.lod0_unload);
                    if parent_out {
                        self.generator.column_cache().remove(coord);
                        continue;
                    }
                    if columns.contains(coord) {
                        continue;
                    }
                    let mut loaded_ys = Vec::with_capacity(col_chunks.len());
                    for (chunk_coord, chunk) in col_chunks {
                        loaded_ys.push(chunk_coord.0.y);
                        self.chunk_readiness.insert(
                            LodChunkCoord::from_lod0(chunk_coord),
                            ChunkMeshStatus::default(),
                        );
                        chunks.insert_chunk(chunk_coord, chunk);
                    }
                    columns.insert(coord, ColumnEntry::new(meta, loaded_ys));
                }
                GeneratedColumn::Coarse {
                    coord,
                    chunks: col_chunks,
                } => {
                    self.in_flight.remove(&coord);
                    let out_of_range = match coord.level {
                        LodLevel::Lod1 => coord
                            .parent()
                            .is_some_and(|p2| col_dist_sq(p2, player_xz) > radii.lod1_unload),
                        LodLevel::Lod2 => col_dist_sq(coord, player_xz) > radii.lod2_unload,
                        LodLevel::Lod0 => true,
                    };
                    if out_of_range || lod_chunks.contains_column(coord) {
                        continue;
                    }
                    for &(chunk_coord, _) in &col_chunks {
                        self.chunk_readiness
                            .insert(chunk_coord, ChunkMeshStatus::default());
                    }
                    lod_chunks.insert_column(coord, col_chunks);
                }
            }
        }
    }

    fn is_column_mesh_ready(
        &self,
        col: LodColumnCoord,
        columns: &ColumnMap,
        lod_chunks: &LodChunkMap,
    ) -> bool {
        if !self.generator.contains_lod_column(col) {
            return true;
        }
        let ys = match col.level {
            LodLevel::Lod0 => columns
                .get(col.to_lod0_origin())
                .map(ColumnEntry::loaded_chunk_ys),
            LodLevel::Lod1 | LodLevel::Lod2 => lod_chunks.column_chunk_ys(col),
        };
        let Some(ys) = ys else {
            return false;
        };
        ys.iter().all(|&cy| {
            self.chunk_readiness
                .get(&col.with_y(cy))
                .is_some_and(|s| s.ready)
        })
    }

    fn update_quadtree_splits(
        &mut self,
        player_xz: DVec2,
        radii: &BandRadiiSq,
        columns: &ColumnMap,
        lod_chunks: &LodChunkMap,
    ) {
        let split_lod1_snapshot: Vec<LodColumnCoord> = self.split_lod1.iter().copied().collect();
        for p1 in split_lod1_snapshot {
            let p2_out = p1
                .parent()
                .is_some_and(|p2| col_dist_sq(p2, player_xz) > radii.lod1_unload);
            if col_dist_sq(p1, player_xz) > radii.lod0_unload
                && (self.is_column_mesh_ready(p1, columns, lod_chunks) || p2_out)
            {
                self.split_lod1.remove(&p1);
            }
        }

        let split_lod2_snapshot: Vec<LodColumnCoord> = self.split_lod2.iter().copied().collect();
        for p2 in split_lod2_snapshot {
            let p2_dist = col_dist_sq(p2, player_xz);
            if p2_dist > radii.lod1_unload
                && (self.is_column_mesh_ready(p2, columns, lod_chunks)
                    || p2_dist > radii.lod2_unload)
            {
                self.split_lod2.remove(&p2);
                if let Some(children) = p2.children() {
                    for p1 in children {
                        self.split_lod1.remove(&p1);
                    }
                }
            }
        }

        let mut candidate_p2 = HashSet::new();
        for p2 in lod_chunks.column_coords(LodLevel::Lod2) {
            candidate_p2.insert(p2);
        }
        for p1 in lod_chunks.column_coords(LodLevel::Lod1) {
            if let Some(p2) = p1.parent() {
                candidate_p2.insert(p2);
            }
        }
        for col0 in columns.coords() {
            if let Some(p2) = LodColumnCoord::from_lod0(col0)
                .parent()
                .and_then(LodColumnCoord::parent)
            {
                candidate_p2.insert(p2);
            }
        }

        for p2 in candidate_p2 {
            if col_dist_sq(p2, player_xz) <= radii.lod1_load && !self.split_lod2.contains(&p2) {
                let Some(p1_children) = p2.children() else {
                    continue;
                };
                let all_p1_ready = p1_children
                    .iter()
                    .all(|&p1| self.is_column_mesh_ready(p1, columns, lod_chunks));
                if all_p1_ready {
                    self.split_lod2.insert(p2);
                } else if !self.visible_columns.contains(&p2) {
                    let any_child_ready = p1_children.iter().any(|&p1| {
                        self.is_column_mesh_ready(p1, columns, lod_chunks)
                            || (col_dist_sq(p1, player_xz) <= radii.lod0_load
                                && p1.children().is_some_and(|p0_children| {
                                    p0_children.iter().all(|&p0| {
                                        self.is_column_mesh_ready(p0, columns, lod_chunks)
                                    })
                                }))
                    });
                    if any_child_ready {
                        self.split_lod2.insert(p2);
                    }
                }
            }
        }

        let mut candidate_p1 = HashSet::new();
        for p1 in lod_chunks.column_coords(LodLevel::Lod1) {
            candidate_p1.insert(p1);
        }
        for col0 in columns.coords() {
            if let Some(p1) = LodColumnCoord::from_lod0(col0).parent() {
                candidate_p1.insert(p1);
            }
        }

        for p1 in candidate_p1 {
            if col_dist_sq(p1, player_xz) <= radii.lod0_load
                && !self.split_lod1.contains(&p1)
                && p1.parent().is_some_and(|p2| self.split_lod2.contains(&p2))
                && p1.children().is_some_and(|p0_children| {
                    p0_children
                        .iter()
                        .all(|&p0| self.is_column_mesh_ready(p0, columns, lod_chunks))
                })
            {
                self.split_lod1.insert(p1);
            }
        }
    }

    fn sync_visible_columns(
        &mut self,
        columns: &ColumnMap,
        lod_chunks: &LodChunkMap,
    ) -> Vec<(LodChunkCoord, bool)> {
        let mut desired_visible = HashSet::new();

        for p2 in lod_chunks.column_coords(LodLevel::Lod2) {
            if !self.split_lod2.contains(&p2) && self.is_column_mesh_ready(p2, columns, lod_chunks)
            {
                desired_visible.insert(p2);
            }
        }

        for p1 in lod_chunks.column_coords(LodLevel::Lod1) {
            if p1.parent().is_some_and(|p2| self.split_lod2.contains(&p2))
                && !self.split_lod1.contains(&p1)
                && self.is_column_mesh_ready(p1, columns, lod_chunks)
            {
                desired_visible.insert(p1);
            }
        }

        for col0 in columns.coords() {
            let c0 = LodColumnCoord::from_lod0(col0);
            if let Some(p1) = c0.parent()
                && let Some(p2) = p1.parent()
                && self.split_lod2.contains(&p2)
                && self.split_lod1.contains(&p1)
                && self.is_column_mesh_ready(c0, columns, lod_chunks)
            {
                desired_visible.insert(c0);
            }
        }

        let mut changes = Vec::new();
        for &col in &self.visible_columns {
            if !desired_visible.contains(&col) {
                push_column_visibility(col, false, columns, lod_chunks, &mut changes);
            }
        }
        for &col in &desired_visible {
            if !self.visible_columns.contains(&col) {
                push_column_visibility(col, true, columns, lod_chunks, &mut changes);
            }
        }

        self.visible_columns = desired_visible;
        changes
    }

    fn evict_out_of_range(
        &mut self,
        player_xz: DVec2,
        radii: &BandRadiiSq,
        chunks: &mut ChunkMap,
        columns: &mut ColumnMap,
        lod_chunks: &mut LodChunkMap,
    ) {
        let evicted_lod0: Vec<ColumnCoord> = columns
            .coords()
            .filter(|&col0| {
                let c0 = LodColumnCoord::from_lod0(col0);
                c0.parent().is_some_and(|p1| {
                    col_dist_sq(p1, player_xz) > radii.lod0_unload
                        && (!self.split_lod1.contains(&p1)
                            || p1
                                .parent()
                                .is_some_and(|p2| col_dist_sq(p2, player_xz) > radii.lod1_unload))
                })
            })
            .collect();

        for col0 in evicted_lod0 {
            let c0 = LodColumnCoord::from_lod0(col0);
            if let Some(entry) = columns.remove(col0) {
                for &cy in entry.loaded_chunk_ys() {
                    let chunk_coord = col0.with_y(cy);
                    chunks.unload_chunk(chunk_coord);
                    self.chunk_readiness
                        .remove(&LodChunkCoord::from_lod0(chunk_coord));
                }
            }
            self.visible_columns.remove(&c0);
            self.generator.column_cache().remove(col0);
        }

        let evicted_lod1: Vec<LodColumnCoord> = lod_chunks
            .column_coords(LodLevel::Lod1)
            .filter(|&p1| {
                p1.parent().is_some_and(|p2| {
                    col_dist_sq(p2, player_xz) > radii.lod1_unload
                        && (!self.split_lod2.contains(&p2)
                            || col_dist_sq(p2, player_xz) > radii.lod2_unload)
                })
            })
            .collect();

        for p1 in evicted_lod1 {
            for removed in lod_chunks.unload_column(p1) {
                self.chunk_readiness.remove(&removed);
            }
            self.visible_columns.remove(&p1);
            self.split_lod1.remove(&p1);
        }

        let evicted_lod2: Vec<LodColumnCoord> = lod_chunks
            .column_coords(LodLevel::Lod2)
            .filter(|&p2| col_dist_sq(p2, player_xz) > radii.lod2_unload)
            .collect();

        for p2 in evicted_lod2 {
            for removed in lod_chunks.unload_column(p2) {
                self.chunk_readiness.remove(&removed);
            }
            self.visible_columns.remove(&p2);
            self.split_lod2.remove(&p2);
        }

        self.split_lod1.retain(|&p1| {
            col_dist_sq(p1, player_xz) <= radii.lod0_unload
                || p1
                    .children()
                    .is_some_and(|cs| cs.iter().any(|c0| columns.contains(c0.to_lod0_origin())))
        });

        self.split_lod2.retain(|&p2| {
            col_dist_sq(p2, player_xz) <= radii.lod1_unload
                || p2.children().is_some_and(|cs| {
                    cs.iter()
                        .any(|p1| lod_chunks.contains_column(*p1) || self.split_lod1.contains(p1))
                })
        });
    }

    fn dispatch_missing_columns(
        &mut self,
        player_xz: DVec2,
        radii: &BandRadiiSq,
        columns: &ColumnMap,
        lod_chunks: &LodChunkMap,
    ) {
        if self.in_flight.len() >= self.config.max_in_flight {
            return;
        }

        let center_lod0 = LodColumnCoord::from_world_xz(LodLevel::Lod0, player_xz.x, player_xz.y);
        for idx in 0..self.lod0_safety_offsets.len() {
            if self.in_flight.len() >= self.config.max_in_flight {
                return;
            }
            let off = self.lod0_safety_offsets[idx];
            let c0 = LodColumnCoord::new(
                LodLevel::Lod0,
                center_lod0.coord.x + off.x,
                center_lod0.coord.y + off.y,
            );
            self.try_enqueue_lod0(c0, columns);
        }

        let center_lod1 = LodColumnCoord::from_world_xz(LodLevel::Lod1, player_xz.x, player_xz.y);
        let center_lod2 = LodColumnCoord::from_world_xz(LodLevel::Lod2, player_xz.x, player_xz.y);

        let mut i0 = 0usize;
        let mut i1 = 0usize;
        let mut i2 = 0usize;

        while self.in_flight.len() < self.config.max_in_flight
            && (i0 < self.lod0_parent_offsets.len()
                || i1 < self.lod1_parent_offsets.len()
                || i2 < self.lod2_offsets.len())
        {
            let band = self.dispatch_cursor % 3;
            self.dispatch_cursor = self.dispatch_cursor.wrapping_add(1);

            match band {
                0 => {
                    while i0 < self.lod0_parent_offsets.len() {
                        let off = self.lod0_parent_offsets[i0];
                        i0 += 1;
                        let p1 = LodColumnCoord::new(
                            LodLevel::Lod1,
                            center_lod1.coord.x + off.x,
                            center_lod1.coord.y + off.y,
                        );
                        if col_dist_sq(p1, player_xz) > radii.lod0_load {
                            continue;
                        }
                        if let Some(children) = p1.children() {
                            for c0 in children {
                                if self.in_flight.len() >= self.config.max_in_flight {
                                    break;
                                }
                                self.try_enqueue_lod0(c0, columns);
                            }
                            break;
                        }
                    }
                }
                1 => {
                    while i1 < self.lod1_parent_offsets.len() {
                        let off = self.lod1_parent_offsets[i1];
                        i1 += 1;
                        let p2 = LodColumnCoord::new(
                            LodLevel::Lod2,
                            center_lod2.coord.x + off.x,
                            center_lod2.coord.y + off.y,
                        );
                        if col_dist_sq(p2, player_xz) > radii.lod1_load {
                            continue;
                        }
                        if let Some(children) = p2.children() {
                            for p1 in children {
                                if self.in_flight.len() >= self.config.max_in_flight {
                                    break;
                                }
                                self.try_enqueue_coarse(p1, lod_chunks);
                            }
                            break;
                        }
                    }
                }
                _ => {
                    while i2 < self.lod2_offsets.len() {
                        let off = self.lod2_offsets[i2];
                        i2 += 1;
                        let p2 = LodColumnCoord::new(
                            LodLevel::Lod2,
                            center_lod2.coord.x + off.x,
                            center_lod2.coord.y + off.y,
                        );
                        if col_dist_sq(p2, player_xz) > radii.lod2_load {
                            continue;
                        }
                        if self.try_enqueue_coarse(p2, lod_chunks) {
                            break;
                        }
                    }
                }
            }
        }
    }

    fn try_enqueue_lod0(&mut self, c0: LodColumnCoord, columns: &ColumnMap) -> bool {
        if self.in_flight.len() >= self.config.max_in_flight {
            return false;
        }
        let col0 = c0.to_lod0_origin();
        if columns.contains(col0)
            || self.in_flight.contains(&c0)
            || !self.generator.contains_column(col0)
        {
            return false;
        }
        self.in_flight.insert(c0);
        let generator = Arc::clone(&self.generator);
        let materials = self.materials;
        let margin = self.config.subsurface_margin_voxels;
        let sender = self.sender.clone();
        self.pool.spawn(move || {
            let _ = sender.send(generate_lod0_bundle(&generator, col0, materials, margin));
        });
        true
    }

    fn try_enqueue_coarse(&mut self, col: LodColumnCoord, lod_chunks: &LodChunkMap) -> bool {
        if self.in_flight.len() >= self.config.max_in_flight {
            return false;
        }
        if lod_chunks.contains_column(col)
            || self.in_flight.contains(&col)
            || !self.generator.contains_lod_column(col)
        {
            return false;
        }
        self.in_flight.insert(col);
        let generator = Arc::clone(&self.generator);
        let materials = self.materials;
        let margin = self.config.subsurface_margin_voxels;
        let sender = self.sender.clone();
        self.pool.spawn(move || {
            let _ = sender.send(generate_coarse_bundle(&generator, col, materials, margin));
        });
        true
    }
}

fn push_column_visibility(
    col: LodColumnCoord,
    visible: bool,
    columns: &ColumnMap,
    lod_chunks: &LodChunkMap,
    out: &mut Vec<(LodChunkCoord, bool)>,
) {
    let ys = match col.level {
        LodLevel::Lod0 => columns
            .get(col.to_lod0_origin())
            .map(ColumnEntry::loaded_chunk_ys),
        LodLevel::Lod1 | LodLevel::Lod2 => lod_chunks.column_chunk_ys(col),
    };
    if let Some(ys) = ys {
        for &cy in ys {
            out.push((col.with_y(cy), visible));
        }
    }
}

fn col_dist_sq(col: LodColumnCoord, player_xz: DVec2) -> f64 {
    let center = col.to_world_center_xz();
    center.distance_squared(player_xz)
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

fn build_sorted_disk_offsets(radius: i32) -> Vec<IVec2> {
    let r = radius.max(0);
    let r2 = i64::from(r) * i64::from(r);
    let mut offsets = Vec::new();
    for dz in -r..=r {
        for dx in -r..=r {
            let d2 = i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
            if d2 <= r2 {
                offsets.push(IVec2::new(dx, dz));
            }
        }
    }
    offsets.sort_unstable_by_key(|c| {
        let d2 = i64::from(c.x) * i64::from(c.x) + i64::from(c.y) * i64::from(c.y);
        let manhattan = c.x.abs() + c.y.abs();
        (d2, manhattan, c.x, c.y)
    });
    offsets
}
