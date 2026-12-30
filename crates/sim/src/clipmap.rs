use std::num::NonZeroUsize;
use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender};
use glam::IVec2;
use markward_core::{
    CLIPMAP_GRID_CELLS, CLIPMAP_RING_COUNT, CLIPMAP_TEX_SIZE, CLIPMAP_WINDOW_MARGIN, ClipmapConfig,
    ClipmapRectUpdate, ClipmapRingUpdate, ClipmapSample, VoxelRegistry, WorldPos,
};
use markward_worldgen::{MissingMaterialError, WorldGenMaterials, WorldGenerator};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

#[derive(Debug, Clone, Copy, Default)]
struct RingState {
    committed_origin: Option<IVec2>,
    in_flight: bool,
}

pub struct ClipmapStreamer {
    generator: Arc<WorldGenerator>,
    materials: WorldGenMaterials,
    config: ClipmapConfig,
    pool: ThreadPool,
    sender: Sender<ClipmapRingUpdate>,
    receiver: Receiver<ClipmapRingUpdate>,
    rings: [RingState; CLIPMAP_RING_COUNT],
}

impl ClipmapStreamer {
    pub fn new(
        generator: Arc<WorldGenerator>,
        registry: &VoxelRegistry,
        config: ClipmapConfig,
    ) -> Result<Self, MissingMaterialError> {
        let materials = WorldGenMaterials::from_registry(registry)?;
        let total_cpus = std::thread::available_parallelism().map_or(2, NonZeroUsize::get);
        let worker_count = total_cpus.saturating_sub(2).clamp(1, 4);
        let pool = ThreadPoolBuilder::new()
            .num_threads(worker_count)
            .thread_name(|idx| format!("markward-clipmap-{idx}"))
            .build()
            .expect("failed to build rayon clipmap thread pool");
        let (sender, receiver) = crossbeam_channel::unbounded();

        Ok(Self {
            generator,
            materials,
            config,
            pool,
            sender,
            receiver,
            rings: [RingState::default(); CLIPMAP_RING_COUNT],
        })
    }

    pub const fn config(&self) -> ClipmapConfig {
        self.config
    }

    pub fn update(&mut self, player_pos: WorldPos) -> Vec<ClipmapRingUpdate> {
        let mut completed = Vec::new();
        while let Ok(update) = self.receiver.try_recv() {
            if let Some(state) = self.rings.get_mut(update.ring_index) {
                state.committed_origin = Some(update.origin);
                state.in_flight = false;
            }
            completed.push(update);
        }

        for ring_index in 0..CLIPMAP_RING_COUNT {
            if self.rings[ring_index].in_flight {
                continue;
            }
            let target_origin = snapped_ring_origin(player_pos, ring_index);
            let prev_origin = self.rings[ring_index].committed_origin;
            if prev_origin == Some(target_origin) {
                continue;
            }

            self.rings[ring_index].in_flight = true;
            let generator = Arc::clone(&self.generator);
            let materials = self.materials;
            let sender = self.sender.clone();
            let boxes = compute_dirty_boxes(prev_origin, target_origin);
            let spacing = ClipmapConfig::ring_spacing_meters(ring_index);

            self.pool.spawn(move || {
                let mut rects = Vec::new();
                for (gx0, gz0, w, h) in boxes {
                    split_toroidal_rects(
                        gx0, gz0, w, h, &mut rects, &generator, spacing, materials,
                    );
                }
                let _ = sender.send(ClipmapRingUpdate {
                    ring_index,
                    origin: target_origin,
                    rects,
                });
            });
        }

        completed
    }
}

fn snapped_ring_origin(player_pos: WorldPos, ring_index: usize) -> IVec2 {
    let spacing = ClipmapConfig::ring_spacing_meters(ring_index);
    let center_gx = (player_pos.0.x / spacing).floor() as i32;
    let center_gz = (player_pos.0.z / spacing).floor() as i32;
    let half_cells = (CLIPMAP_GRID_CELLS as i32) / 2;
    let ox = (center_gx - half_cells).div_euclid(2) * 2;
    let oz = (center_gz - half_cells).div_euclid(2) * 2;
    IVec2::new(ox, oz)
}

fn compute_dirty_boxes(
    prev_origin: Option<IVec2>,
    target_origin: IVec2,
) -> Vec<(i32, i32, u32, u32)> {
    let tex_size_i32 = CLIPMAP_TEX_SIZE as i32;
    let new_win = target_origin - IVec2::splat(CLIPMAP_WINDOW_MARGIN);

    let Some(old_origin) = prev_origin else {
        return vec![(new_win.x, new_win.y, CLIPMAP_TEX_SIZE, CLIPMAP_TEX_SIZE)];
    };

    let delta = target_origin - old_origin;
    if delta.x.abs() >= tex_size_i32 || delta.y.abs() >= tex_size_i32 {
        return vec![(new_win.x, new_win.y, CLIPMAP_TEX_SIZE, CLIPMAP_TEX_SIZE)];
    }

    let old_win = old_origin - IVec2::splat(CLIPMAP_WINDOW_MARGIN);
    let mut boxes = Vec::with_capacity(2);
    if delta.x > 0 {
        boxes.push((
            old_win.x + tex_size_i32,
            new_win.y,
            delta.x as u32,
            CLIPMAP_TEX_SIZE,
        ));
    } else if delta.x < 0 {
        boxes.push((new_win.x, new_win.y, (-delta.x) as u32, CLIPMAP_TEX_SIZE));
    }

    if delta.y > 0 {
        boxes.push((
            new_win.x,
            old_win.y + tex_size_i32,
            CLIPMAP_TEX_SIZE,
            delta.y as u32,
        ));
    } else if delta.y < 0 {
        boxes.push((new_win.x, new_win.y, CLIPMAP_TEX_SIZE, (-delta.y) as u32));
    }

    boxes
}

#[allow(clippy::too_many_arguments)]
fn split_toroidal_rects(
    gx0: i32,
    gz0: i32,
    width: u32,
    height: u32,
    out: &mut Vec<ClipmapRectUpdate>,
    generator: &WorldGenerator,
    spacing: f64,
    materials: WorldGenMaterials,
) {
    if width == 0 || height == 0 {
        return;
    }
    let tex_size_i32 = CLIPMAP_TEX_SIZE as i32;
    let tx0 = gx0.rem_euclid(tex_size_i32) as u32;
    let tz0 = gz0.rem_euclid(tex_size_i32) as u32;

    let first_w = (CLIPMAP_TEX_SIZE - tx0).min(width);
    let second_w = width - first_w;
    let first_h = (CLIPMAP_TEX_SIZE - tz0).min(height);
    let second_h = height - first_h;

    let x_spans = [(gx0, tx0, first_w), (gx0 + first_w as i32, 0, second_w)];
    let z_spans = [(gz0, tz0, first_h), (gz0 + first_h as i32, 0, second_h)];

    for &(sz, tz, sh) in &z_spans {
        if sh == 0 {
            continue;
        }
        for &(sx, tx, sw) in &x_spans {
            if sw == 0 {
                continue;
            }
            let samples = sample_rect(sx, sz, sw, sh, generator, spacing, materials);
            out.push(ClipmapRectUpdate {
                tex_x: tx,
                tex_z: tz,
                width: sw,
                height: sh,
                samples,
            });
        }
    }
}

fn sample_rect(
    gx0: i32,
    gz0: i32,
    width: u32,
    height: u32,
    generator: &WorldGenerator,
    spacing: f64,
    materials: WorldGenMaterials,
) -> Vec<ClipmapSample> {
    let w = width as usize;
    let h = height as usize;
    let mut samples = vec![ClipmapSample::default(); w * h];

    if w * h >= 4096 {
        samples.par_chunks_mut(w).enumerate().for_each(|(rz, row)| {
            let z = f64::from(gz0 + rz as i32) * spacing;
            for (rx, slot) in row.iter_mut().enumerate() {
                let x = f64::from(gx0 + rx as i32) * spacing;
                *slot = generator.sample_horizon(x, z, spacing, &materials);
            }
        });
    } else {
        for rz in 0..h {
            let z = f64::from(gz0 + rz as i32) * spacing;
            let row = rz * w;
            for rx in 0..w {
                let x = f64::from(gx0 + rx as i32) * spacing;
                samples[row + rx] = generator.sample_horizon(x, z, spacing, &materials);
            }
        }
    }

    samples
}
