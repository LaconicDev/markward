use markward_worldgen::{BedrockKind, CoastMode, SurfaceMaterial, WorldGenerator};
use rayon::prelude::*;

use crate::cli::RegionCrop;

pub struct MapBounds {
    pub min_x: f64,
    pub max_x: f64,
    pub min_z: f64,
    pub max_z: f64,
    pub width: u32,
    pub height: u32,
    pub m_per_px_x: f64,
    pub m_per_px_z: f64,
}

#[derive(Clone, Copy)]
pub struct PixelSample {
    pub carved_y: f32,
    pub water_y: f32,
    pub is_ocean: bool,
    pub material: SurfaceMaterial,
}

pub struct RiverMask {
    pub coverage: Vec<f32>,
    pub width_m: Vec<f32>,
}

pub struct SampledWorld {
    pub bounds: MapBounds,
    pub samples: Vec<PixelSample>,
    pub rivers: RiverMask,
    pub min_y: f32,
    pub max_y: f32,
    pub land_min_y: f32,
    pub land_max_y: f32,
    pub max_ocean_depth: f32,
    pub max_lake_depth: f32,
}

pub fn compute_bounds(
    world_gen: &WorldGenerator,
    size: u32,
    region: Option<RegionCrop>,
) -> MapBounds {
    let half_world = f64::from(world_gen.config().world_size_meters) * 0.5;
    let (min_x, max_x, min_z, max_z) = if let Some(crop) = region {
        let min_x = (crop.x - crop.radius).max(-half_world);
        let max_x = (crop.x + crop.radius).min(half_world);
        let min_z = (crop.z - crop.radius).max(-half_world);
        let max_z = (crop.z + crop.radius).min(half_world);
        (min_x, max_x, min_z, max_z)
    } else {
        (-half_world, half_world, -half_world, half_world)
    };

    let span_x = (max_x - min_x).max(1.0);
    let span_z = (max_z - min_z).max(1.0);
    let (width, height) = if span_x >= span_z {
        let w = size;
        let h = ((f64::from(size) * (span_z / span_x)).round() as u32).clamp(16, 8192);
        (w, h)
    } else {
        let h = size;
        let w = ((f64::from(size) * (span_x / span_z)).round() as u32).clamp(16, 8192);
        (w, h)
    };

    MapBounds {
        min_x,
        max_x,
        min_z,
        max_z,
        width,
        height,
        m_per_px_x: span_x / f64::from(width),
        m_per_px_z: span_z / f64::from(height),
    }
}

pub fn sample_world(world_gen: &WorldGenerator, bounds: MapBounds) -> SampledWorld {
    let total = bounds.width as usize * bounds.height as usize;
    let w = bounds.width as usize;
    let is_landlocked = matches!(world_gen.config().coast_mode, CoastMode::Landlocked);

    let samples: Vec<PixelSample> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let px = idx % w;
            let py = idx / w;
            let wx = bounds.min_x + (px as f64 + 0.5) * bounds.m_per_px_x;
            let wz = bounds.min_z + (py as f64 + 0.5) * bounds.m_per_px_z;

            let terrain = world_gen.sample_terrain(wx, wz);
            let carved_y = terrain.carve.carved_surface_y;
            let gw = world_gen.sample_groundwater_y(wx, wz);
            let traits = world_gen.sample_traits(wx, wz, carved_y, gw);
            let material = world_gen.sample_surface_material(wx, wz, &terrain, traits);

            let (water_y, is_ocean) = match terrain.carve.lake_water_y {
                Some(wy) => (wy, !is_landlocked && wy.abs() < 1e-3),
                None => (f32::NAN, false),
            };

            PixelSample {
                carved_y,
                water_y,
                is_ocean,
                material,
            }
        })
        .collect();

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut land_min_y = f32::INFINITY;
    let mut land_max_y = f32::NEG_INFINITY;
    let mut max_ocean_depth = 0.0_f32;
    let mut max_lake_depth = 0.0_f32;
    for s in &samples {
        min_y = min_y.min(s.carved_y);
        max_y = max_y.max(s.carved_y);
        if s.water_y.is_finite() {
            let depth = (s.water_y - s.carved_y).max(0.0);
            if s.is_ocean {
                max_ocean_depth = max_ocean_depth.max(depth);
            } else {
                max_lake_depth = max_lake_depth.max(depth);
            }
        } else {
            land_min_y = land_min_y.min(s.carved_y);
            land_max_y = land_max_y.max(s.carved_y);
        }
    }
    if !land_min_y.is_finite() || !land_max_y.is_finite() {
        land_min_y = min_y;
        land_max_y = max_y;
    }
    max_ocean_depth = max_ocean_depth.max(10.0);
    max_lake_depth = max_lake_depth.max(5.0);

    let rivers = rasterize_rivers(world_gen, &bounds);

    SampledWorld {
        bounds,
        samples,
        rivers,
        min_y,
        max_y,
        land_min_y,
        land_max_y,
        max_ocean_depth,
        max_lake_depth,
    }
}

fn rasterize_rivers(world_gen: &WorldGenerator, bounds: &MapBounds) -> RiverMask {
    let w = bounds.width as usize;
    let h = bounds.height as usize;
    let total = w * h;
    let mut coverage = vec![0.0_f32; total];
    let mut width_m = vec![0.0_f32; total];

    let m_per_px = f64::midpoint(bounds.m_per_px_x, bounds.m_per_px_z);
    let max_px = bounds.width as i32 - 1;
    let max_py = bounds.height as i32 - 1;

    for seg in world_gen.hydrology().segments() {
        let ax = f64::from(seg.ax);
        let az = f64::from(seg.az);
        let bx = ax + f64::from(seg.dx);
        let bz = az + f64::from(seg.dz);

        let x0 = ((ax - bounds.min_x) / bounds.m_per_px_x) as f32;
        let y0 = ((az - bounds.min_z) / bounds.m_per_px_z) as f32;
        let x1 = ((bx - bounds.min_x) / bounds.m_per_px_x) as f32;
        let y1 = ((bz - bounds.min_z) / bounds.m_per_px_z) as f32;

        let half_w_px = (f64::from(seg.channel_half_width) / m_per_px).max(0.65) as f32;
        let pad = half_w_px.ceil() as i32 + 1;

        let min_px = (x0.min(x1).floor() as i32 - pad).clamp(0, max_px);
        let max_box_px = (x0.max(x1).ceil() as i32 + pad).clamp(0, max_px);
        let min_py = (y0.min(y1).floor() as i32 - pad).clamp(0, max_py);
        let max_box_py = (y0.max(y1).ceil() as i32 + pad).clamp(0, max_py);
        if min_px > max_box_px || min_py > max_box_py {
            continue;
        }

        let sdx = x1 - x0;
        let sdy = y1 - y0;
        let len_sq = sdx * sdx + sdy * sdy;
        let inv_len_sq = if len_sq > 1e-8 { 1.0 / len_sq } else { 0.0 };
        let ch_width_m = seg.channel_half_width * 2.0;

        for py in min_py..=max_box_py {
            let cy = py as f32 + 0.5;
            let row = py as usize * w;
            for px in min_px..=max_box_px {
                let cx = px as f32 + 0.5;
                let vx = cx - x0;
                let vy = cy - y0;
                let t = ((vx * sdx + vy * sdy) * inv_len_sq).clamp(0.0, 1.0);
                let dx = vx - t * sdx;
                let dy = vy - t * sdy;
                let dist = (dx * dx + dy * dy).sqrt();
                let cov = (half_w_px + 0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let idx = row + px as usize;
                    if cov > coverage[idx] {
                        coverage[idx] = cov;
                    }
                    if ch_width_m > width_m[idx] {
                        width_m[idx] = ch_width_m;
                    }
                }
            }
        }
    }

    RiverMask { coverage, width_m }
}

pub fn render_topology(world: &SampledWorld, contour_interval_m: f32) -> Vec<u8> {
    let w = world.bounds.width as usize;
    let h = world.bounds.height as usize;
    let mut rgb = vec![0u8; w * h * 3];

    let do_contours = contour_interval_m.is_finite() && contour_interval_m > 0.0;
    let contour_inv = if do_contours {
        1.0 / contour_interval_m
    } else {
        0.0
    };
    let land_span = (world.land_max_y - world.land_min_y).max(1.0);

    rgb.par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(py, row_buf)| {
            for px in 0..w {
                let idx = py * w + px;
                let s = world.samples[idx];
                let shade = compute_hillshade(world, px, py, 1.8, 0.55, 1.18);

                let mut color = if s.water_y.is_finite() {
                    let depth = (s.water_y - s.carved_y).max(0.0);
                    if s.is_ocean {
                        let t = (depth / world.max_ocean_depth).clamp(0.0, 1.0);
                        let base = lerp_rgb([126, 174, 210], [56, 98, 146], t);
                        let water_shade = compute_hillshade(world, px, py, 0.7, 0.88, 1.06);
                        apply_shade(base, water_shade)
                    } else {
                        let t = (depth / world.max_lake_depth).clamp(0.0, 1.0);
                        lerp_rgb([138, 184, 214], [96, 146, 186], t)
                    }
                } else {
                    let t = ((s.carved_y - world.land_min_y) / land_span).clamp(0.0, 1.0);
                    apply_shade(hypsometric_color(t), shade)
                };

                if !s.water_y.is_finite() {
                    let cov = world.rivers.coverage[idx];
                    if cov > 0.0 {
                        color = lerp_rgb(color, [64, 128, 186], cov * 0.42);
                    }
                }

                if !s.water_y.is_finite() {
                    let has_water_neighbor = has_water_4_neighbor(world, px, py);
                    if has_water_neighbor {
                        color = lerp_rgb(color, [32, 62, 92], 0.62);
                    } else if do_contours {
                        let band = (s.carved_y * contour_inv).floor() as i32;
                        let mut is_contour = false;

                        if px + 1 < w {
                            let r = world.samples[idx + 1];
                            if !r.water_y.is_finite()
                                && (r.carved_y * contour_inv).floor() as i32 != band
                            {
                                is_contour = true;
                            }
                        }
                        if !is_contour && py + 1 < h {
                            let d = world.samples[idx + w];
                            if !d.water_y.is_finite()
                                && (d.carved_y * contour_inv).floor() as i32 != band
                            {
                                is_contour = true;
                            }
                        }

                        if is_contour {
                            color = lerp_rgb(color, [36, 30, 24], 0.50);
                        }
                    }
                }

                let dst = px * 3;
                row_buf[dst] = color[0];
                row_buf[dst + 1] = color[1];
                row_buf[dst + 2] = color[2];
            }
        });

    rgb
}

pub fn render_surface(world: &SampledWorld) -> Vec<u8> {
    let w = world.bounds.width as usize;
    let h = world.bounds.height as usize;
    let mut rgb = vec![0u8; w * h * 3];

    rgb.par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(py, row_buf)| {
            for px in 0..w {
                let idx = py * w + px;
                let s = world.samples[idx];

                let mut color = if s.water_y.is_finite() {
                    let depth = (s.water_y - s.carved_y).max(0.0);
                    if s.is_ocean {
                        let t = (depth / 32.0).clamp(0.0, 1.0);
                        lerp_rgb([64, 142, 198], [18, 52, 114], t)
                    } else {
                        let t = (depth / 16.0).clamp(0.0, 1.0);
                        lerp_rgb([68, 168, 222], [30, 108, 178], t)
                    }
                } else {
                    let shade = compute_hillshade(world, px, py, 1.1, 0.78, 1.12);
                    apply_shade(surface_material_color(s.material), shade)
                };

                if !s.water_y.is_finite() {
                    let cov = world.rivers.coverage[idx];
                    if cov > 0.0 {
                        let width_t = ((world.rivers.width_m[idx] - 6.0) / 50.0).clamp(0.0, 1.0);
                        let river_rgb = lerp_rgb([52, 148, 232], [24, 96, 192], width_t);
                        color = lerp_rgb(color, river_rgb, cov);
                    }
                }

                let dst = px * 3;
                row_buf[dst] = color[0];
                row_buf[dst + 1] = color[1];
                row_buf[dst + 2] = color[2];
            }
        });

    rgb
}

fn has_water_4_neighbor(world: &SampledWorld, px: usize, py: usize) -> bool {
    let w = world.bounds.width as usize;
    let h = world.bounds.height as usize;
    let idx = py * w + px;
    (px > 0 && world.samples[idx - 1].water_y.is_finite())
        || (px + 1 < w && world.samples[idx + 1].water_y.is_finite())
        || (py > 0 && world.samples[idx - w].water_y.is_finite())
        || (py + 1 < h && world.samples[idx + w].water_y.is_finite())
}

fn compute_hillshade(
    world: &SampledWorld,
    px: usize,
    py: usize,
    exaggeration: f32,
    min_shade: f32,
    max_shade: f32,
) -> f32 {
    let w = world.bounds.width as usize;
    let h = world.bounds.height as usize;

    let x_l = px.saturating_sub(1);
    let x_r = (px + 1).min(w - 1);
    let y_u = py.saturating_sub(1);
    let y_d = (py + 1).min(h - 1);

    let span_x = (x_r - x_l).max(1) as f32 * world.bounds.m_per_px_x as f32;
    let span_z = (y_d - y_u).max(1) as f32 * world.bounds.m_per_px_z as f32;

    let h_l = world.samples[py * w + x_l].carved_y;
    let h_r = world.samples[py * w + x_r].carved_y;
    let h_u = world.samples[y_u * w + px].carved_y;
    let h_d = world.samples[y_d * w + px].carved_y;

    let grad_x = ((h_r - h_l) / span_x) * exaggeration;
    let grad_z = ((h_d - h_u) / span_z) * exaggeration;

    let nx = -grad_x;
    let ny = 1.0_f32;
    let nz = -grad_z;
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
    let dot = (nx * -0.55 + ny * 0.74 + nz * -0.39) * inv_len;
    let t = dot.clamp(0.0, 1.0);
    min_shade + (max_shade - min_shade) * t
}

fn hypsometric_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.15 {
        lerp_rgb([156, 186, 114], [102, 160, 82], t / 0.15)
    } else if t < 0.35 {
        lerp_rgb([102, 160, 82], [74, 134, 66], (t - 0.15) / 0.20)
    } else if t < 0.55 {
        lerp_rgb([74, 134, 66], [178, 158, 98], (t - 0.35) / 0.20)
    } else if t < 0.75 {
        lerp_rgb([178, 158, 98], [154, 118, 86], (t - 0.55) / 0.20)
    } else if t < 0.90 {
        lerp_rgb([154, 118, 86], [148, 144, 146], (t - 0.75) / 0.15)
    } else {
        lerp_rgb([148, 144, 146], [238, 240, 244], (t - 0.90) / 0.10)
    }
}

const fn surface_material_color(material: SurfaceMaterial) -> [u8; 3] {
    match material {
        SurfaceMaterial::Grass => [96, 158, 66],
        SurfaceMaterial::Soil => [124, 88, 54],
        SurfaceMaterial::Sand => [226, 204, 136],
        SurfaceMaterial::Gravel => [152, 148, 142],
        SurfaceMaterial::Bedrock(kind) => match kind {
            BedrockKind::Gneiss => [116, 112, 124],
            BedrockKind::Granite => [174, 148, 146],
            BedrockKind::Slate => [68, 82, 102],
            BedrockKind::Shale => [88, 82, 72],
            BedrockKind::Sandstone => [206, 162, 104],
            BedrockKind::Limestone => [210, 206, 186],
            BedrockKind::Marble => [240, 240, 244],
            BedrockKind::Porphyry => [148, 62, 88],
        },
    }
}

fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t).round() as u8,
    ]
}

fn apply_shade(rgb: [u8; 3], shade: f32) -> [u8; 3] {
    [
        (f32::from(rgb[0]) * shade).clamp(0.0, 255.0) as u8,
        (f32::from(rgb[1]) * shade).clamp(0.0, 255.0) as u8,
        (f32::from(rgb[2]) * shade).clamp(0.0, 255.0) as u8,
    ]
}
