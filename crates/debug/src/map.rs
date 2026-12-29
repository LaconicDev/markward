use std::fs;

use rayon::prelude::*;

use crate::cli::{MapArgs, MapLayer, OutputFormat};
use crate::palette::{
    apply_shade, bedrock_color, diverging_water_depth, draw_cross_marker, draw_disc, draw_line,
    elevation_color, heat_ramp, lerp_rgb, material_ascii, material_color, province_color,
    set_pixel, shade_ascii,
};
use crate::summary::estimate_surface_material;
use crate::{LoadedWorld, default_out_path};

struct SampleData {
    rgb: [u8; 3],
    ascii: char,
    scalar: f32,
}

struct MapBounds {
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
    width: u32,
    height: u32,
    m_per_px_x: f64,
    m_per_px_z: f64,
}

pub fn run(args: &MapArgs) -> Result<(), String> {
    let loaded = LoadedWorld::load(&args.source)?;
    let world_gen = &loaded.generator;
    let bounds = compute_bounds(&loaded, args)?;

    let samples: Vec<SampleData> = (0..(bounds.width as usize * bounds.height as usize))
        .into_par_iter()
        .map(|idx| {
            let px = idx % bounds.width as usize;
            let pz = idx / bounds.width as usize;
            let wx = bounds.min_x + (px as f64 + 0.5) * bounds.m_per_px_x;
            let wz = bounds.min_z + (pz as f64 + 0.5) * bounds.m_per_px_z;
            sample_pixel(world_gen, args.layer, wx, wz)
        })
        .collect();

    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for s in &samples {
        if s.scalar.is_finite() {
            min_val = min_val.min(s.scalar);
            max_val = max_val.max(s.scalar);
        }
    }

    println!("=== Map [{}] ===", args.layer.slug());
    println!(
        "bounds_x=[{:.1}, {:.1}] m, bounds_z=[{:.1}, {:.1}] m, res={}x{}, scale={:.2} m/px",
        bounds.min_x,
        bounds.max_x,
        bounds.min_z,
        bounds.max_z,
        bounds.width,
        bounds.height,
        bounds.m_per_px_x
    );
    if min_val.is_finite() && max_val.is_finite() {
        println!("value_range=[{min_val:.3}, {max_val:.3}]");
    }

    if matches!(args.format, OutputFormat::Png | OutputFormat::Both) {
        write_map_png(&loaded, args, &bounds, &samples)?;
    }

    if matches!(args.format, OutputFormat::Ascii | OutputFormat::Both) {
        print_map_ascii(&bounds, &samples);
    }

    Ok(())
}

fn compute_bounds(loaded: &LoadedWorld, args: &MapArgs) -> Result<MapBounds, String> {
    let world_size = f64::from(loaded.generator.config().world_size_meters);
    let half_world = world_size * 0.5;
    let (center_x, center_z, half_span) = if args.whole_world {
        (0.0, 0.0, half_world)
    } else {
        let (cx, cz, _) = loaded.resolve_xz(args.x, args.z, args.target)?;
        (cx, cz, args.radius.max(8.0))
    };

    let min_x = (center_x - half_span).max(-half_world);
    let max_x = (center_x + half_span).min(half_world);
    let min_z = (center_z - half_span).max(-half_world);
    let max_z = (center_z + half_span).min(half_world);
    let span_x = (max_x - min_x).max(1.0);
    let span_z = (max_z - min_z).max(1.0);

    let default_px = if matches!(args.format, OutputFormat::Ascii) {
        64
    } else {
        512
    };
    let width = if let Some(step) = args.step {
        ((span_x / step.max(0.25)).round() as u32).clamp(16, 2048)
    } else {
        args.size.unwrap_or(default_px).clamp(16, 2048)
    };
    let height = ((f64::from(width) * (span_z / span_x)).round() as u32).clamp(16, 2048);
    Ok(MapBounds {
        min_x,
        max_x,
        min_z,
        max_z,
        width,
        height,
        m_per_px_x: span_x / f64::from(width),
        m_per_px_z: span_z / f64::from(height),
    })
}

fn write_map_png(
    loaded: &LoadedWorld,
    args: &MapArgs,
    bounds: &MapBounds,
    samples: &[SampleData],
) -> Result<(), String> {
    let w = bounds.width;
    let h = bounds.height;
    let mut rgb_buf = vec![0u8; w as usize * h as usize * 3];
    for (i, s) in samples.iter().enumerate() {
        rgb_buf[i * 3] = s.rgb[0];
        rgb_buf[i * 3 + 1] = s.rgb[1];
        rgb_buf[i * 3 + 2] = s.rgb[2];
    }

    if args.chunk_grid {
        let grid_rgb = [40, 40, 40];
        let first_cx = (bounds.min_x / 16.0).ceil() as i32;
        let last_cx = (bounds.max_x / 16.0).floor() as i32;
        for cx in first_cx..=last_cx {
            let px = ((f64::from(cx) * 16.0 - bounds.min_x) / bounds.m_per_px_x).round() as i32;
            for py in 0..h as i32 {
                set_pixel(&mut rgb_buf, w, h, px, py, grid_rgb);
            }
        }
        let first_cz = (bounds.min_z / 16.0).ceil() as i32;
        let last_cz = (bounds.max_z / 16.0).floor() as i32;
        for cz in first_cz..=last_cz {
            let py = ((f64::from(cz) * 16.0 - bounds.min_z) / bounds.m_per_px_z).round() as i32;
            for px in 0..w as i32 {
                set_pixel(&mut rgb_buf, w, h, px, py, grid_rgb);
            }
        }
    }

    if let Some(cap) = loaded.capture.as_ref() {
        let cam_px = ((cap.player_eye[0] - bounds.min_x) / bounds.m_per_px_x).round() as i32;
        let cam_py = ((cap.player_eye[2] - bounds.min_z) / bounds.m_per_px_z).round() as i32;
        let dir_x = f64::from(cap.yaw.sin()) * 14.0;
        let dir_z = f64::from(-cap.yaw.cos()) * 14.0;
        draw_disc(&mut rgb_buf, w, h, cam_px, cam_py, 3, [0, 255, 255]);
        draw_line(
            &mut rgb_buf,
            w,
            h,
            [cam_px, cam_py],
            [cam_px + dir_x.round() as i32, cam_py + dir_z.round() as i32],
            [0, 255, 255],
        );
        println!(
            "marker_camera:    ({:.1}, {:.1}) -> px=({cam_px}, {cam_py}) [cyan arrow]",
            cap.player_eye[0], cap.player_eye[2]
        );
        if let Some(hit) = cap.raycast_hit.as_ref() {
            let hit_px = ((hit.world_pos[0] - bounds.min_x) / bounds.m_per_px_x).round() as i32;
            let hit_py = ((hit.world_pos[2] - bounds.min_z) / bounds.m_per_px_z).round() as i32;
            draw_cross_marker(&mut rgb_buf, w, h, hit_px, hit_py, 5, [255, 0, 255]);
            println!(
                "marker_hit:       ({:.1}, {:.1}) -> px=({hit_px}, {hit_py}) [magenta cross]",
                hit.world_pos[0], hit.world_pos[2]
            );
        }
    }

    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| default_out_path(&format!("map_{}.png", args.layer.slug())));
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create output directory: {err}"))?;
    }
    image::save_buffer(&out_path, &rgb_buf, w, h, image::ColorType::Rgb8)
        .map_err(|err| format!("failed to save PNG {}: {err}", out_path.display()))?;
    println!("saved_png:        {}", out_path.display());
    Ok(())
}

fn print_map_ascii(bounds: &MapBounds, samples: &[SampleData]) {
    let cols = bounds.width.min(72) as usize;
    let rows = bounds.height.min(36) as usize;
    println!("ascii_grid ({cols}x{rows}, +X right, +Z down):");
    for r in 0..rows {
        let sy = (r * bounds.height as usize) / rows;
        let mut line = String::with_capacity(cols);
        for c in 0..cols {
            let sx = (c * bounds.width as usize) / cols;
            line.push(samples[sy * bounds.width as usize + sx].ascii);
        }
        println!("{line}");
    }
}

fn sample_pixel(
    world_gen: &markward_worldgen::WorldGenerator,
    layer: MapLayer,
    x: f64,
    z: f64,
) -> SampleData {
    let terrain = world_gen.sample_terrain(x, z);
    let push = terrain.push;
    let carve = terrain.carve;
    let carved_y = carve.carved_surface_y;
    let shade = compute_hillshade(push.grad_x, push.grad_z);

    match layer {
        MapLayer::Composite => sample_composite(world_gen, &terrain, x, z, shade),
        MapLayer::Elevation => SampleData {
            rgb: apply_shade(elevation_color(carved_y), shade),
            ascii: shade_ascii((carved_y + 20.0) / 180.0),
            scalar: carved_y,
        },
        MapLayer::Bedrock => SampleData {
            rgb: apply_shade(elevation_color(push.bedrock_y), shade),
            ascii: shade_ascii((push.bedrock_y + 20.0) / 180.0),
            scalar: push.bedrock_y,
        },
        MapLayer::CarveDepth => scalar_heat(carve.carve_depth, 20.0),
        MapLayer::Slope => scalar_heat(push.slope(), 0.8),
        MapLayer::LooseThickness => scalar_heat(push.loose_thickness, 8.0),
        MapLayer::StrataShift => {
            let t = ((push.strata_shift + 30.0) / 60.0).clamp(0.0, 1.0);
            SampleData {
                rgb: heat_ramp(t),
                ascii: shade_ascii(t),
                scalar: push.strata_shift,
            }
        }
        MapLayer::Hydrology => sample_hydrology(&carve, carved_y, shade),
        MapLayer::WaterTable => {
            let gw = world_gen.sample_groundwater_y(x, z);
            SampleData {
                rgb: apply_shade(elevation_color(gw), shade),
                ascii: shade_ascii((gw + 20.0) / 180.0),
                scalar: gw,
            }
        }
        MapLayer::WaterDepth => {
            let gw = world_gen.sample_groundwater_y(x, z);
            let depth = carved_y - gw;
            SampleData {
                rgb: diverging_water_depth(depth),
                ascii: if depth < 0.0 {
                    '~'
                } else {
                    shade_ascii(depth / 30.0)
                },
                scalar: depth,
            }
        }
        MapLayer::Geology => sample_geology(world_gen, &push, carved_y, x, z, shade),
        MapLayer::Sandiness
        | MapLayer::Clay
        | MapLayer::Peat
        | MapLayer::Fertility
        | MapLayer::Moisture => {
            let gw = world_gen.sample_groundwater_y(x, z);
            let traits = world_gen.sample_traits(x, z, carved_y, gw);
            let v = match layer {
                MapLayer::Sandiness => traits.soil_sandiness,
                MapLayer::Clay => traits.clay_deposit,
                MapLayer::Peat => traits.peat_deposit,
                MapLayer::Fertility => traits.fertility,
                MapLayer::Moisture => traits.moisture,
                _ => 0.0,
            };
            SampleData {
                rgb: heat_ramp(v),
                ascii: shade_ascii(v),
                scalar: v,
            }
        }
        MapLayer::Materials => {
            let gw = world_gen.sample_groundwater_y(x, z);
            let traits = world_gen.sample_traits(x, z, carved_y, gw);
            let mat = estimate_surface_material(
                world_gen,
                x,
                z,
                &terrain,
                gw,
                &traits,
                traits.rock_province,
            );
            SampleData {
                rgb: apply_shade(material_color(mat), shade),
                ascii: material_ascii(mat),
                scalar: carved_y,
            }
        }
    }
}

fn scalar_heat(val: f32, max_range: f32) -> SampleData {
    let t = (val / max_range).clamp(0.0, 1.0);
    SampleData {
        rgb: heat_ramp(t),
        ascii: shade_ascii(t),
        scalar: val,
    }
}

fn sample_composite(
    world_gen: &markward_worldgen::WorldGenerator,
    terrain: &markward_worldgen::TerrainSample,
    x: f64,
    z: f64,
    shade: f32,
) -> SampleData {
    let carved_y = terrain.carve.carved_surface_y;
    let gw = world_gen.sample_groundwater_y(x, z);
    let traits = world_gen.sample_traits(x, z, carved_y, gw);
    let mat =
        estimate_surface_material(world_gen, x, z, terrain, gw, &traits, traits.rock_province);
    let mut rgb = apply_shade(material_color(mat), shade);
    let mut ch = material_ascii(mat);
    if terrain.carve.in_channel {
        rgb = [38, 128, 224];
        ch = '~';
    } else if terrain.carve.lake_water_y.is_some() {
        rgb = [28, 96, 198];
        ch = '=';
    } else if carved_y < 0.0 {
        rgb = lerp_rgb(rgb, [20, 68, 148], 0.65);
        ch = '~';
    }
    SampleData {
        rgb,
        ascii: ch,
        scalar: carved_y,
    }
}

fn sample_hydrology(
    carve: &markward_worldgen::RiverCarveSample,
    carved_y: f32,
    shade: f32,
) -> SampleData {
    let (rgb, ch, val) = if carve.in_channel {
        ([30, 150, 255], '~', 3.0)
    } else if carve.lake_water_y.is_some() {
        ([24, 92, 210], '=', 2.0)
    } else if carved_y < 0.0 {
        ([16, 48, 128], ',', 1.0)
    } else if carve.carve_depth > 0.25 {
        ([124, 176, 112], 'v', 0.5)
    } else if carve.on_shore {
        ([214, 198, 138], '.', 0.25)
    } else {
        (apply_shade([68, 86, 66], shade), ' ', 0.0)
    };
    SampleData {
        rgb,
        ascii: ch,
        scalar: val,
    }
}

fn sample_geology(
    world_gen: &markward_worldgen::WorldGenerator,
    push: &markward_worldgen::PushSample,
    carved_y: f32,
    x: f64,
    z: f64,
    shade: f32,
) -> SampleData {
    let gw = world_gen.sample_groundwater_y(x, z);
    let traits = world_gen.sample_traits(x, z, carved_y, gw);
    let rock = world_gen.sample_bedrock(x, carved_y, z, push.strata_shift, traits.rock_province);
    let rgb = lerp_rgb(
        apply_shade(bedrock_color(rock), shade),
        province_color(traits.rock_province),
        0.22,
    );
    SampleData {
        rgb,
        ascii: material_ascii(rock.voxel_name()),
        scalar: f32::from(traits.rock_province),
    }
}

fn compute_hillshade(grad_x: f32, grad_z: f32) -> f32 {
    let nx = -grad_x;
    let ny = 1.0_f32;
    let nz = -grad_z;
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
    let dot = (nx * 0.45 + ny * 0.78 + nz * 0.42) * inv_len;
    (0.45 + 0.65 * dot.clamp(0.0, 1.0)).clamp(0.35, 1.15)
}
