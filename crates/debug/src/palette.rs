use markward_worldgen::BedrockKind;

pub fn elevation_color(y: f32) -> [u8; 3] {
    if y < -12.0 {
        [18, 46, 98]
    } else if y < 0.0 {
        let t = ((y + 12.0) / 12.0).clamp(0.0, 1.0);
        lerp_rgb([28, 72, 138], [86, 152, 206], t)
    } else if y < 4.0 {
        let t = (y / 4.0).clamp(0.0, 1.0);
        lerp_rgb([188, 198, 132], [114, 166, 86], t)
    } else if y < 35.0 {
        let t = ((y - 4.0) / 31.0).clamp(0.0, 1.0);
        lerp_rgb([114, 166, 86], [76, 128, 62], t)
    } else if y < 85.0 {
        let t = ((y - 35.0) / 50.0).clamp(0.0, 1.0);
        lerp_rgb([76, 128, 62], [156, 138, 102], t)
    } else if y < 145.0 {
        let t = ((y - 85.0) / 60.0).clamp(0.0, 1.0);
        lerp_rgb([156, 138, 102], [136, 136, 142], t)
    } else {
        let t = ((y - 145.0) / 70.0).clamp(0.0, 1.0);
        lerp_rgb([136, 136, 142], [238, 240, 245], t)
    }
}

pub fn heat_ramp(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.25 {
        lerp_rgb([30, 38, 120], [32, 136, 184], t / 0.25)
    } else if t < 0.50 {
        lerp_rgb([32, 136, 184], [76, 186, 98], (t - 0.25) / 0.25)
    } else if t < 0.75 {
        lerp_rgb([76, 186, 98], [236, 198, 56], (t - 0.50) / 0.25)
    } else {
        lerp_rgb([236, 198, 56], [220, 56, 46], (t - 0.75) / 0.25)
    }
}

pub fn diverging_water_depth(depth_m: f32) -> [u8; 3] {
    if depth_m < 0.0 {
        let t = (-depth_m / 12.0).clamp(0.0, 1.0);
        lerp_rgb([110, 196, 246], [20, 64, 170], t)
    } else if depth_m < 2.0 {
        let t = (depth_m / 2.0).clamp(0.0, 1.0);
        lerp_rgb([178, 224, 176], [232, 222, 148], t)
    } else {
        let t = ((depth_m - 2.0) / 28.0).clamp(0.0, 1.0);
        lerp_rgb([232, 222, 148], [156, 86, 44], t)
    }
}

pub const fn bedrock_color(kind: BedrockKind) -> [u8; 3] {
    match kind {
        BedrockKind::Gneiss => [116, 114, 122],
        BedrockKind::Granite => [162, 144, 142],
        BedrockKind::Slate => [72, 82, 96],
        BedrockKind::Shale => [92, 86, 78],
        BedrockKind::Sandstone => [204, 168, 112],
        BedrockKind::Limestone => [206, 202, 186],
        BedrockKind::Marble => [236, 236, 240],
        BedrockKind::Porphyry => [138, 64, 86],
    }
}

pub fn province_color(id: u8) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 12] = [
        [204, 96, 84],
        [86, 164, 212],
        [116, 184, 96],
        [220, 172, 72],
        [164, 108, 196],
        [72, 184, 164],
        [218, 124, 68],
        [142, 152, 216],
        [176, 186, 78],
        [206, 108, 156],
        [96, 136, 116],
        [172, 136, 98],
    ];
    PALETTE[usize::from(id) % PALETTE.len()]
}

pub fn material_color(name: &str) -> [u8; 3] {
    match name {
        "air" => [24, 28, 36],
        "grass" => [94, 152, 68],
        "soil" => [124, 88, 56],
        "sand" => [218, 198, 138],
        "gravel" => [146, 142, 136],
        "granite" => bedrock_color(BedrockKind::Granite),
        "sandstone" => bedrock_color(BedrockKind::Sandstone),
        "limestone" => bedrock_color(BedrockKind::Limestone),
        "slate" => bedrock_color(BedrockKind::Slate),
        "gneiss" => bedrock_color(BedrockKind::Gneiss),
        "shale" => bedrock_color(BedrockKind::Shale),
        "marble" => bedrock_color(BedrockKind::Marble),
        "porphyry" => bedrock_color(BedrockKind::Porphyry),
        _ => [210, 64, 210],
    }
}

pub fn material_ascii(name: &str) -> char {
    match name {
        "air" => '.',
        "grass" => 'G',
        "soil" => 'd',
        "sand" => 's',
        "gravel" => 'g',
        "granite" => 'R',
        "sandstone" => 'S',
        "limestone" => 'L',
        "slate" => 'T',
        "gneiss" => 'N',
        "shale" => 'H',
        "marble" => 'M',
        "porphyry" => 'P',
        _ => '?',
    }
}

pub fn shade_ascii(t: f32) -> char {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let idx = ((t.clamp(0.0, 1.0)) * (RAMP.len() - 1) as f32).round() as usize;
    RAMP[idx] as char
}

pub fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t).round() as u8,
    ]
}

pub fn apply_shade(rgb: [u8; 3], shade: f32) -> [u8; 3] {
    [
        (f32::from(rgb[0]) * shade).clamp(0.0, 255.0) as u8,
        (f32::from(rgb[1]) * shade).clamp(0.0, 255.0) as u8,
        (f32::from(rgb[2]) * shade).clamp(0.0, 255.0) as u8,
    ]
}

pub fn set_pixel(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = ((y as u32 * w + x as u32) * 3) as usize;
    buf[idx] = rgb[0];
    buf[idx + 1] = rgb[1];
    buf[idx + 2] = rgb[2];
}

pub fn draw_line(buf: &mut [u8], w: u32, h: u32, p0: [i32; 2], p1: [i32; 2], rgb: [u8; 3]) {
    let mut x0 = p0[0];
    let mut y0 = p0[1];
    let x1 = p1[0];
    let y1 = p1[1];
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        set_pixel(buf, w, h, x0, y0, rgb);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

pub fn draw_cross_marker(
    buf: &mut [u8],
    w: u32,
    h: u32,
    cx: i32,
    cy: i32,
    radius: i32,
    rgb: [u8; 3],
) {
    for d in -radius..=radius {
        set_pixel(buf, w, h, cx + d, cy, rgb);
        set_pixel(buf, w, h, cx, cy + d, rgb);
    }
}

pub fn draw_disc(buf: &mut [u8], w: u32, h: u32, cx: i32, cy: i32, radius: i32, rgb: [u8; 3]) {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= radius * radius {
                set_pixel(buf, w, h, cx + dx, cy + dy, rgb);
            }
        }
    }
}
