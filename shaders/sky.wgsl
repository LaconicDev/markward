struct FrameUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_local: vec3<f32>,
    near_plane: f32,
    origin_chunk: vec3<i32>,
    debug_flags: u32,
    sun_dir: vec3<f32>,
    fog_start: f32,
    sun_color: vec3<f32>,
    fog_end: f32,
    ambient_color: vec3<f32>,
    fog_height_falloff: f32,
    fog_color: vec3<f32>,
    fog_base_height: f32,
    low_fog_color: vec3<f32>,
    low_fog_strength: f32,
    sky_zenith_color: vec3<f32>,
    time_seconds: f32,
    clipmap_ring0_origin: vec2<i32>,
    clipmap_ring0_active: u32,
    macro_normal_end_dist: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_idx: u32) -> VertexOutput {
    var ndc = vec2<f32>(-1.0, -1.0);
    switch vertex_idx {
        case 0u: { ndc = vec2<f32>(-1.0, -1.0); }
        case 1u: { ndc = vec2<f32>(3.0, -1.0); }
        default: { ndc = vec2<f32>(-1.0, 3.0); }
    }
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

fn hash2(p: vec2<i32>) -> f32 {
    var n = (bitcast<u32>(p.x) * 374761393u) ^ (bitcast<u32>(p.y) * 668265263u);
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n & 0xFFFFu) / 65535.0;
}

fn value_noise(p: vec2<f32>) -> f32 {
    let f = floor(p);
    let i = vec2<i32>(i32(f.x), i32(f.y));
    let u = p - f;
    let s = u * u * (3.0 - 2.0 * u);

    let a = hash2(i);
    let b = hash2(i + vec2<i32>(1, 0));
    let c = hash2(i + vec2<i32>(0, 1));
    let d = hash2(i + vec2<i32>(1, 1));

    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm3(p_in: vec2<f32>) -> f32 {
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 3; i = i + 1) {
        val = val + amp * value_noise(p);
        p = rot * p * 2.02 + vec2<f32>(17.1, 31.7);
        amp = amp * 0.5;
    }
    return val;
}

fn fbm5(p_in: vec2<f32>) -> f32 {
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 5; i = i + 1) {
        val = val + amp * value_noise(p);
        p = rot * p * 2.02 + vec2<f32>(17.1, 31.7);
        amp = amp * 0.5;
    }
    return val;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let near_clip = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near_local = near_clip.xyz / near_clip.w;
    let ray_dir = normalize(near_local - frame.camera_local);
    let up = clamp(ray_dir.y, 0.0, 1.0);
    let zenith_t = pow(up, 0.55);
    let sun_align = max(dot(ray_dir, frame.sun_dir), 0.0);
    let horizon_band = pow(1.0 - up, 3.0);
    let sun_glow = pow(sun_align, 8.0) * 0.10 * mix(0.35, 1.0, horizon_band);
    var sky_color = mix(frame.fog_color, frame.sky_zenith_color, zenith_t) + frame.sun_color * sun_glow;

    if ray_dir.y > 0.015 {
        let dome_uv = ray_dir.xz / (ray_dir.y + 0.14);
        let drift = vec2<f32>(frame.time_seconds * 0.006, frame.time_seconds * 0.0025);
        let base_p = dome_uv * 1.15 + drift;

        let warp = vec2<f32>(
            fbm3(base_p * 0.55 + vec2<f32>(3.7, 1.9)),
            fbm3(base_p * 0.55 + vec2<f32>(8.3, 5.2)),
        );
        let warped_p = base_p + (warp - 0.5) * 0.65;
        let d = smoothstep(0.47, 0.78, fbm5(warped_p));

        let sun_xz_len = length(frame.sun_dir.xz);
        let sun_step = select(vec2<f32>(0.10, 0.0), (frame.sun_dir.xz / sun_xz_len) * 0.14, sun_xz_len > 0.001);
        let d_sun = smoothstep(0.47, 0.78, fbm5(warped_p + sun_step));

        let shade = clamp(0.65 + (d - d_sun) * 1.6, 0.15, 1.0);
        let self_occ = mix(1.0, 0.72, d);
        let lit_factor = clamp(shade * self_occ, 0.20, 1.0);

        let cloud_shadow = mix(frame.sky_zenith_color * 0.65, frame.low_fog_color * 0.68, 0.72);
        let cloud_lit = mix(vec3<f32>(0.76, 0.79, 0.82), frame.sun_color * 0.90, 0.45);
        let silver = pow(sun_align, 6.0) * (1.0 - d * 0.55) * 0.25;
        let cloud_color = mix(cloud_shadow, cloud_lit, lit_factor) + frame.sun_color * silver;

        let horizon_mask = smoothstep(0.02, 0.24, ray_dir.y);
        let hazed_cloud = mix(cloud_color, sky_color, (1.0 - horizon_mask) * 0.55);
        let cloud_alpha = d * horizon_mask * 0.85;
        sky_color = mix(sky_color, hazed_cloud, cloud_alpha);
    }

    return vec4<f32>(sky_color, 1.0);
}
