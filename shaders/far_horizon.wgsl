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

struct ClipmapRingGpu {
    origin: vec2<i32>,
    inner_min: vec2<i32>,
    inner_max: vec2<i32>,
    scale_chunks: i32,
    is_active: u32,
};

struct FarHorizonUniform {
    rings: array<ClipmapRingGpu, 3>,
    inner_cutout_radius: f32,
    outer_radius: f32,
    vertical_bias: f32,
    bias_end_radius: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(1) @binding(0) var<uniform> horizon: FarHorizonUniform;
@group(1) @binding(1) var height_tex: texture_2d_array<f32>;
@group(1) @binding(2) var albedo_tex: texture_2d_array<f32>;
@group(1) @binding(3) var normal_tex: texture_2d_array<f32>;
@group(1) @binding(4) var horizon_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_pos: vec3<f32>,
    @location(2) world_y: f32,
    @location(3) @interpolate(flat) ring_idx: u32,
};

fn degenerate_output(ring_idx: u32) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0, 0.0);
    out.local_pos = vec3<f32>(0.0, 0.0, 0.0);
    out.world_y = 0.0;
    out.ring_idx = ring_idx;
    return out;
}

fn sample_height(gx: i32, gz: i32, ring_idx: u32) -> f32 {
    let tx = i32(bitcast<u32>(gx) & 255u);
    let tz = i32(bitcast<u32>(gz) & 255u);
    return textureLoad(height_tex, vec2<i32>(tx, tz), i32(ring_idx), 0).r;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) ring_idx: u32,
) -> VertexOutput {
    let ring = horizon.rings[ring_idx];
    if ring.is_active == 0u {
        return degenerate_output(ring_idx);
    }

    let quad_idx = vertex_idx / 6u;
    let tri_vert = vertex_idx % 6u;
    let qx = i32(quad_idx % 248u);
    let qz = i32(quad_idx / 248u);

    if ring_idx > 0u
        && qx >= ring.inner_min.x
        && qx < ring.inner_max.x
        && qz >= ring.inner_min.y
        && qz < ring.inner_max.y
    {
        return degenerate_output(ring_idx);
    }

    if ring_idx == 0u && horizon.inner_cutout_radius > 48.0 {
        let center_gx = ring.origin.x + qx;
        let center_gz = ring.origin.y + qz;
        let cx = f32(center_gx * ring.scale_chunks - frame.origin_chunk.x) * 16.0 + 8.0;
        let cz = f32(center_gz * ring.scale_chunks - frame.origin_chunk.z) * 16.0 + 8.0;
        let d = vec2<f32>(cx, cz) - frame.camera_local.xz;
        let r_skip = horizon.inner_cutout_radius - 32.0;
        if dot(d, d) < r_skip * r_skip {
            return degenerate_output(ring_idx);
        }
    }

    var dx = 0;
    var dz = 0;
    switch tri_vert {
        case 0u: { dx = 0; dz = 0; }
        case 1u: { dx = 0; dz = 1; }
        case 2u: { dx = 1; dz = 1; }
        case 3u: { dx = 0; dz = 0; }
        case 4u: { dx = 1; dz = 1; }
        default: { dx = 1; dz = 0; }
    }

    let lx = qx + dx;
    let lz = qz + dz;
    let gx = ring.origin.x + lx;
    let gz = ring.origin.y + lz;

    var h = sample_height(gx, gz, ring_idx);

    if ring_idx + 1u < 3u {
        let edge_dist = min(min(lx, 248 - lx), min(lz, 248 - lz));
        let morph = clamp(1.0 - f32(edge_dist) / 16.0, 0.0, 1.0);
        if morph > 0.0 {
            let odd_x = (lx & 1) != 0;
            let odd_z = (lz & 1) != 0;
            if odd_x && !odd_z {
                let h_avg = 0.5 * (sample_height(gx - 1, gz, ring_idx) + sample_height(gx + 1, gz, ring_idx));
                h = mix(h, h_avg, morph);
            } else if !odd_x && odd_z {
                let h_avg = 0.5 * (sample_height(gx, gz - 1, ring_idx) + sample_height(gx, gz + 1, ring_idx));
                h = mix(h, h_avg, morph);
            } else if odd_x && odd_z {
                let h_avg = 0.5 * (sample_height(gx - 1, gz - 1, ring_idx) + sample_height(gx + 1, gz + 1, ring_idx));
                h = mix(h, h_avg, morph);
            }
        }
    }

    let rel_chunk_x = gx * ring.scale_chunks - frame.origin_chunk.x;
    let rel_chunk_z = gz * ring.scale_chunks - frame.origin_chunk.z;
    let local_x = f32(rel_chunk_x) * 16.0;
    let local_z = f32(rel_chunk_z) * 16.0;
    let v_horiz_dist = length(vec2<f32>(local_x, local_z) - frame.camera_local.xz);
    let bias_end = max(horizon.bias_end_radius, horizon.inner_cutout_radius + 1.0);
    let bias_t = smoothstep(horizon.inner_cutout_radius, bias_end, v_horiz_dist);
    let eff_bias = horizon.vertical_bias * (1.0 - bias_t);
    let world_y = h;
    let local_pos = vec3<f32>(
        local_x,
        h + eff_bias - f32(frame.origin_chunk.y) * 16.0,
        local_z,
    );

    let origin_mod_x = f32(bitcast<u32>(ring.origin.x) & 255u);
    let origin_mod_z = f32(bitcast<u32>(ring.origin.y) & 255u);
    let uv = (vec2<f32>(origin_mod_x + f32(lx), origin_mod_z + f32(lz)) + 0.5) / 256.0;

    var out: VertexOutput;
    out.clip_pos = frame.view_proj * vec4<f32>(local_pos, 1.0);
    out.uv = uv;
    out.local_pos = local_pos;
    out.world_y = world_y;
    out.ring_idx = ring_idx;
    return out;
}

fn apply_ring_debug_tint(color: vec3<f32>, ring_idx: u32) -> vec3<f32> {
    if (frame.debug_flags & 1u) == 0u {
        return color;
    }
    var tint = vec3<f32>(0.25, 0.72, 0.96);
    if ring_idx == 1u {
        tint = vec3<f32>(0.38, 0.48, 0.96);
    } else if ring_idx >= 2u {
        tint = vec3<f32>(0.68, 0.35, 0.92);
    }
    return mix(color, tint, 0.35);
}

fn apply_atmospheric_fog(lit: vec3<f32>, local_pos: vec3<f32>, world_y: f32) -> vec3<f32> {
    if frame.fog_end <= frame.fog_start {
        return lit;
    }
    let delta = local_pos - frame.camera_local;
    let horiz_dist = length(delta.xz);
    let dist_range = max(frame.fog_end - frame.fog_start, 0.001);
    let dist_t = clamp((horiz_dist - frame.fog_start) / dist_range, 0.0, 1.0);

    let view_len = length(delta);
    let view_dir = select(vec3<f32>(0.0, 0.0, -1.0), delta / view_len, view_len > 0.001);
    let sun_align = max(dot(view_dir, frame.sun_dir), 0.0);
    let horizon_color = frame.fog_color + frame.sun_color * (pow(sun_align, 8.0) * 0.10);

    let height_above = max(world_y - frame.fog_base_height, 0.0);
    let low_weight = exp(-height_above * frame.fog_height_falloff);

    let valley_dist_t = smoothstep(0.0, 0.55, dist_t);
    let low_fog_amount = clamp(valley_dist_t * low_weight * frame.low_fog_strength, 0.0, 0.85);

    let mid_haze = smoothstep(0.0, 1.0, dist_t) * mix(0.45, 0.90, low_weight);
    let horizon_fade = smoothstep(0.72, 1.0, dist_t);
    let distance_haze_amount = 1.0 - (1.0 - mid_haze) * (1.0 - horizon_fade);

    let after_low_fog = mix(lit, frame.low_fog_color, low_fog_amount * (1.0 - horizon_fade));
    return mix(after_low_fog, horizon_color, distance_haze_amount);
}

fn sample_bicubic(
    tex: texture_2d_array<f32>,
    samp: sampler,
    uv: vec2<f32>,
    layer: i32,
) -> vec4<f32> {
    let tex_size = 256.0;
    let inv_size = 1.0 / tex_size;
    let tc = uv * tex_size - 0.5;
    let f = fract(tc);
    let base = floor(tc);

    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;

    let s0 = w0 + w1;
    let s1 = w2 + w3;

    let off0 = w1 / s0;
    let off1 = w3 / s1;

    let uv0 = (base - 0.5 + off0) * inv_size;
    let uv1 = (base + 1.5 + off1) * inv_size;

    let c00 = textureSample(tex, samp, vec2<f32>(uv0.x, uv0.y), layer);
    let c10 = textureSample(tex, samp, vec2<f32>(uv1.x, uv0.y), layer);
    let c01 = textureSample(tex, samp, vec2<f32>(uv0.x, uv1.y), layer);
    let c11 = textureSample(tex, samp, vec2<f32>(uv1.x, uv1.y), layer);

    return (c00 * s0.x + c10 * s1.x) * s0.y + (c01 * s0.x + c11 * s1.x) * s1.y;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let albedo_sample = sample_bicubic(albedo_tex, horizon_sampler, in.uv, i32(in.ring_idx));
    let normal_sample = sample_bicubic(normal_tex, horizon_sampler, in.uv, i32(in.ring_idx));

    let horiz_dist = length(in.local_pos.xz - frame.camera_local.xz);
    if horiz_dist < horizon.inner_cutout_radius
        || horiz_dist > horizon.outer_radius
        || albedo_sample.a < 0.5
    {
        discard;
    }

    let n_raw = normal_sample.xyz * 2.0 - 1.0;
    let n_len = length(n_raw);
    let normal = select(vec3<f32>(0.0, 1.0, 0.0), n_raw / n_len, n_len > 0.001);

    let ndotl = max(dot(normal, frame.sun_dir), 0.0);
    let hemi = normal.y * 0.5 + 0.5;
    let ambient = frame.ambient_color * mix(0.65, 1.15, hemi);
    let lit = apply_ring_debug_tint(albedo_sample.rgb * (ambient + frame.sun_color * ndotl), in.ring_idx);

    let final_color = apply_atmospheric_fog(lit, in.local_pos, in.world_y);
    return vec4<f32>(final_color, 1.0);
}
