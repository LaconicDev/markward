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

struct ChunkGpuMeta {
    chunk_coord: vec3<i32>,
    lod_level: u32,
};

struct PackedVoxelFace {
    word0: u32,
    word1: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(1) @binding(0) var voxel_textures: texture_2d_array<f32>;
@group(1) @binding(1) var voxel_sampler: sampler;
@group(1) @binding(2) var macro_normal_tex: texture_2d_array<f32>;
@group(1) @binding(3) var macro_normal_sampler: sampler;
@group(2) @binding(0) var<storage, read> chunk_metas: array<ChunkGpuMeta>;
@group(3) @binding(0) var<storage, read> chunk_faces: array<PackedVoxelFace>;

struct DecodedVertex {
    local_pos: vec3<f32>,
    world_y: f32,
    normal: vec3<f32>,
    uv: vec2<f32>,
    ao: f32,
    tex_layer: u32,
    lod_level: u32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_layer: u32,
    @location(2) @interpolate(flat) normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) local_pos: vec3<f32>,
    @location(5) world_y: f32,
    @location(6) @interpolate(flat) lod_level: u32,
};

const AO_CURVE: array<f32, 4> = array<f32, 4>(0.50, 0.70, 0.88, 1.0);

fn corner_for_vertex(tri_vert: u32, diag_flip: u32) -> u32 {
    if diag_flip == 0u {
        switch tri_vert {
            case 0u: { return 0u; }
            case 1u: { return 1u; }
            case 2u: { return 2u; }
            case 3u: { return 0u; }
            case 4u: { return 2u; }
            default: { return 3u; }
        }
    }
    switch tri_vert {
        case 0u: { return 0u; }
        case 1u: { return 1u; }
        case 2u: { return 3u; }
        case 3u: { return 1u; }
        case 4u: { return 2u; }
        default: { return 3u; }
    }
}

fn decode_vertex(vertex_idx: u32, instance_idx: u32) -> DecodedVertex {
    let face_idx = vertex_idx / 6u;
    let tri_vert = vertex_idx % 6u;
    let packed = chunk_faces[face_idx];

    let fx = packed.word0 & 31u;
    let fy = (packed.word0 >> 5u) & 31u;
    let fz = (packed.word0 >> 10u) & 31u;
    let face_dir = (packed.word0 >> 15u) & 7u;
    let ao_packed = (packed.word0 >> 18u) & 255u;
    let diag_flip = (packed.word0 >> 26u) & 1u;
    let skirt = (packed.word0 >> 27u) & 1u;
    let tex_layer = packed.word1 & 65535u;

    let chunk_meta = chunk_metas[instance_idx];
    let lod_scale = f32(1u << chunk_meta.lod_level);
    let voxel_size = 0.5 * lod_scale;

    let corner = corner_for_vertex(tri_vert, diag_flip);
    let du = select(0u, 1u, corner == 1u || corner == 2u);
    let dv = select(0u, 1u, corner == 2u || corner == 3u);
    let ao_level = (ao_packed >> (corner * 2u)) & 3u;

    var vx = 0u;
    var vy = 0u;
    var vz = 0u;
    var normal = vec3<f32>(0.0, 1.0, 0.0);

    switch face_dir {
        case 0u: {
            vx = fx + 1u;
            vy = fy + du;
            vz = fz + dv;
            normal = vec3<f32>(1.0, 0.0, 0.0);
        }
        case 1u: {
            vx = fx;
            vy = fy + dv;
            vz = fz + du;
            normal = vec3<f32>(-1.0, 0.0, 0.0);
        }
        case 2u: {
            vx = fx + dv;
            vy = fy + 1u;
            vz = fz + du;
            normal = vec3<f32>(0.0, 1.0, 0.0);
        }
        case 3u: {
            vx = fx + du;
            vy = fy;
            vz = fz + dv;
            normal = vec3<f32>(0.0, -1.0, 0.0);
        }
        case 4u: {
            vx = fx + du;
            vy = fy + dv;
            vz = fz + 1u;
            normal = vec3<f32>(0.0, 0.0, 1.0);
        }
        default: {
            vx = fx + dv;
            vy = fy + du;
            vz = fz;
            normal = vec3<f32>(0.0, 0.0, -1.0);
        }
    }

    let vy_signed = i32(vy) - i32(skirt);
    var uv = vec2<f32>(0.0, 0.0);
    switch face_dir {
        case 0u: {
            uv = vec2<f32>(32.0 - f32(vz), 32.0 - f32(vy_signed));
        }
        case 1u: {
            uv = vec2<f32>(f32(vz), 32.0 - f32(vy_signed));
        }
        case 2u: {
            uv = vec2<f32>(f32(vx), f32(vz));
        }
        case 3u: {
            uv = vec2<f32>(f32(vx), 32.0 - f32(vz));
        }
        case 4u: {
            uv = vec2<f32>(f32(vx), 32.0 - f32(vy_signed));
        }
        default: {
            uv = vec2<f32>(32.0 - f32(vx), 32.0 - f32(vy_signed));
        }
    }
    uv = uv * lod_scale;

    let rel_chunk = chunk_meta.chunk_coord - frame.origin_chunk;
    let local_pos = vec3<f32>(rel_chunk) * 16.0 + vec3<f32>(f32(vx), f32(vy_signed), f32(vz)) * voxel_size;
    let world_y = f32(chunk_meta.chunk_coord.y) * 16.0 + f32(vy_signed) * voxel_size;

    var decoded: DecodedVertex;
    decoded.local_pos = local_pos;
    decoded.world_y = world_y;
    decoded.normal = normal;
    decoded.uv = uv;
    decoded.ao = AO_CURVE[ao_level];
    decoded.tex_layer = tex_layer;
    decoded.lod_level = chunk_meta.lod_level;
    return decoded;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOutput {
    let v = decode_vertex(vertex_idx, instance_idx);
    var out: VertexOutput;
    out.clip_pos = frame.view_proj * vec4<f32>(v.local_pos, 1.0);
    out.uv = v.uv;
    out.tex_layer = v.tex_layer;
    out.normal = v.normal;
    out.ao = v.ao;
    out.local_pos = v.local_pos;
    out.world_y = v.world_y;
    out.lod_level = v.lod_level;
    return out;
}

fn apply_lod_debug_tint(color: vec3<f32>, lod_level: u32) -> vec3<f32> {
    if (frame.debug_flags & 1u) == 0u {
        return color;
    }
    var tint = vec3<f32>(0.25, 0.90, 0.35);
    if lod_level == 1u {
        tint = vec3<f32>(0.98, 0.78, 0.20);
    } else if lod_level >= 2u {
        tint = vec3<f32>(0.95, 0.32, 0.25);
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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let albedo = textureSample(voxel_textures, voxel_sampler, in.uv, i32(in.tex_layer)).rgb;

    let view_dist = length(in.local_pos - frame.camera_local);
    let base_mod_x = f32(bitcast<u32>(frame.origin_chunk.x) & 255u);
    let base_mod_z = f32(bitcast<u32>(frame.origin_chunk.z) & 255u);
    let macro_uv = (vec2<f32>(base_mod_x, base_mod_z) + in.local_pos.xz / 16.0 + 0.5) / 256.0;
    let macro_sample = textureSample(macro_normal_tex, macro_normal_sampler, macro_uv, 0);

    let rel_ring0 = vec2<f32>(frame.origin_chunk.xz - frame.clipmap_ring0_origin) + in.local_pos.xz / 16.0;
    let in_ring0 = frame.clipmap_ring0_active != 0u
        && rel_ring0.x >= 0.0 && rel_ring0.x <= 248.0
        && rel_ring0.y >= 0.0 && rel_ring0.y <= 248.0;

    let mn_raw = macro_sample.xyz * 2.0 - 1.0;
    let mn_len = length(mn_raw);
    let macro_normal = select(vec3<f32>(0.0, 1.0, 0.0), mn_raw / mn_len, mn_len > 0.001);

    let blend_mid = smoothstep(24.0, 160.0, view_dist) * 0.80;
    let end_dist = max(frame.macro_normal_end_dist, 320.0);
    let blend_far = smoothstep(160.0, end_dist, view_dist) * 0.20;
    let normal_blend = select(0.0, blend_mid + blend_far, in_ring0 && in.normal.y >= -0.5);
    let mixed_n = mix(in.normal, macro_normal, normal_blend);
    let mixed_len = length(mixed_n);
    let shading_normal = select(macro_normal, mixed_n / mixed_len, mixed_len > 0.001);

    let ao_fade = smoothstep(32.0, 280.0, view_dist);
    let eff_ao = mix(in.ao, 1.0, ao_fade);

    let ndotl = max(dot(shading_normal, frame.sun_dir), 0.0);
    let hemi = shading_normal.y * 0.5 + 0.5;
    let ambient = frame.ambient_color * mix(0.65, 1.15, hemi);
    let lit = apply_lod_debug_tint(albedo * (ambient + frame.sun_color * ndotl) * eff_ao, in.lod_level);

    let final_color = apply_atmospheric_fog(lit, in.local_pos, in.world_y);
    return vec4<f32>(final_color, 1.0);
}

@fragment
fn fs_water(in: VertexOutput) -> @location(0) vec4<f32> {
    let water_albedo = vec3<f32>(0.12, 0.45, 0.68);
    let ndotl = max(dot(in.normal, frame.sun_dir), 0.0);
    let hemi = in.normal.y * 0.5 + 0.5;
    let ambient = frame.ambient_color * mix(0.65, 1.15, hemi);
    let lit = apply_lod_debug_tint(water_albedo * (ambient + frame.sun_color * ndotl), in.lod_level);

    let final_color = apply_atmospheric_fog(lit, in.local_pos, in.world_y);
    return vec4<f32>(final_color, 0.60);
}
