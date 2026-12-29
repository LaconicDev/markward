struct FrameUniform {
    view_proj: mat4x4<f32>,
    camera_local: vec3<f32>,
    near_plane: f32,
    origin_chunk: vec3<i32>,
    _pad: u32,
    sun_dir: vec3<f32>,
    fog_start: f32,
    sun_color: vec3<f32>,
    fog_end: f32,
    ambient_color: vec3<f32>,
    fog_height_falloff: f32,
    fog_color: vec3<f32>,
    fog_base_height: f32,
};

struct ChunkGpuMeta {
    chunk_coord: vec3<i32>,
    _pad: i32,
};

struct PackedVoxelFace {
    word0: u32,
    word1: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(1) @binding(0) var voxel_textures: texture_2d_array<f32>;
@group(1) @binding(1) var voxel_sampler: sampler;
@group(2) @binding(0) var<storage, read> chunk_metas: array<ChunkGpuMeta>;
@group(3) @binding(0) var<storage, read> chunk_faces: array<PackedVoxelFace>;

struct DecodedVertex {
    local_pos: vec3<f32>,
    world_y: f32,
    normal: vec3<f32>,
    uv: vec2<f32>,
    ao: f32,
    tex_layer: u32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_layer: u32,
    @location(2) @interpolate(flat) normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) local_pos: vec3<f32>,
    @location(5) world_y: f32,
};

const AO_CURVE: array<f32, 4> = array<f32, 4>(0.45, 0.65, 0.82, 1.0);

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
    let tex_layer = packed.word1 & 65535u;

    let corner = corner_for_vertex(tri_vert, diag_flip);
    let du = select(0u, 1u, corner == 1u || corner == 2u);
    let dv = select(0u, 1u, corner == 2u || corner == 3u);
    let ao_level = (ao_packed >> (corner * 2u)) & 3u;

    var vx = 0u;
    var vy = 0u;
    var vz = 0u;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var uv = vec2<f32>(0.0, 0.0);

    switch face_dir {
        case 0u: {
            vx = fx + 1u;
            vy = fy + du;
            vz = fz + dv;
            normal = vec3<f32>(1.0, 0.0, 0.0);
            uv = vec2<f32>(32.0 - f32(vz), 32.0 - f32(vy));
        }
        case 1u: {
            vx = fx;
            vy = fy + dv;
            vz = fz + du;
            normal = vec3<f32>(-1.0, 0.0, 0.0);
            uv = vec2<f32>(f32(vz), 32.0 - f32(vy));
        }
        case 2u: {
            vx = fx + dv;
            vy = fy + 1u;
            vz = fz + du;
            normal = vec3<f32>(0.0, 1.0, 0.0);
            uv = vec2<f32>(f32(vx), f32(vz));
        }
        case 3u: {
            vx = fx + du;
            vy = fy;
            vz = fz + dv;
            normal = vec3<f32>(0.0, -1.0, 0.0);
            uv = vec2<f32>(f32(vx), 32.0 - f32(vz));
        }
        case 4u: {
            vx = fx + du;
            vy = fy + dv;
            vz = fz + 1u;
            normal = vec3<f32>(0.0, 0.0, 1.0);
            uv = vec2<f32>(f32(vx), 32.0 - f32(vy));
        }
        default: {
            vx = fx + dv;
            vy = fy + du;
            vz = fz;
            normal = vec3<f32>(0.0, 0.0, -1.0);
            uv = vec2<f32>(32.0 - f32(vx), 32.0 - f32(vy));
        }
    }

    let chunk_coord = chunk_metas[instance_idx].chunk_coord;
    let rel_chunk = chunk_coord - frame.origin_chunk;
    let local_pos = vec3<f32>(rel_chunk) * 16.0 + vec3<f32>(f32(vx), f32(vy), f32(vz)) * 0.5;
    let world_y = f32(chunk_coord.y) * 16.0 + f32(vy) * 0.5;

    var decoded: DecodedVertex;
    decoded.local_pos = local_pos;
    decoded.world_y = world_y;
    decoded.normal = normal;
    decoded.uv = uv;
    decoded.ao = AO_CURVE[ao_level];
    decoded.tex_layer = tex_layer;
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
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let albedo = textureSample(voxel_textures, voxel_sampler, in.uv, i32(in.tex_layer)).rgb;

    let ndotl = max(dot(in.normal, frame.sun_dir), 0.0);
    let hemi = in.normal.y * 0.5 + 0.5;
    let ambient = frame.ambient_color * mix(0.65, 1.15, hemi);
    let lit = albedo * (ambient + frame.sun_color * ndotl) * in.ao;

    var final_color = lit;
    if frame.fog_end > frame.fog_start {
        let dist = length(in.local_pos - frame.camera_local);
        let dist_range = max(frame.fog_end - frame.fog_start, 0.001);
        let dist_t = clamp((dist - frame.fog_start) / dist_range, 0.0, 1.0);
        let height_above = max(in.world_y - frame.fog_base_height, 0.0);
        let height_weight = exp(-height_above * frame.fog_height_falloff);
        let fog_t = clamp(dist_t * mix(0.65, 1.0, height_weight), 0.0, 1.0);
        let smooth_fog = fog_t * fog_t * (3.0 - 2.0 * fog_t);
        final_color = mix(lit, frame.fog_color, smooth_fog);
    }

    return vec4<f32>(final_color, 1.0);
}

@fragment
fn fs_water(in: VertexOutput) -> @location(0) vec4<f32> {
    let water_albedo = vec3<f32>(0.12, 0.45, 0.68);
    let ndotl = max(dot(in.normal, frame.sun_dir), 0.0);
    let hemi = in.normal.y * 0.5 + 0.5;
    let ambient = frame.ambient_color * mix(0.65, 1.15, hemi);
    let lit = water_albedo * (ambient + frame.sun_color * ndotl);

    var final_color = lit;
    if frame.fog_end > frame.fog_start {
        let dist = length(in.local_pos - frame.camera_local);
        let dist_range = max(frame.fog_end - frame.fog_start, 0.001);
        let dist_t = clamp((dist - frame.fog_start) / dist_range, 0.0, 1.0);
        let height_above = max(in.world_y - frame.fog_base_height, 0.0);
        let height_weight = exp(-height_above * frame.fog_height_falloff);
        let fog_t = clamp(dist_t * mix(0.65, 1.0, height_weight), 0.0, 1.0);
        let smooth_fog = fog_t * fog_t * (3.0 - 2.0 * fog_t);
        final_color = mix(lit, frame.fog_color, smooth_fog);
    }

    return vec4<f32>(final_color, 0.60);
}
