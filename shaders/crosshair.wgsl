struct CrosshairUniform {
    inv_screen: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> crosshair: CrosshairUniform;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    let quad = vid / 6u;
    let corner = vid % 6u;

    var half_size = vec2<f32>(0.0, 0.0);
    var color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    switch quad {
        case 0u: {
            half_size = vec2<f32>(7.0, 2.0);
            color = vec4<f32>(0.0, 0.0, 0.0, 0.72);
        }
        case 1u: {
            half_size = vec2<f32>(2.0, 7.0);
            color = vec4<f32>(0.0, 0.0, 0.0, 0.72);
        }
        case 2u: {
            half_size = vec2<f32>(6.0, 1.0);
            color = vec4<f32>(1.0, 1.0, 1.0, 0.92);
        }
        default: {
            half_size = vec2<f32>(1.0, 6.0);
            color = vec4<f32>(1.0, 1.0, 1.0, 0.92);
        }
    }

    var signs = vec2<f32>(0.0, 0.0);
    switch corner {
        case 0u: {
            signs = vec2<f32>(-1.0, -1.0);
        }
        case 1u: {
            signs = vec2<f32>(1.0, -1.0);
        }
        case 2u: {
            signs = vec2<f32>(1.0, 1.0);
        }
        case 3u: {
            signs = vec2<f32>(-1.0, -1.0);
        }
        case 4u: {
            signs = vec2<f32>(1.0, 1.0);
        }
        default: {
            signs = vec2<f32>(-1.0, 1.0);
        }
    }

    let px = signs * half_size;
    let ndc = px * crosshair.inv_screen;

    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
