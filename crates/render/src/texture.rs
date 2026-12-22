use markward_core::TextureLayer;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Device,
    Extent3d, FilterMode, MipmapFilterMode, Origin3d, Queue, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

pub const TEX_FALLBACK: TextureLayer = TextureLayer(0);
pub const TEX_GRASS_TOP: TextureLayer = TextureLayer(1);
pub const TEX_GRASS_SIDE: TextureLayer = TextureLayer(2);
pub const TEX_DIRT: TextureLayer = TextureLayer(3);
pub const TEX_STONE: TextureLayer = TextureLayer(4);
pub const TEX_SAND: TextureLayer = TextureLayer(5);
pub const TEX_STONE_BRICK: TextureLayer = TextureLayer(6);
pub const TEX_COBBLESTONE: TextureLayer = TextureLayer(7);
pub const TEX_WOOD_PLANKS: TextureLayer = TextureLayer(8);
pub const PLACEHOLDER_LAYER_COUNT: u32 = 9;

const TEX_SIZE: u32 = 16;
const MIP_LEVEL_COUNT: u32 = 5;

pub struct VoxelTextureArray {
    _texture: Texture,
    _view: TextureView,
    _sampler: Sampler,
    bind_group_layout: BindGroupLayout,
    bind_group: BindGroup,
}

impl VoxelTextureArray {
    pub fn new_placeholder(device: &Device, queue: &Queue) -> Self {
        let texture = create_placeholder_texture(device, queue);

        let view = texture.create_view(&TextureViewDescriptor {
            label: Some("voxel-texture-array-view"),
            dimension: Some(TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(MIP_LEVEL_COUNT),
            base_array_layer: 0,
            array_layer_count: Some(PLACEHOLDER_LAYER_COUNT),
            ..Default::default()
        });

        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("voxel-texture-sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("voxel-texture-bind-group-layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("voxel-texture-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        });

        Self {
            _texture: texture,
            _view: view,
            _sampler: sampler,
            bind_group_layout,
            bind_group,
        }
    }

    pub fn bind_group_layout(&self) -> &BindGroupLayout {
        &self.bind_group_layout
    }

    pub fn bind_group(&self) -> &BindGroup {
        &self.bind_group
    }
}

fn create_placeholder_texture(device: &Device, queue: &Queue) -> Texture {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("voxel-texture-array"),
        size: Extent3d {
            width: TEX_SIZE,
            height: TEX_SIZE,
            depth_or_array_layers: PLACEHOLDER_LAYER_COUNT,
        },
        mip_level_count: MIP_LEVEL_COUNT,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
    });

    for layer in 0..PLACEHOLDER_LAYER_COUNT {
        let mut mip_size = TEX_SIZE;
        let mut mip_data = generate_layer_pixels(layer, TEX_SIZE);
        for mip in 0..MIP_LEVEL_COUNT {
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: TextureAspect::All,
                },
                &mip_data,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip_size * 4),
                    rows_per_image: Some(mip_size),
                },
                Extent3d {
                    width: mip_size,
                    height: mip_size,
                    depth_or_array_layers: 1,
                },
            );
            if mip + 1 < MIP_LEVEL_COUNT {
                mip_data = downsample_rgba8(&mip_data, mip_size);
                mip_size = (mip_size / 2).max(1);
            }
        }
    }

    texture
}

fn pixel_hash(x: u32, y: u32, seed: u32) -> i32 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xFF) as i32
}

fn add_tint(base: [u8; 3], delta: i32) -> [u8; 4] {
    [
        (i32::from(base[0]) + delta).clamp(0, 255) as u8,
        (i32::from(base[1]) + delta).clamp(0, 255) as u8,
        (i32::from(base[2]) + delta).clamp(0, 255) as u8,
        255,
    ]
}

fn generate_layer_pixels(layer: u32, size: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let n = pixel_hash(x, y, layer);
            let jitter = (n % 19) - 9;
            let rgba = match layer {
                0 => {
                    let checker = ((x / 4) + (y / 4)).is_multiple_of(2);
                    let base = if checker {
                        [190, 190, 195]
                    } else {
                        [150, 150, 158]
                    };
                    add_tint(base, jitter / 2)
                }
                1 => add_tint([92, 146, 62], jitter),
                2 => {
                    let fringe = if pixel_hash(x, 0, 77) % 3 == 0 { 5 } else { 4 };
                    if y < fringe {
                        add_tint([90, 144, 60], jitter)
                    } else {
                        add_tint([122, 84, 54], jitter)
                    }
                }
                3 => {
                    let pebble = if n > 225 { -18 } else { jitter };
                    add_tint([122, 84, 54], pebble)
                }
                4 => {
                    let strata = if y.is_multiple_of(4) { -10 } else { 0 };
                    add_tint([128, 132, 138], jitter + strata)
                }
                5 => add_tint([214, 194, 138], jitter / 2),
                6 => {
                    let row = y / 8;
                    let col_offset = if row.is_multiple_of(2) { 0 } else { 8 };
                    let is_mortar = y.is_multiple_of(8) || ((x + col_offset) % 16 == 0);
                    if is_mortar {
                        add_tint([94, 92, 88], jitter / 2)
                    } else {
                        let brick_id = ((x + col_offset) / 16) + row * 2;
                        let brick_tint = (pixel_hash(brick_id, row, 19) % 13) - 6;
                        add_tint([138, 136, 130], jitter / 2 + brick_tint)
                    }
                }
                7 => {
                    let row = y / 4;
                    let x_shifted = if row.is_multiple_of(2) {
                        x
                    } else {
                        (x + 2) % 16
                    };
                    let is_seam = y.is_multiple_of(4) || x_shifted.is_multiple_of(4);
                    if is_seam {
                        add_tint([82, 80, 78], jitter / 2)
                    } else {
                        let cobble_x = x_shifted / 4;
                        let cobble_tint = (pixel_hash(cobble_x, row, 43) % 25) - 12;
                        add_tint([118, 116, 112], jitter / 2 + cobble_tint)
                    }
                }
                8 => {
                    let plank = y / 4;
                    let joint_x = if plank.is_multiple_of(2) { 0 } else { 8 };
                    let is_seam = y.is_multiple_of(4) || x == joint_x;
                    if is_seam {
                        add_tint([96, 66, 38], jitter / 2)
                    } else {
                        let grain = (pixel_hash(x / 2, y, 71) % 11) - 5;
                        let plank_tint = (pixel_hash(plank, 0, 91) % 11) - 5;
                        add_tint([148, 106, 66], grain + plank_tint)
                    }
                }
                _ => [255, 0, 255, 255],
            };
            data.extend_from_slice(&rgba);
        }
    }
    data
}

fn downsample_rgba8(src: &[u8], src_size: u32) -> Vec<u8> {
    let dst_size = (src_size / 2).max(1);
    let mut dst = Vec::with_capacity((dst_size * dst_size * 4) as usize);
    for dy in 0..dst_size {
        for dx in 0..dst_size {
            let sx = dx * 2;
            let sy = dy * 2;
            let mut sums = [0u32; 4];
            for oy in 0..2 {
                for ox in 0..2 {
                    let px = (sx + ox).min(src_size - 1);
                    let py = (sy + oy).min(src_size - 1);
                    let idx = ((py * src_size + px) * 4) as usize;
                    for c in 0..4 {
                        sums[c] += u32::from(src[idx + c]);
                    }
                }
            }
            for sum in sums {
                dst.push((sum / 4) as u8);
            }
        }
    }
    dst
}
