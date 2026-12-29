use std::path::Path;

use markward_core::TextureLayer;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Device,
    Extent3d, FilterMode, MipmapFilterMode, Origin3d, Queue, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

pub const TEX_FALLBACK: TextureLayer = TextureLayer::FALLBACK;
pub const VOXEL_TEXTURE_SIZE: u32 = 16;

const MIP_LEVEL_COUNT: u32 = 5;

pub struct VoxelTextureArray {
    _texture: Texture,
    _view: TextureView,
    _sampler: Sampler,
    bind_group_layout: BindGroupLayout,
    bind_group: BindGroup,
}

impl VoxelTextureArray {
    pub fn load_from_dir(
        device: &Device,
        queue: &Queue,
        textures_dir: &Path,
        texture_names: &[String],
    ) -> Self {
        let layer_count = u32::try_from(texture_names.len() + 1)
            .expect("voxel texture layer count exceeded u32::MAX");
        let texture = create_texture_array(device, queue, textures_dir, texture_names, layer_count);

        let view = texture.create_view(&TextureViewDescriptor {
            label: Some("voxel-texture-array-view"),
            dimension: Some(TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(MIP_LEVEL_COUNT),
            base_array_layer: 0,
            array_layer_count: Some(layer_count),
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

fn create_texture_array(
    device: &Device,
    queue: &Queue,
    textures_dir: &Path,
    texture_names: &[String],
    layer_count: u32,
) -> Texture {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("voxel-texture-array"),
        size: Extent3d {
            width: VOXEL_TEXTURE_SIZE,
            height: VOXEL_TEXTURE_SIZE,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: MIP_LEVEL_COUNT,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
    });

    let fallback_pixels = generate_fallback_pixels();
    upload_layer_mips(queue, &texture, 0, &fallback_pixels);

    for (idx, name) in texture_names.iter().enumerate() {
        let layer = u32::try_from(idx + 1).expect("texture layer index exceeded u32::MAX");
        let pixels = load_png_or_fallback(textures_dir, name, &fallback_pixels);
        upload_layer_mips(queue, &texture, layer, &pixels);
    }

    texture
}

fn load_png_or_fallback(textures_dir: &Path, name: &str, fallback: &[u8]) -> Vec<u8> {
    let path = textures_dir.join(format!("{name}.png"));
    match image::open(&path) {
        Ok(img) => {
            let rgba = img.to_rgba8();
            if rgba.width() != VOXEL_TEXTURE_SIZE || rgba.height() != VOXEL_TEXTURE_SIZE {
                eprintln!(
                    "Warning: texture '{}' at {} has dimensions {}x{} (expected {}x{}); using fallback",
                    name,
                    path.display(),
                    rgba.width(),
                    rgba.height(),
                    VOXEL_TEXTURE_SIZE,
                    VOXEL_TEXTURE_SIZE
                );
                return fallback.to_vec();
            }
            rgba.into_raw()
        }
        Err(err) => {
            eprintln!(
                "Warning: failed to load texture '{}' from {}: {}; using fallback",
                name,
                path.display(),
                err
            );
            fallback.to_vec()
        }
    }
}

fn upload_layer_mips(queue: &Queue, texture: &Texture, layer: u32, base_pixels: &[u8]) {
    let mut mip_size = VOXEL_TEXTURE_SIZE;
    let mut mip_data = base_pixels.to_vec();
    for mip in 0..MIP_LEVEL_COUNT {
        queue.write_texture(
            TexelCopyTextureInfo {
                texture,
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

fn generate_fallback_pixels() -> Vec<u8> {
    let mut data = Vec::with_capacity((VOXEL_TEXTURE_SIZE * VOXEL_TEXTURE_SIZE * 4) as usize);
    for y in 0..VOXEL_TEXTURE_SIZE {
        for x in 0..VOXEL_TEXTURE_SIZE {
            let checker = ((x / 4) + (y / 4)).is_multiple_of(2);
            let rgba = if checker {
                [220, 48, 220, 255]
            } else {
                [36, 32, 40, 255]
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
