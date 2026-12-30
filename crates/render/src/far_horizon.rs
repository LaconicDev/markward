use bytemuck::{Pod, Zeroable};
use glam::IVec2;
use markward_core::{
    CLIPMAP_GRID_CELLS, CLIPMAP_RING_COUNT, CLIPMAP_TEX_SIZE, ClipmapConfig, ClipmapRingUpdate,
    ClipmapSample, Face, LodConfig, VoxelRegistry,
};
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendState,
    Buffer, BufferBindingType, BufferDescriptor, BufferUsages, ColorTargetState, ColorWrites,
    DepthBiasState, DepthStencilState, Device, Extent3d, FilterMode, FragmentState, FrontFace,
    MipmapFilterMode, MultisampleState, Origin3d, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PolygonMode, PrimitiveState, PrimitiveTopology, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState, TexelCopyBufferLayout,
    TexelCopyTextureInfo, Texture, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension, VertexState,
};

use crate::renderer::{DEPTH_FORMAT, REVERSE_Z_DEPTH_COMPARE};
use crate::texture::{VoxelTextureArray, linear_to_srgb_u8};

const WATER_COLOR_LINEAR: [f32; 3] = [0.12, 0.45, 0.68];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
struct ClipmapRingGpu {
    origin: [i32; 2],
    inner_min: [i32; 2],
    inner_max: [i32; 2],
    scale_chunks: i32,
    is_active: u32,
}

const _: () = assert!(std::mem::size_of::<ClipmapRingGpu>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
struct FarHorizonUniform {
    rings: [ClipmapRingGpu; CLIPMAP_RING_COUNT],
    inner_cutout_radius: f32,
    outer_radius: f32,
    vertical_bias: f32,
    bias_end_radius: f32,
}

const _: () = assert!(std::mem::size_of::<FarHorizonUniform>() == 112);

pub struct FarHorizonRenderer {
    height_texture: Texture,
    albedo_texture: Texture,
    normal_texture: Texture,
    _height_view: TextureView,
    _albedo_view: TextureView,
    normal_view: TextureView,
    sampler: Sampler,
    uniform_buffer: Buffer,
    bind_group: BindGroup,
    pipeline: RenderPipeline,
    config: ClipmapConfig,
    ring_origins: [Option<IVec2>; CLIPMAP_RING_COUNT],
    uniform_dirty: bool,
}

impl FarHorizonRenderer {
    pub fn new(
        device: &Device,
        surface_format: TextureFormat,
        frame_bind_group_layout: &BindGroupLayout,
    ) -> Self {
        let height_texture =
            create_ring_texture_array(device, "far-horizon-height-array", TextureFormat::R32Float);
        let albedo_texture = create_ring_texture_array(
            device,
            "far-horizon-albedo-array",
            TextureFormat::Rgba8UnormSrgb,
        );
        let normal_texture = create_ring_texture_array(
            device,
            "far-horizon-normal-array",
            TextureFormat::Rgba8Unorm,
        );

        let height_view = create_ring_array_view(&height_texture, "far-horizon-height-view");
        let albedo_view = create_ring_array_view(&albedo_texture, "far-horizon-albedo-view");
        let normal_view = create_ring_array_view(&normal_texture, "far-horizon-normal-view");

        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("far-horizon-sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });

        let uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("far-horizon-uniform-buffer"),
            size: std::mem::size_of::<FarHorizonUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = create_far_horizon_bind_group_layout(device);

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("far-horizon-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&height_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&albedo_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&normal_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        });

        let pipeline = create_far_horizon_pipeline(
            device,
            surface_format,
            frame_bind_group_layout,
            &bind_group_layout,
        );

        Self {
            height_texture,
            albedo_texture,
            normal_texture,
            _height_view: height_view,
            _albedo_view: albedo_view,
            normal_view,
            sampler,
            uniform_buffer,
            bind_group,
            pipeline,
            config: ClipmapConfig::from_lod_config(LodConfig::default(), 96_000),
            ring_origins: [None; CLIPMAP_RING_COUNT],
            uniform_dirty: true,
        }
    }

    pub fn set_config(&mut self, config: ClipmapConfig) {
        self.config = config;
        self.uniform_dirty = true;
    }

    pub fn normal_view(&self) -> &TextureView {
        &self.normal_view
    }

    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    pub fn ring0_origin(&self) -> Option<IVec2> {
        self.ring_origins[0]
    }

    pub fn inner_cutout_radius(&self) -> f32 {
        self.config.inner_cutout_radius_meters
    }

    pub fn apply_update(
        &mut self,
        queue: &Queue,
        update: &ClipmapRingUpdate,
        registry: &VoxelRegistry,
        textures: &VoxelTextureArray,
    ) {
        if update.ring_index >= CLIPMAP_RING_COUNT {
            return;
        }
        let layer = update.ring_index as u32;

        for rect in &update.rects {
            if rect.width == 0 || rect.height == 0 {
                continue;
            }
            let count = (rect.width * rect.height) as usize;
            let mut heights = Vec::with_capacity(count);
            let mut albedos = Vec::with_capacity(count * 4);
            let mut normals = Vec::with_capacity(count * 4);

            for sample in &rect.samples {
                heights.push(sample.height);
                albedos.extend_from_slice(&sample_albedo_srgb(sample, registry, textures));
                normals.extend_from_slice(&sample.normal_unorm);
            }

            let origin = Origin3d {
                x: rect.tex_x,
                y: rect.tex_z,
                z: layer,
            };
            let size = Extent3d {
                width: rect.width,
                height: rect.height,
                depth_or_array_layers: 1,
            };

            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &self.height_texture,
                    mip_level: 0,
                    origin,
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(&heights),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(rect.width * 4),
                    rows_per_image: Some(rect.height),
                },
                size,
            );

            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &self.albedo_texture,
                    mip_level: 0,
                    origin,
                    aspect: TextureAspect::All,
                },
                &albedos,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(rect.width * 4),
                    rows_per_image: Some(rect.height),
                },
                size,
            );

            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &self.normal_texture,
                    mip_level: 0,
                    origin,
                    aspect: TextureAspect::All,
                },
                &normals,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(rect.width * 4),
                    rows_per_image: Some(rect.height),
                },
                size,
            );
        }

        self.ring_origins[update.ring_index] = Some(update.origin);
        self.uniform_dirty = true;
    }

    pub fn sync_uniform(&mut self, queue: &Queue) {
        if !self.uniform_dirty {
            return;
        }
        let mut uniform = FarHorizonUniform {
            rings: [ClipmapRingGpu::default(); CLIPMAP_RING_COUNT],
            inner_cutout_radius: self.config.inner_cutout_radius_meters,
            outer_radius: self.config.outer_radius_meters,
            vertical_bias: self.config.vertical_bias_meters,
            bias_end_radius: self.config.bias_end_radius_meters,
        };
        let half = (CLIPMAP_GRID_CELLS as i32) / 2;

        for (r, ring) in uniform.rings.iter_mut().enumerate() {
            ring.scale_chunks = ClipmapConfig::ring_scale_chunks(r);
            let Some(origin) = self.ring_origins[r] else {
                continue;
            };
            ring.origin = [origin.x, origin.y];
            ring.is_active = 1;
            if r > 0
                && let Some(child_origin) = self.ring_origins[r - 1]
            {
                let min_x = child_origin.x.div_euclid(2) - origin.x;
                let min_z = child_origin.y.div_euclid(2) - origin.y;
                ring.inner_min = [min_x, min_z];
                ring.inner_max = [min_x + half, min_z + half];
            }
        }

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        self.uniform_dirty = false;
    }

    pub fn draw<'a>(&'a self, pass: &mut RenderPass<'a>, frame_bind_group: &'a BindGroup) {
        if self.ring_origins.iter().all(Option::is_none) {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame_bind_group, &[]);
        pass.set_bind_group(1, &self.bind_group, &[]);
        let verts_per_ring = CLIPMAP_GRID_CELLS * CLIPMAP_GRID_CELLS * 6;
        for (r, origin) in self.ring_origins.iter().enumerate() {
            if origin.is_some() {
                let idx = r as u32;
                pass.draw(0..verts_per_ring, idx..(idx + 1));
            }
        }
    }
}

fn sample_albedo_srgb(
    sample: &ClipmapSample,
    registry: &VoxelRegistry,
    textures: &VoxelTextureArray,
) -> [u8; 4] {
    if !sample.in_world {
        return [0, 0, 0, 0];
    }
    let mut color = [0.0_f32; 3];
    for voxel in sample.sub_voxels {
        let tex_layer = registry.get(voxel).textures.for_face(Face::PosY);
        let sub = textures.layer_average_linear(tex_layer);
        color[0] += sub[0];
        color[1] += sub[1];
        color[2] += sub[2];
    }
    color[0] *= 0.25;
    color[1] *= 0.25;
    color[2] *= 0.25;

    if sample.water_coverage > 0 {
        let cov = f32::from(sample.water_coverage) / 255.0;
        let depth_m = f32::from(sample.water_depth_dm) * 0.1;
        let water_opacity = (0.60 + (depth_m / 18.0) * 0.30).clamp(0.60, 0.90);
        let water_t = water_opacity * cov;
        color = [
            color[0] + (WATER_COLOR_LINEAR[0] - color[0]) * water_t,
            color[1] + (WATER_COLOR_LINEAR[1] - color[1]) * water_t,
            color[2] + (WATER_COLOR_LINEAR[2] - color[2]) * water_t,
        ];
    }
    [
        linear_to_srgb_u8(color[0]),
        linear_to_srgb_u8(color[1]),
        linear_to_srgb_u8(color[2]),
        255,
    ]
}

fn create_far_horizon_bind_group_layout(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("far-horizon-bind-group-layout"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_far_horizon_pipeline(
    device: &Device,
    surface_format: TextureFormat,
    frame_bind_group_layout: &BindGroupLayout,
    horizon_bind_group_layout: &BindGroupLayout,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("far-horizon-shader"),
        source: ShaderSource::Wgsl(include_str!("../../../shaders/far_horizon.wgsl").into()),
    });

    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("far-horizon-pipeline-layout"),
        bind_group_layouts: &[
            Some(frame_bind_group_layout),
            Some(horizon_bind_group_layout),
        ],
        immediate_size: 0,
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("far-horizon-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(REVERSE_Z_DEPTH_COMPARE),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState {
                format: surface_format,
                blend: Some(BlendState::REPLACE),
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_ring_texture_array(device: &Device, label: &str, format: TextureFormat) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: CLIPMAP_TEX_SIZE,
            height: CLIPMAP_TEX_SIZE,
            depth_or_array_layers: CLIPMAP_RING_COUNT as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
    })
}

fn create_ring_array_view(texture: &Texture, label: &str) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some(label),
        dimension: Some(TextureViewDimension::D2Array),
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(CLIPMAP_RING_COUNT as u32),
        ..Default::default()
    })
}
