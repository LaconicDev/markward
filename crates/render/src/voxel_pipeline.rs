use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendState,
    ColorTargetState, ColorWrites, DepthBiasState, DepthStencilState, Device, Extent3d, Face,
    FilterMode, FragmentState, FrontFace, MipmapFilterMode, MultisampleState, Origin3d,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PolygonMode, PrimitiveState,
    PrimitiveTopology, Queue, RenderPipeline, RenderPipelineDescriptor, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StencilState, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, VertexState,
};

use crate::renderer::{DEPTH_FORMAT, REVERSE_Z_DEPTH_COMPARE};

pub struct VoxelPipeline {
    pipeline: RenderPipeline,
    water_pipeline: RenderPipeline,
}

impl VoxelPipeline {
    pub fn new(
        device: &Device,
        surface_format: TextureFormat,
        frame_bind_group_layout: &BindGroupLayout,
        texture_bind_group_layout: &BindGroupLayout,
        chunk_meta_bind_group_layout: &BindGroupLayout,
        chunk_faces_bind_group_layout: &BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("voxel-shader"),
            source: ShaderSource::Wgsl(include_str!("../../../shaders/voxel.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("voxel-pipeline-layout"),
            bind_group_layouts: &[
                Some(frame_bind_group_layout),
                Some(texture_bind_group_layout),
                Some(chunk_meta_bind_group_layout),
                Some(chunk_faces_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = create_voxel_pipeline(
            device,
            &pipeline_layout,
            &shader,
            surface_format,
            "voxel-opaque-pipeline",
            "fs_main",
            Some(Face::Back),
            true,
            BlendState::REPLACE,
        );
        let water_pipeline = create_voxel_pipeline(
            device,
            &pipeline_layout,
            &shader,
            surface_format,
            "voxel-water-pipeline",
            "fs_water",
            None,
            false,
            BlendState::ALPHA_BLENDING,
        );

        Self {
            pipeline,
            water_pipeline,
        }
    }

    pub fn pipeline(&self) -> &RenderPipeline {
        &self.pipeline
    }

    pub fn water_pipeline(&self) -> &RenderPipeline {
        &self.water_pipeline
    }
}

#[allow(clippy::too_many_arguments)]
fn create_voxel_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    surface_format: TextureFormat,
    label: &str,
    fragment_entry: &str,
    cull_mode: Option<Face>,
    depth_write_enabled: bool,
    blend: BlendState,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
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
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState {
                format: surface_format,
                blend: Some(blend),
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub fn create_voxel_material_bind_group_layout(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("voxel-material-bind-group-layout"),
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
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

pub fn create_voxel_material_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    voxel_view: &TextureView,
    voxel_sampler: &Sampler,
    macro_normal_view: &TextureView,
    macro_normal_sampler: &Sampler,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("voxel-material-bind-group"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(voxel_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(voxel_sampler),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(macro_normal_view),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::Sampler(macro_normal_sampler),
            },
        ],
    })
}

pub fn create_fallback_macro_normal_resources(
    device: &Device,
    queue: &Queue,
) -> (Texture, TextureView, Sampler) {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("fallback-macro-normal-array"),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
    });

    queue.write_texture(
        TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        &[128u8, 255, 128, 0],
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );

    let view = texture.create_view(&TextureViewDescriptor {
        label: Some("fallback-macro-normal-view"),
        dimension: Some(TextureViewDimension::D2Array),
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });

    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("fallback-macro-normal-sampler"),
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

    (texture, view, sampler)
}
