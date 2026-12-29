use wgpu::{
    BindGroupLayout, BlendState, ColorTargetState, ColorWrites, DepthBiasState, DepthStencilState,
    Device, Face, FragmentState, FrontFace, MultisampleState, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PolygonMode, PrimitiveState, PrimitiveTopology, RenderPipeline,
    RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, StencilState, TextureFormat,
    VertexState,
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
