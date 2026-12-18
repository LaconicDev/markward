use std::fmt;
use std::sync::Arc;

use markward_core::{ChunkCoord, VoxelRegistry, WorldPos};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    Color, CommandEncoderDescriptor, CompareFunction, CurrentSurfaceTexture, Device,
    DeviceDescriptor, Extent3d, Features, Instance, InstanceDescriptor, LoadOp, Operations,
    PresentMode, Queue, RenderPass, RenderPassColorAttachment, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, RequestAdapterOptions, ShaderStages, StoreOp, Surface, SurfaceColorSpace,
    SurfaceConfiguration, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, TextureViewDescriptor,
};

use crate::camera::{AtmosphereParams, CameraFrame, FrameUniform};
use crate::chunk_store::ChunkMeshStore;
use crate::mesher::{ChunkNeighborhood, MeshedChunk, MesherPool};
use crate::texture::VoxelTextureArray;
use crate::voxel_pipeline::VoxelPipeline;

pub const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
pub const REVERSE_Z_CLEAR_DEPTH: f32 = 0.0;
pub const REVERSE_Z_DEPTH_COMPARE: CompareFunction = CompareFunction::Greater;
pub const SKY_CLEAR_COLOR: Color = Color {
    r: 0.42,
    g: 0.68,
    b: 0.92,
    a: 1.0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderBucket {
    Opaque,
    Cutout,
    Transparent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshDebugMode {
    #[default]
    Off,
    Tint,
    TintAndWireframe,
}

impl MeshDebugMode {
    pub const fn cycle(self) -> Self {
        match self {
            Self::Off => Self::Tint,
            Self::Tint => Self::TintAndWireframe,
            Self::TintAndWireframe => Self::Off,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Tint => "Mesh Tint",
            Self::TintAndWireframe => "Mesh Tint + Wireframe",
        }
    }

    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Tint => 1,
            Self::TintAndWireframe => 2,
        }
    }
}

#[derive(Debug)]
pub enum RenderError {
    CreateSurface(wgpu::CreateSurfaceError),
    NoAdapter,
    UnsupportedSurface,
    RequestDevice(wgpu::RequestDeviceError),
    SurfaceValidation,
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CreateSurface(err) => write!(f, "failed to create wgpu surface: {err}"),
            Self::NoAdapter => write!(f, "no compatible GPU adapter found"),
            Self::UnsupportedSurface => write!(f, "surface does not support any texture format"),
            Self::RequestDevice(err) => write!(f, "failed to request wgpu device: {err}"),
            Self::SurfaceValidation => write!(f, "surface validation error"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CreateSurface(err) => Some(err),
            Self::RequestDevice(err) => Some(err),
            Self::NoAdapter | Self::UnsupportedSurface | Self::SurfaceValidation => None,
        }
    }
}

pub struct Renderer {
    surface: Surface<'static>,
    device: Device,
    queue: Queue,
    config: SurfaceConfiguration,
    depth_texture: Texture,
    depth_view: TextureView,
    frame_uniform_buffer: Buffer,
    frame_bind_group_layout: BindGroupLayout,
    frame_bind_group: BindGroup,
    texture_array: VoxelTextureArray,
    chunk_store: ChunkMeshStore,
    voxel_pipeline: VoxelPipeline,
    mesher_pool: MesherPool,
    atmosphere: AtmosphereParams,
    debug_mode: MeshDebugMode,
    is_surface_configured: bool,
}

impl Renderer {
    pub async fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(target)
            .map_err(RenderError::CreateSurface)?;

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| RenderError::NoAdapter)?;

        let mut required_features = Features::empty();
        if adapter.features().contains(Features::POLYGON_MODE_LINE) {
            required_features |= Features::POLYGON_MODE_LINE;
        }

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("markward-device"),
                required_features,
                ..Default::default()
            })
            .await
            .map_err(RenderError::RequestDevice)?;

        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(TextureFormat::has_srgb_suffix)
            .or_else(|| capabilities.formats.first().copied())
            .ok_or(RenderError::UnsupportedSurface)?;

        let width = width.max(1);
        let height = height.max(1);

        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: PresentMode::AutoVsync,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let (depth_texture, depth_view) = create_depth_texture(&device, width, height);

        let (frame_uniform_buffer, frame_bind_group_layout, frame_bind_group) =
            create_frame_uniform_bindings(&device);

        let texture_array = VoxelTextureArray::new_placeholder(&device, &queue);
        let chunk_store = ChunkMeshStore::new(&device);
        let voxel_pipeline = VoxelPipeline::new(
            &device,
            format,
            &frame_bind_group_layout,
            texture_array.bind_group_layout(),
            chunk_store.meta_bind_group_layout(),
            chunk_store.faces_bind_group_layout(),
        );
        let mesher_pool = MesherPool::new();

        Ok(Self {
            surface,
            device,
            queue,
            config,
            depth_texture,
            depth_view,
            frame_uniform_buffer,
            frame_bind_group_layout,
            frame_bind_group,
            texture_array,
            chunk_store,
            voxel_pipeline,
            mesher_pool,
            atmosphere: AtmosphereParams::default(),
            debug_mode: MeshDebugMode::Off,
            is_surface_configured: true,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        let (depth_texture, depth_view) = create_depth_texture(&self.device, width, height);
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.is_surface_configured = true;
    }

    pub fn submit_chunk_mesh(
        &self,
        coord: ChunkCoord,
        generation: u64,
        neighborhood: ChunkNeighborhood,
        registry: Arc<VoxelRegistry>,
    ) {
        self.mesher_pool
            .submit(coord, generation, neighborhood, registry);
    }

    pub fn upload_meshed_chunk(&mut self, meshed: &MeshedChunk) {
        self.chunk_store
            .upload_chunk(&self.device, &self.queue, meshed);
    }

    pub fn remove_chunk_mesh(&mut self, coord: ChunkCoord) {
        self.chunk_store.remove_chunk(coord);
    }

    pub fn poll_mesher(&mut self) {
        while let Some(meshed) = self.mesher_pool.try_recv() {
            self.chunk_store
                .upload_chunk(&self.device, &self.queue, &meshed);
        }
    }

    pub fn loaded_chunk_count(&self) -> usize {
        self.chunk_store.chunk_count()
    }

    pub fn atmosphere(&self) -> &AtmosphereParams {
        &self.atmosphere
    }

    pub fn atmosphere_mut(&mut self) -> &mut AtmosphereParams {
        &mut self.atmosphere
    }

    pub fn debug_mode(&self) -> MeshDebugMode {
        self.debug_mode
    }

    pub fn set_debug_mode(&mut self, mode: MeshDebugMode) {
        self.debug_mode = mode;
    }

    pub fn cycle_debug_mode(&mut self) -> MeshDebugMode {
        self.debug_mode = self.debug_mode.cycle();
        self.debug_mode
    }

    pub fn render(&mut self, camera: &CameraFrame) -> Result<(), RenderError> {
        if !self.is_surface_configured {
            return Ok(());
        }

        self.poll_mesher();

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let frame_uniform = camera.to_frame_uniform_with_options(
            aspect,
            &self.atmosphere,
            self.debug_mode.as_u32(),
        );
        self.queue.write_buffer(
            &self.frame_uniform_buffer,
            0,
            bytemuck::bytes_of(&frame_uniform),
        );

        let (surface_texture, suboptimal) = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(tex) => (tex, false),
            CurrentSurfaceTexture::Suboptimal(tex) => (tex, true),
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return Ok(()),
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            CurrentSurfaceTexture::Validation => return Err(RenderError::SurfaceValidation),
        };

        let color_view = surface_texture
            .texture
            .create_view(&TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("main-render-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("main-render-pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(SKY_CLEAR_COLOR),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(REVERSE_Z_CLEAR_DEPTH),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            self.record_pass_bucket(&mut pass, RenderBucket::Opaque, camera.position);
            self.record_pass_bucket(&mut pass, RenderBucket::Cutout, camera.position);
            self.record_pass_bucket(&mut pass, RenderBucket::Transparent, camera.position);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(surface_texture);

        if suboptimal {
            self.surface.configure(&self.device, &self.config);
        }

        Ok(())
    }

    fn record_pass_bucket<'a>(
        &'a self,
        pass: &mut RenderPass<'a>,
        bucket: RenderBucket,
        camera_pos: WorldPos,
    ) {
        match bucket {
            RenderBucket::Opaque => {
                pass.set_pipeline(self.voxel_pipeline.pipeline());
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, self.texture_array.bind_group(), &[]);
                pass.set_bind_group(2, self.chunk_store.meta_bind_group(), &[]);
                self.chunk_store
                    .draw_bucket(pass, RenderBucket::Opaque, camera_pos);
                if self.debug_mode == MeshDebugMode::TintAndWireframe
                    && let Some(wireframe) = self.voxel_pipeline.wireframe_pipeline()
                {
                    pass.set_pipeline(wireframe);
                    self.chunk_store
                        .draw_bucket(pass, RenderBucket::Opaque, camera_pos);
                }
            }
            RenderBucket::Cutout | RenderBucket::Transparent => {}
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    pub fn surface_format(&self) -> TextureFormat {
        self.config.format
    }

    pub fn frame_bind_group_layout(&self) -> &BindGroupLayout {
        &self.frame_bind_group_layout
    }

    pub fn frame_bind_group(&self) -> &BindGroup {
        &self.frame_bind_group
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}

fn create_frame_uniform_bindings(device: &Device) -> (Buffer, BindGroupLayout, BindGroup) {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("frame-uniform-buffer"),
        size: std::mem::size_of::<FrameUniform>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("frame-bind-group-layout"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("frame-bind-group"),
        layout: &layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    (buffer, layout, bind_group)
}

fn create_depth_texture(device: &Device, width: u32, height: u32) -> (Texture, TextureView) {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("main-depth-texture"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    (texture, view)
}
