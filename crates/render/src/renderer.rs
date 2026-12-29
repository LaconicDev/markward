use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc;

use markward_core::{ChunkCoord, VoxelRegistry, WorldPos};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    COPY_BYTES_PER_ROW_ALIGNMENT, Color, CommandEncoderDescriptor, CompareFunction,
    CurrentSurfaceTexture, Device, DeviceDescriptor, Extent3d, Instance, InstanceDescriptor,
    LoadOp, MapMode, Operations, Origin3d, PollType, PresentMode, Queue, RenderPass,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RequestAdapterOptions, ShaderStages, StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

use crate::camera::{AtmosphereParams, CameraFrame, FrameUniform};
use crate::chunk_store::ChunkMeshStore;
use crate::crosshair_pipeline::CrosshairPipeline;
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

#[derive(Debug)]
pub enum RenderError {
    CreateSurface(wgpu::CreateSurfaceError),
    NoAdapter,
    UnsupportedSurface,
    RequestDevice(wgpu::RequestDeviceError),
    SurfaceValidation,
    Readback(String),
    SaveImage(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CreateSurface(err) => write!(f, "failed to create wgpu surface: {err}"),
            Self::NoAdapter => write!(f, "no compatible GPU adapter found"),
            Self::UnsupportedSurface => write!(f, "surface does not support any texture format"),
            Self::RequestDevice(err) => write!(f, "failed to request wgpu device: {err}"),
            Self::SurfaceValidation => write!(f, "surface validation error"),
            Self::Readback(msg) => write!(f, "GPU readback failed: {msg}"),
            Self::SaveImage(msg) => write!(f, "failed to save rendered image: {msg}"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CreateSurface(err) => Some(err),
            Self::RequestDevice(err) => Some(err),
            Self::NoAdapter
            | Self::UnsupportedSurface
            | Self::SurfaceValidation
            | Self::Readback(_)
            | Self::SaveImage(_) => None,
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
    crosshair_pipeline: CrosshairPipeline,
    mesher_pool: MesherPool,
    active_chunk_min_gen: HashMap<ChunkCoord, u64>,
    atmosphere: AtmosphereParams,
    is_surface_configured: bool,
}

impl Renderer {
    pub async fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        textures_dir: &Path,
        texture_names: &[String],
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

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("markward-device"),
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

        let texture_array =
            VoxelTextureArray::load_from_dir(&device, &queue, textures_dir, texture_names);
        let chunk_store = ChunkMeshStore::new(&device);
        let voxel_pipeline = VoxelPipeline::new(
            &device,
            format,
            &frame_bind_group_layout,
            texture_array.bind_group_layout(),
            chunk_store.meta_bind_group_layout(),
            chunk_store.faces_bind_group_layout(),
        );
        let crosshair_pipeline = CrosshairPipeline::new(&device, format);
        crosshair_pipeline.update_viewport(&queue, width, height);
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
            crosshair_pipeline,
            mesher_pool,
            active_chunk_min_gen: HashMap::new(),
            atmosphere: AtmosphereParams::default(),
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
        self.crosshair_pipeline
            .update_viewport(&self.queue, width, height);
        self.is_surface_configured = true;
    }

    pub fn submit_chunk_mesh(
        &mut self,
        coord: ChunkCoord,
        generation: u64,
        neighborhood: ChunkNeighborhood,
        registry: Arc<VoxelRegistry>,
    ) {
        self.active_chunk_min_gen.entry(coord).or_insert(generation);
        self.mesher_pool
            .submit(coord, generation, neighborhood, registry);
    }

    pub fn upload_meshed_chunk(&mut self, meshed: &MeshedChunk) {
        self.chunk_store
            .upload_chunk(&self.device, &self.queue, meshed);
    }

    pub fn remove_chunk_mesh(&mut self, coord: ChunkCoord) {
        self.active_chunk_min_gen.remove(&coord);
        self.chunk_store.remove_chunk(coord);
    }

    pub fn poll_mesher(&mut self) {
        while let Some(meshed) = self.mesher_pool.try_recv() {
            let Some(min_gen) = self.active_chunk_min_gen.get_mut(&meshed.coord) else {
                continue;
            };
            if meshed.generation < *min_gen {
                continue;
            }
            *min_gen = meshed.generation;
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

    pub fn render(&mut self, camera: &CameraFrame) -> Result<(), RenderError> {
        if !self.is_surface_configured {
            return Ok(());
        }

        self.poll_mesher();

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let frame_uniform = camera.to_frame_uniform_with_atmosphere(aspect, &self.atmosphere);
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
            self.crosshair_pipeline.draw(&mut pass);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(surface_texture);

        if suboptimal {
            self.surface.configure(&self.device, &self.config);
        }

        Ok(())
    }

    pub fn capture_rgba(
        &mut self,
        camera: &CameraFrame,
        draw_crosshair: bool,
    ) -> Result<(u32, u32, Vec<u8>), RenderError> {
        self.poll_mesher();
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let format = self.config.format;

        let aspect = width as f32 / height as f32;
        let frame_uniform = camera.to_frame_uniform_with_atmosphere(aspect, &self.atmosphere);
        self.queue.write_buffer(
            &self.frame_uniform_buffer,
            0,
            bytemuck::bytes_of(&frame_uniform),
        );

        let color_texture = create_capture_color_texture(&self.device, width, height, format);
        let color_view = color_texture.create_view(&TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("capture-render-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("capture-render-pass"),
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
            if draw_crosshair {
                self.crosshair_pipeline.draw(&mut pass);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        let rgba = readback_texture_rgba(
            &self.device,
            &self.queue,
            &color_texture,
            width,
            height,
            format,
        )?;
        Ok((width, height, rgba))
    }

    pub fn capture_png(
        &mut self,
        camera: &CameraFrame,
        path: &Path,
        draw_crosshair: bool,
    ) -> Result<(), RenderError> {
        let (width, height, rgba) = self.capture_rgba(camera, draw_crosshair)?;
        save_rgba_png(path, width, height, &rgba)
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
            }
            RenderBucket::Cutout => {}
            RenderBucket::Transparent => {
                pass.set_pipeline(self.voxel_pipeline.water_pipeline());
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, self.texture_array.bind_group(), &[]);
                pass.set_bind_group(2, self.chunk_store.meta_bind_group(), &[]);
                self.chunk_store
                    .draw_bucket(pass, RenderBucket::Transparent, camera_pos);
            }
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

pub struct OffscreenRenderer {
    device: Device,
    queue: Queue,
    width: u32,
    height: u32,
    format: TextureFormat,
    color_texture: Texture,
    color_view: TextureView,
    depth_view: TextureView,
    _depth_texture: Texture,
    frame_uniform_buffer: Buffer,
    frame_bind_group: BindGroup,
    texture_array: VoxelTextureArray,
    chunk_store: ChunkMeshStore,
    voxel_pipeline: VoxelPipeline,
    crosshair_pipeline: CrosshairPipeline,
    atmosphere: AtmosphereParams,
}

impl OffscreenRenderer {
    pub async fn new_headless(
        width: u32,
        height: u32,
        textures_dir: &Path,
        texture_names: &[String],
    ) -> Result<Self, RenderError> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = match instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
        {
            Ok(adapter) => adapter,
            Err(_) => instance
                .request_adapter(&RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|_| RenderError::NoAdapter)?,
        };

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("markward-offscreen-device"),
                ..Default::default()
            })
            .await
            .map_err(RenderError::RequestDevice)?;

        let width = width.max(1);
        let height = height.max(1);
        let format = TextureFormat::Rgba8UnormSrgb;
        let color_texture = create_capture_color_texture(&device, width, height, format);
        let color_view = color_texture.create_view(&TextureViewDescriptor::default());
        let (depth_texture, depth_view) = create_depth_texture(&device, width, height);

        let (frame_uniform_buffer, frame_bind_group_layout, frame_bind_group) =
            create_frame_uniform_bindings(&device);

        let texture_array =
            VoxelTextureArray::load_from_dir(&device, &queue, textures_dir, texture_names);
        let chunk_store = ChunkMeshStore::new(&device);
        let voxel_pipeline = VoxelPipeline::new(
            &device,
            format,
            &frame_bind_group_layout,
            texture_array.bind_group_layout(),
            chunk_store.meta_bind_group_layout(),
            chunk_store.faces_bind_group_layout(),
        );
        let crosshair_pipeline = CrosshairPipeline::new(&device, format);
        crosshair_pipeline.update_viewport(&queue, width, height);

        Ok(Self {
            device,
            queue,
            width,
            height,
            format,
            color_texture,
            color_view,
            depth_view,
            _depth_texture: depth_texture,
            frame_uniform_buffer,
            frame_bind_group,
            texture_array,
            chunk_store,
            voxel_pipeline,
            crosshair_pipeline,
            atmosphere: AtmosphereParams::default(),
        })
    }

    pub fn upload_meshed_chunk(&mut self, meshed: &MeshedChunk) {
        self.chunk_store
            .upload_chunk(&self.device, &self.queue, meshed);
    }

    pub fn loaded_chunk_count(&self) -> usize {
        self.chunk_store.chunk_count()
    }

    pub fn atmosphere_mut(&mut self) -> &mut AtmosphereParams {
        &mut self.atmosphere
    }

    pub fn render_to_rgba(
        &mut self,
        camera: &CameraFrame,
        draw_crosshair: bool,
    ) -> Result<Vec<u8>, RenderError> {
        let aspect = self.width as f32 / self.height as f32;
        let frame_uniform = camera.to_frame_uniform_with_atmosphere(aspect, &self.atmosphere);
        self.queue.write_buffer(
            &self.frame_uniform_buffer,
            0,
            bytemuck::bytes_of(&frame_uniform),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("offscreen-render-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("offscreen-render-pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.color_view,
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

            pass.set_pipeline(self.voxel_pipeline.pipeline());
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, self.texture_array.bind_group(), &[]);
            pass.set_bind_group(2, self.chunk_store.meta_bind_group(), &[]);
            self.chunk_store
                .draw_bucket(&mut pass, RenderBucket::Opaque, camera.position);

            pass.set_pipeline(self.voxel_pipeline.water_pipeline());
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, self.texture_array.bind_group(), &[]);
            pass.set_bind_group(2, self.chunk_store.meta_bind_group(), &[]);
            self.chunk_store
                .draw_bucket(&mut pass, RenderBucket::Transparent, camera.position);

            if draw_crosshair {
                self.crosshair_pipeline.draw(&mut pass);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        readback_texture_rgba(
            &self.device,
            &self.queue,
            &self.color_texture,
            self.width,
            self.height,
            self.format,
        )
    }

    pub fn render_to_png(
        &mut self,
        camera: &CameraFrame,
        path: &Path,
        draw_crosshair: bool,
    ) -> Result<(), RenderError> {
        let rgba = self.render_to_rgba(camera, draw_crosshair)?;
        save_rgba_png(path, self.width, self.height, &rgba)
    }
}

fn create_capture_color_texture(
    device: &Device,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("capture-color-texture"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn readback_texture_rgba(
    device: &Device,
    queue: &Queue,
    texture: &Texture,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> Result<Vec<u8>, RenderError> {
    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = width * bytes_per_pixel;
    let align = COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);

    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("capture-readback-buffer"),
        size: buffer_size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("capture-readback-encoder"),
    });
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &staging,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|err| RenderError::Readback(err.to_string()))?;

    rx.recv()
        .map_err(|err| RenderError::Readback(err.to_string()))?
        .map_err(|err| RenderError::Readback(err.to_string()))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|err| RenderError::Readback(err.to_string()))?;
    let row_bytes = unpadded_bytes_per_row as usize;
    let padded_row = padded_bytes_per_row as usize;
    let mut rgba = vec![0u8; row_bytes * height as usize];
    for row in 0..height as usize {
        let src_start = row * padded_row;
        let dst_start = row * row_bytes;
        rgba[dst_start..dst_start + row_bytes]
            .copy_from_slice(&mapped[src_start..src_start + row_bytes]);
    }
    drop(mapped);
    staging.unmap();

    if matches!(
        format,
        TextureFormat::Bgra8UnormSrgb | TextureFormat::Bgra8Unorm
    ) {
        for px in rgba.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
    }

    Ok(rgba)
}

pub fn save_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), RenderError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| RenderError::SaveImage(err.to_string()))?;
    }
    image::save_buffer(path, rgba, width, height, image::ColorType::Rgba8)
        .map_err(|err| RenderError::SaveImage(err.to_string()))
}
