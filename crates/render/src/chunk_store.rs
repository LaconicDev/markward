use std::collections::HashMap;
use std::ops::Range;

use glam::DVec3;
use markward_core::{LodChunkCoord, LodLevel, WorldPos};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    Device, Queue, RenderPass, ShaderStages,
};

use crate::mesher::{MeshBucketData, MeshedChunk};
use crate::renderer::RenderBucket;
use crate::vertex::ChunkGpuMeta;

const INITIAL_META_CAPACITY: usize = 256;

struct GpuBucketBuffers {
    _face_buffer: Buffer,
    bind_group: BindGroup,
    dir_ranges: [Range<u32>; 6],
}

impl GpuBucketBuffers {
    fn from_mesh(
        device: &Device,
        layout: &BindGroupLayout,
        label: &str,
        data: &MeshBucketData,
    ) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        let face_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(&format!("{label}-faces")),
            contents: bytemuck::cast_slice(&data.faces),
            usage: BufferUsages::STORAGE,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some(&format!("{label}-faces-bg")),
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: face_buffer.as_entire_binding(),
            }],
        });
        Some(Self {
            _face_buffer: face_buffer,
            bind_group,
            dir_ranges: data.dir_ranges.clone(),
        })
    }
}

struct GpuChunkEntry {
    coord: LodChunkCoord,
    generation: u64,
    slot: u32,
    visible: bool,
    opaque: Option<GpuBucketBuffers>,
    cutout: Option<GpuBucketBuffers>,
    transparent: Option<GpuBucketBuffers>,
}

pub struct ChunkMeshStore {
    entries: HashMap<LodChunkCoord, GpuChunkEntry>,
    free_slots: Vec<u32>,
    next_slot: u32,
    loaded_counts: [usize; LodLevel::COUNT],
    visible_counts: [usize; LodLevel::COUNT],
    meta_capacity: usize,
    meta_cpu: Vec<ChunkGpuMeta>,
    meta_buffer: Buffer,
    meta_bind_group_layout: BindGroupLayout,
    meta_bind_group: BindGroup,
    faces_bind_group_layout: BindGroupLayout,
}

impl ChunkMeshStore {
    pub fn new(device: &Device) -> Self {
        let meta_capacity = INITIAL_META_CAPACITY;
        let meta_cpu = vec![ChunkGpuMeta::new(LodChunkCoord::default()); meta_capacity];
        let meta_buffer = create_meta_buffer(device, meta_capacity);

        let meta_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("chunk-meta-bind-group-layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let faces_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("chunk-faces-bind-group-layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let meta_bind_group = create_meta_bind_group(device, &meta_bind_group_layout, &meta_buffer);

        Self {
            entries: HashMap::new(),
            free_slots: Vec::new(),
            next_slot: 0,
            loaded_counts: [0; LodLevel::COUNT],
            visible_counts: [0; LodLevel::COUNT],
            meta_capacity,
            meta_cpu,
            meta_buffer,
            meta_bind_group_layout,
            meta_bind_group,
            faces_bind_group_layout,
        }
    }

    pub fn meta_bind_group_layout(&self) -> &BindGroupLayout {
        &self.meta_bind_group_layout
    }

    pub fn meta_bind_group(&self) -> &BindGroup {
        &self.meta_bind_group
    }

    pub fn faces_bind_group_layout(&self) -> &BindGroupLayout {
        &self.faces_bind_group_layout
    }

    pub fn chunk_count(&self) -> usize {
        self.entries.len()
    }

    pub fn visible_chunk_count(&self) -> usize {
        self.visible_counts.iter().sum()
    }

    pub fn visible_chunk_counts_by_lod(&self) -> [usize; LodLevel::COUNT] {
        self.visible_counts
    }

    pub fn loaded_chunk_counts_by_lod(&self) -> [usize; LodLevel::COUNT] {
        self.loaded_counts
    }

    pub fn set_chunk_visible(&mut self, coord: LodChunkCoord, visible: bool) {
        if let Some(entry) = self.entries.get_mut(&coord)
            && entry.visible != visible
        {
            entry.visible = visible;
            let level_idx = coord.level.index();
            if visible {
                self.visible_counts[level_idx] += 1;
            } else {
                self.visible_counts[level_idx] -= 1;
            }
        }
    }

    pub fn remove_chunk(&mut self, coord: LodChunkCoord) {
        if let Some(entry) = self.entries.remove(&coord) {
            let level_idx = coord.level.index();
            self.loaded_counts[level_idx] -= 1;
            if entry.visible {
                self.visible_counts[level_idx] -= 1;
            }
            self.free_slots.push(entry.slot);
        }
    }

    pub fn upload_chunk(&mut self, device: &Device, queue: &Queue, meshed: &MeshedChunk) {
        self.upload_chunk_with_visibility(device, queue, meshed, true);
    }

    pub fn upload_chunk_with_visibility(
        &mut self,
        device: &Device,
        queue: &Queue,
        meshed: &MeshedChunk,
        default_visible: bool,
    ) {
        if let Some(existing) = self.entries.get(&meshed.coord)
            && existing.generation > meshed.generation
        {
            return;
        }

        if meshed.data.is_empty() {
            self.remove_chunk(meshed.coord);
            return;
        }

        let (slot, visible) = if let Some(existing) = self.entries.get(&meshed.coord) {
            (existing.slot, existing.visible)
        } else {
            let slot = if let Some(reused) = self.free_slots.pop() {
                reused
            } else {
                let allocated = self.next_slot;
                self.next_slot += 1;
                allocated
            };
            let level_idx = meshed.coord.level.index();
            self.loaded_counts[level_idx] += 1;
            if default_visible {
                self.visible_counts[level_idx] += 1;
            }
            (slot, default_visible)
        };

        self.ensure_meta_capacity(device, queue, slot as usize + 1);
        let meta = ChunkGpuMeta::new(meshed.coord);
        self.meta_cpu[slot as usize] = meta;
        let byte_offset = (slot as usize * size_of::<ChunkGpuMeta>()) as u64;
        queue.write_buffer(&self.meta_buffer, byte_offset, bytemuck::bytes_of(&meta));

        let label = format!(
            "chunk-lod{}-{}-{}-{}",
            meshed.coord.level.as_u8(),
            meshed.coord.coord.x,
            meshed.coord.coord.y,
            meshed.coord.coord.z
        );
        let opaque = GpuBucketBuffers::from_mesh(
            device,
            &self.faces_bind_group_layout,
            &format!("{label}-opaque"),
            &meshed.data.opaque,
        );
        let cutout = GpuBucketBuffers::from_mesh(
            device,
            &self.faces_bind_group_layout,
            &format!("{label}-cutout"),
            &meshed.data.cutout,
        );
        let transparent = GpuBucketBuffers::from_mesh(
            device,
            &self.faces_bind_group_layout,
            &format!("{label}-transparent"),
            &meshed.data.transparent,
        );

        self.entries.insert(
            meshed.coord,
            GpuChunkEntry {
                coord: meshed.coord,
                generation: meshed.generation,
                slot,
                visible,
                opaque,
                cutout,
                transparent,
            },
        );
    }

    pub fn draw_bucket<'a>(
        &'a self,
        pass: &mut RenderPass<'a>,
        bucket: RenderBucket,
        camera_pos: WorldPos,
    ) {
        let cam = camera_pos.0;
        for entry in self.entries.values() {
            if !entry.visible {
                continue;
            }
            let bufs = match bucket {
                RenderBucket::Opaque => entry.opaque.as_ref(),
                RenderBucket::Cutout => entry.cutout.as_ref(),
                RenderBucket::Transparent => entry.transparent.as_ref(),
            };
            let Some(bufs) = bufs else {
                continue;
            };

            let min = entry.coord.to_world_origin().0;
            let max = min + DVec3::splat(entry.coord.level.chunk_size_meters());
            let visible = [
                cam.x > min.x,
                cam.x < max.x,
                cam.y > min.y,
                cam.y < max.y,
                cam.z > min.z,
                cam.z < max.z,
            ];

            let any_visible = visible
                .iter()
                .zip(bufs.dir_ranges.iter())
                .any(|(&vis, range)| vis && !range.is_empty());
            if !any_visible {
                continue;
            }

            pass.set_bind_group(3, &bufs.bind_group, &[]);
            for (is_vis, range) in visible.into_iter().zip(bufs.dir_ranges.iter()) {
                if is_vis && !range.is_empty() {
                    pass.draw(
                        (range.start * 6)..(range.end * 6),
                        entry.slot..(entry.slot + 1),
                    );
                }
            }
        }
    }

    fn ensure_meta_capacity(&mut self, device: &Device, queue: &Queue, required: usize) {
        if required <= self.meta_capacity {
            return;
        }
        let mut new_capacity = self.meta_capacity;
        while new_capacity < required {
            new_capacity *= 2;
        }
        self.meta_cpu
            .resize(new_capacity, ChunkGpuMeta::new(LodChunkCoord::default()));
        let new_buffer = create_meta_buffer(device, new_capacity);
        queue.write_buffer(&new_buffer, 0, bytemuck::cast_slice(&self.meta_cpu));
        self.meta_bind_group =
            create_meta_bind_group(device, &self.meta_bind_group_layout, &new_buffer);
        self.meta_buffer = new_buffer;
        self.meta_capacity = new_capacity;
    }
}

fn create_meta_buffer(device: &Device, capacity: usize) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("chunk-meta-storage-buffer"),
        size: (capacity * size_of::<ChunkGpuMeta>()) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_meta_bind_group(device: &Device, layout: &BindGroupLayout, buffer: &Buffer) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("chunk-meta-bind-group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}
