use bytemuck::{Pod, Zeroable};
use glam::{Vec3, camera::rh};
use markward_core::{CHUNK_SIZE_METERS_F32, WorldPos};

#[derive(Debug, Clone, Copy)]
pub struct AtmosphereParams {
    pub sun_dir: Vec3,
    pub sun_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_height_falloff: f32,
    pub fog_base_height: f32,
}

impl AtmosphereParams {
    pub fn set_fog_for_chunk_radius(&mut self, load_radius_chunks: i32) {
        let radius_meters = (load_radius_chunks.max(2) as f32) * CHUNK_SIZE_METERS_F32;
        self.fog_end = (radius_meters - 8.0).max(24.0);
        self.fog_start = (self.fog_end * 0.40).max(16.0);
    }
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(0.45, 0.78, 0.42).normalize(),
            sun_color: [1.0, 0.95, 0.86],
            ambient_color: [0.28, 0.34, 0.44],
            fog_color: [0.42, 0.68, 0.92],
            fog_start: 0.0,
            fog_end: 0.0,
            fog_height_falloff: 0.015,
            fog_base_height: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CameraFrame {
    pub position: WorldPos,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_radians: f32,
    pub near_plane: f32,
}

impl CameraFrame {
    pub fn forward(&self) -> Vec3 {
        let cos_pitch = self.pitch.cos();
        Vec3::new(
            self.yaw.sin() * cos_pitch,
            self.pitch.sin(),
            -self.yaw.cos() * cos_pitch,
        )
        .normalize()
    }

    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin())
    }

    pub fn to_frame_uniform(&self, aspect: f32) -> FrameUniform {
        self.to_frame_uniform_with_atmosphere(aspect, &AtmosphereParams::default())
    }

    pub fn to_frame_uniform_with_atmosphere(
        &self,
        aspect: f32,
        atmosphere: &AtmosphereParams,
    ) -> FrameUniform {
        let origin_chunk = self.position.to_chunk_coord();
        let camera_local = self.position.to_chunk_local_meters(origin_chunk);
        let view = rh::view::look_to_mat4(camera_local, self.forward(), Vec3::Y);
        let proj = rh::proj::directx::perspective_infinite_reverse(
            self.fov_y_radians,
            aspect.max(f32::EPSILON),
            self.near_plane,
        );
        let view_proj = proj * view;

        FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            camera_local: camera_local.to_array(),
            near_plane: self.near_plane,
            origin_chunk: origin_chunk.0.to_array(),
            _pad: 0,
            sun_dir: atmosphere.sun_dir.normalize_or(Vec3::Y).to_array(),
            fog_start: atmosphere.fog_start,
            sun_color: atmosphere.sun_color,
            fog_end: atmosphere.fog_end,
            ambient_color: atmosphere.ambient_color,
            fog_height_falloff: atmosphere.fog_height_falloff,
            fog_color: atmosphere.fog_color,
            fog_base_height: atmosphere.fog_base_height,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub camera_local: [f32; 3],
    pub near_plane: f32,
    pub origin_chunk: [i32; 3],
    _pad: u32,
    pub sun_dir: [f32; 3],
    pub fog_start: f32,
    pub sun_color: [f32; 3],
    pub fog_end: f32,
    pub ambient_color: [f32; 3],
    pub fog_height_falloff: f32,
    pub fog_color: [f32; 3],
    pub fog_base_height: f32,
}
