use bytemuck::{Pod, Zeroable};
use glam::{Vec3, camera::rh};
use markward_core::{CHUNK_SIZE_METERS_F32, LodConfig, WorldPos};

pub const DEBUG_FLAG_LOD_TINT: u32 = 1 << 0;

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
    pub low_fog_color: [f32; 3],
    pub low_fog_strength: f32,
    pub sky_zenith_color: [f32; 3],
}

impl AtmosphereParams {
    pub fn set_fog_for_chunk_radius(&mut self, load_radius_chunks: i32) {
        let radius_meters = (load_radius_chunks.max(2) as f32) * CHUNK_SIZE_METERS_F32;
        self.fog_end = (radius_meters - 8.0).max(24.0);
        self.fog_start = (self.fog_end * 0.40).max(16.0);
    }

    pub fn set_fog_for_lod_config(&mut self, lod: LodConfig) {
        self.fog_start = (lod.lod0_radius_meters * 1.75).max(192.0);
        self.fog_end = (lod.far_horizon_radius_meters - 64.0).max(self.fog_start + 256.0);
        self.fog_height_falloff = 0.012;
        self.fog_base_height = 0.0;
    }
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(0.45, 0.78, 0.42).normalize(),
            sun_color: [1.0, 0.95, 0.86],
            ambient_color: [0.28, 0.34, 0.44],
            fog_color: [0.56, 0.64, 0.73],
            fog_start: 0.0,
            fog_end: 0.0,
            fog_height_falloff: 0.012,
            fog_base_height: 0.0,
            low_fog_color: [0.56, 0.58, 0.60],
            low_fog_strength: 0.42,
            sky_zenith_color: [0.16, 0.34, 0.64],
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
        self.to_frame_uniform_with_params(aspect, atmosphere, 0)
    }

    pub fn to_frame_uniform_with_params(
        &self,
        aspect: f32,
        atmosphere: &AtmosphereParams,
        debug_flags: u32,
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
        let inv_view_proj = view_proj.inverse();

        FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_local: camera_local.to_array(),
            near_plane: self.near_plane,
            origin_chunk: origin_chunk.0.to_array(),
            debug_flags,
            sun_dir: atmosphere.sun_dir.normalize_or(Vec3::Y).to_array(),
            fog_start: atmosphere.fog_start,
            sun_color: atmosphere.sun_color,
            fog_end: atmosphere.fog_end,
            ambient_color: atmosphere.ambient_color,
            fog_height_falloff: atmosphere.fog_height_falloff,
            fog_color: atmosphere.fog_color,
            fog_base_height: atmosphere.fog_base_height,
            low_fog_color: atmosphere.low_fog_color,
            low_fog_strength: atmosphere.low_fog_strength,
            sky_zenith_color: atmosphere.sky_zenith_color,
            time_seconds: 0.0,
            clipmap_ring0_origin: [0, 0],
            clipmap_ring0_active: 0,
            macro_normal_end_dist: 896.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_local: [f32; 3],
    pub near_plane: f32,
    pub origin_chunk: [i32; 3],
    pub debug_flags: u32,
    pub sun_dir: [f32; 3],
    pub fog_start: f32,
    pub sun_color: [f32; 3],
    pub fog_end: f32,
    pub ambient_color: [f32; 3],
    pub fog_height_falloff: f32,
    pub fog_color: [f32; 3],
    pub fog_base_height: f32,
    pub low_fog_color: [f32; 3],
    pub low_fog_strength: f32,
    pub sky_zenith_color: [f32; 3],
    pub time_seconds: f32,
    pub clipmap_ring0_origin: [i32; 2],
    pub clipmap_ring0_active: u32,
    pub macro_normal_end_dist: f32,
}

const _: () = assert!(std::mem::size_of::<FrameUniform>() == 272);
