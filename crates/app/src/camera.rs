use markward_core::WorldPos;
use markward_render::CameraFrame;

#[derive(Debug, Clone, Copy)]
pub struct PlayerCamera {
    pub fov_y_radians: f32,
    pub near_plane: f32,
    pub mouse_sensitivity: f64,
}

impl Default for PlayerCamera {
    fn default() -> Self {
        Self {
            fov_y_radians: 70.0_f32.to_radians(),
            near_plane: 0.05,
            mouse_sensitivity: 0.0022,
        }
    }
}

impl PlayerCamera {
    pub fn to_camera_frame(self, position: WorldPos, yaw: f32, pitch: f32) -> CameraFrame {
        CameraFrame {
            position,
            yaw,
            pitch,
            fov_y_radians: self.fov_y_radians,
            near_plane: self.near_plane,
        }
    }
}
