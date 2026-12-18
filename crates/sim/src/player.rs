use std::f32::consts::{FRAC_PI_2, TAU};

use glam::DVec3;
use markward_core::{
    Aabb, VOXEL_SIZE_METERS, VerticalHit, VoxelCollider, VoxelCoord, VoxelRegistry, WorldPos,
    move_and_slide,
};

use crate::chunk_map::ChunkMap;

const MAX_PITCH_RADIANS: f32 = FRAC_PI_2 - 1.0_f32.to_radians();

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerConfig {
    pub half_width: f64,
    pub height: f64,
    pub eye_height: f64,
    pub walk_speed: f64,
    pub sprint_speed: f64,
    pub fly_speed: f64,
    pub fly_sprint_multiplier: f64,
    pub gravity: f64,
    pub jump_height: f64,
    pub step_height: f64,
    pub ground_accel: f64,
    pub air_accel: f64,
    pub terminal_velocity: f64,
    pub eye_smooth_rate: f64,
}

impl Default for PlayerConfig {
    fn default() -> Self {
        Self {
            half_width: 0.30,
            height: 1.80,
            eye_height: 1.70,
            walk_speed: 8.0 / 3.6,
            sprint_speed: 12.0 / 3.6,
            fly_speed: 10.0,
            fly_sprint_multiplier: 2.5,
            gravity: 13.5,
            jump_height: 0.60,
            step_height: VOXEL_SIZE_METERS,
            ground_accel: 24.0,
            air_accel: 6.0,
            terminal_velocity: 50.0,
            eye_smooth_rate: 18.0,
        }
    }
}

impl PlayerConfig {
    pub fn jump_velocity(&self) -> f64 {
        (2.0 * self.gravity * self.jump_height).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlayerMoveMode {
    #[default]
    Walk,
    Fly,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerInput {
    pub forward: f64,
    pub right: f64,
    pub vertical: f64,
    pub sprint: bool,
    pub jump_pressed: bool,
}

#[derive(Debug, Clone)]
pub struct Player {
    pub feet: WorldPos,
    pub velocity: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub mode: PlayerMoveMode,
    step_eye_offset: f64,
    pub config: PlayerConfig,
}

impl Player {
    pub fn new(feet: WorldPos, yaw: f32, pitch: f32, config: PlayerConfig) -> Self {
        Self {
            feet,
            velocity: DVec3::ZERO,
            yaw: yaw.rem_euclid(TAU),
            pitch: pitch.clamp(-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS),
            grounded: false,
            mode: PlayerMoveMode::Walk,
            step_eye_offset: 0.0,
            config,
        }
    }

    pub fn apply_look(&mut self, yaw_delta: f32, pitch_delta: f32) {
        self.yaw = (self.yaw + yaw_delta).rem_euclid(TAU);
        self.pitch = (self.pitch + pitch_delta).clamp(-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS);
    }

    pub fn toggle_fly_mode(&mut self) {
        self.mode = match self.mode {
            PlayerMoveMode::Walk => {
                self.grounded = false;
                PlayerMoveMode::Fly
            }
            PlayerMoveMode::Fly => PlayerMoveMode::Walk,
        };
        self.velocity = DVec3::ZERO;
        self.step_eye_offset = 0.0;
    }

    pub fn aabb(&self) -> Aabb {
        Aabb::from_feet(self.feet, self.config.half_width, self.config.height)
    }

    pub fn eye_position(&self) -> WorldPos {
        WorldPos::new(
            self.feet.0.x,
            self.feet.0.y + self.config.eye_height + self.step_eye_offset,
            self.feet.0.z,
        )
    }

    pub fn step(
        &mut self,
        input: &PlayerInput,
        chunks: &ChunkMap,
        registry: &VoxelRegistry,
        dt: f64,
    ) {
        let forward_xz = DVec3::new(f64::from(self.yaw.sin()), 0.0, f64::from(-self.yaw.cos()));
        let right_xz = DVec3::new(f64::from(self.yaw.cos()), 0.0, f64::from(self.yaw.sin()));

        match self.mode {
            PlayerMoveMode::Fly => {
                let move_dir =
                    forward_xz * input.forward + right_xz * input.right + DVec3::Y * input.vertical;
                if move_dir.length_squared() > 0.0 {
                    let speed = if input.sprint {
                        self.config.fly_speed * self.config.fly_sprint_multiplier
                    } else {
                        self.config.fly_speed
                    };
                    self.feet.0 += move_dir.normalize() * (speed * dt);
                }
                self.velocity = DVec3::ZERO;
                self.grounded = false;
                self.step_eye_offset = 0.0;
            }
            PlayerMoveMode::Walk => {
                self.step_walk(input, forward_xz, right_xz, chunks, registry, dt);
            }
        }
    }

    fn step_walk(
        &mut self,
        input: &PlayerInput,
        forward_xz: DVec3,
        right_xz: DVec3,
        chunks: &ChunkMap,
        registry: &VoxelRegistry,
        dt: f64,
    ) {
        let wish_raw = forward_xz * input.forward + right_xz * input.right;
        let wish_dir = if wish_raw.length_squared() > 0.0 {
            wish_raw.normalize()
        } else {
            DVec3::ZERO
        };

        let target_speed = if input.sprint {
            self.config.sprint_speed
        } else {
            self.config.walk_speed
        };
        let target_horiz = wish_dir * target_speed;
        let current_horiz = DVec3::new(self.velocity.x, 0.0, self.velocity.z);
        let horiz_diff = target_horiz - current_horiz;
        let accel = if self.grounded {
            self.config.ground_accel
        } else {
            self.config.air_accel
        };
        let max_change = accel * dt;
        let next_horiz = if horiz_diff.length_squared() > max_change * max_change {
            current_horiz + horiz_diff.normalize() * max_change
        } else {
            target_horiz
        };
        self.velocity.x = next_horiz.x;
        self.velocity.z = next_horiz.z;

        if self.grounded && input.jump_pressed {
            self.velocity.y = self.config.jump_velocity();
            self.grounded = false;
        }

        self.velocity.y =
            (self.velocity.y - self.config.gravity * dt).max(-self.config.terminal_velocity);

        let collider = ChunkCollider { chunks, registry };
        let result = move_and_slide(
            self.aabb(),
            self.velocity * dt,
            self.grounded,
            self.config.step_height,
            &collider,
        );

        self.feet = result.aabb.feet_position();
        if result.hit_x {
            self.velocity.x = 0.0;
        }
        if result.hit_z {
            self.velocity.z = 0.0;
        }

        match result.vertical_hit {
            VerticalHit::Floor => {
                self.grounded = true;
                self.velocity.y = 0.0;
            }
            VerticalHit::Ceiling => {
                self.grounded = false;
                self.velocity.y = self.velocity.y.min(0.0);
            }
            VerticalHit::None => {
                self.grounded = false;
            }
        }

        if result.stepped_up > 0.0 {
            self.step_eye_offset =
                (self.step_eye_offset - result.stepped_up).max(-self.config.step_height * 1.5);
        }
        self.step_eye_offset *= (-self.config.eye_smooth_rate * dt).exp();
        if self.step_eye_offset.abs() < 1e-4 {
            self.step_eye_offset = 0.0;
        }
    }
}

struct ChunkCollider<'a> {
    chunks: &'a ChunkMap,
    registry: &'a VoxelRegistry,
}

impl VoxelCollider for ChunkCollider<'_> {
    fn is_voxel_solid(&self, coord: VoxelCoord) -> bool {
        self.chunks.is_solid(coord, self.registry)
    }
}
