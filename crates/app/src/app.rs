use std::sync::Arc;
use std::time::{Duration, Instant};

use markward_core::{FaceTextures, RenderKind, VoxelDef, VoxelRegistry, WorldPos};
use markward_render::{
    ChunkNeighborhood, Renderer, TEX_COBBLESTONE, TEX_DIRT, TEX_GRASS_SIDE, TEX_GRASS_TOP,
    TEX_SAND, TEX_STONE, TEX_STONE_BRICK, TEX_WOOD_PLANKS,
};
use markward_sim::{
    ChunkMap, LandscapePalette, Player, PlayerConfig, PlayerInput, PlayerMoveMode,
    build_manual_landscape,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use crate::camera::PlayerCamera;
use crate::input::InputState;

const FIXED_DT: f64 = 1.0 / 60.0;
const MAX_FRAME_DT: f64 = 0.25;
const TITLE_UPDATE_INTERVAL: Duration = Duration::from_millis(250);

pub struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    registry: Arc<VoxelRegistry>,
    chunks: ChunkMap,
    input: InputState,
    player: Player,
    prev_eye_pos: WorldPos,
    camera: PlayerCamera,
    last_frame: Option<Instant>,
    last_title_update: Option<Instant>,
    fps_frame_count: u32,
    fps_last_sample: Option<Instant>,
    displayed_fps: f64,
    displayed_frame_ms: f64,
    accumulator: f64,
}

impl App {
    pub fn new() -> Self {
        let (registry, palette) = build_placeholder_registry();
        let landscape = build_manual_landscape(palette);
        let player = Player::new(
            landscape.spawn_position,
            landscape.spawn_yaw,
            landscape.spawn_pitch,
            PlayerConfig::default(),
        );
        let prev_eye_pos = player.eye_position();
        Self {
            window: None,
            renderer: None,
            registry,
            chunks: landscape.chunks,
            input: InputState::default(),
            player,
            prev_eye_pos,
            camera: PlayerCamera::default(),
            last_frame: None,
            last_title_update: None,
            fps_frame_count: 0,
            fps_last_sample: None,
            displayed_fps: 0.0,
            displayed_frame_ms: 0.0,
            accumulator: 0.0,
        }
    }

    fn sync_chunks_to_renderer(&mut self) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        for coord in self.chunks.drain_removed() {
            renderer.remove_chunk_mesh(coord);
        }
        for (coord, generation) in self.chunks.drain_dirty() {
            let neighborhood = ChunkNeighborhood::new(self.chunks.snapshot_neighborhood(coord));
            renderer.submit_chunk_mesh(coord, generation, neighborhood, Arc::clone(&self.registry));
        }
    }

    fn set_cursor_captured(&mut self, captured: bool) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if captured {
            let grabbed = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            window.set_cursor_visible(!grabbed);
            self.input.set_cursor_captured(grabbed);
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
            self.input.set_cursor_captured(false);
        }
    }

    fn update_window_title(&mut self, now: Instant) {
        let should_update = self
            .last_title_update
            .is_none_or(|prev| now.duration_since(prev) >= TITLE_UPDATE_INTERVAL);
        if !should_update {
            return;
        }
        self.last_title_update = Some(now);

        if let Some(prev) = self.fps_last_sample {
            let elapsed = now.duration_since(prev).as_secs_f64();
            if elapsed > 0.0 && self.fps_frame_count > 0 {
                self.displayed_fps = f64::from(self.fps_frame_count) / elapsed;
                self.displayed_frame_ms = (elapsed * 1000.0) / f64::from(self.fps_frame_count);
                self.fps_frame_count = 0;
                self.fps_last_sample = Some(now);
            }
        } else {
            self.fps_last_sample = Some(now);
            self.fps_frame_count = 0;
        }

        let Some(window) = self.window.as_ref() else {
            return;
        };

        let pos = self.player.feet;
        let chunk = pos.to_chunk_coord().0;
        let yaw_deg = self.player.yaw.to_degrees();
        let pitch_deg = self.player.pitch.to_degrees();
        let move_mode = match self.player.mode {
            PlayerMoveMode::Walk if self.player.grounded => "Walk (Ground)",
            PlayerMoveMode::Walk => "Walk (Air)",
            PlayerMoveMode::Fly => "Fly",
        };
        let mode = if self.input.is_cursor_captured() {
            "Captured (Esc to release)"
        } else {
            "Click to capture"
        };
        let chunk_count = self
            .renderer
            .as_ref()
            .map_or(0, Renderer::loaded_chunk_count);

        window.set_title(&format!(
            "Markward | {:.0} FPS ({:.1} ms) | Feet ({:.2}, {:.2}, {:.2}) | Chunk ({}, {}, {}) | Chunks: {chunk_count} | Mode [F]: {move_mode} | Yaw {:.1}° Pitch {:.1}° | {mode}",
            self.displayed_fps,
            self.displayed_frame_ms,
            pos.0.x,
            pos.0.y,
            pos.0.z,
            chunk.x,
            chunk.y,
            chunk.z,
            yaw_deg,
            pitch_deg
        ));
    }

    fn tick_and_render(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let frame_dt = self
            .last_frame
            .map_or(FIXED_DT, |prev| now.duration_since(prev).as_secs_f64())
            .min(MAX_FRAME_DT);
        self.last_frame = Some(now);
        self.accumulator += frame_dt;

        let (dx, dy) = self.input.take_mouse_delta();
        if dx != 0.0 || dy != 0.0 {
            let sensitivity = self.camera.mouse_sensitivity;
            self.player
                .apply_look((dx * sensitivity) as f32, -(dy * sensitivity) as f32);
        }

        let forward = axis_from_keys(
            self.input.is_key_pressed(KeyCode::KeyW),
            self.input.is_key_pressed(KeyCode::KeyS),
        );
        let right = axis_from_keys(
            self.input.is_key_pressed(KeyCode::KeyD),
            self.input.is_key_pressed(KeyCode::KeyA),
        );
        let shift_held = self.input.is_key_pressed(KeyCode::ShiftLeft)
            || self.input.is_key_pressed(KeyCode::ShiftRight);
        let vertical = axis_from_keys(self.input.is_key_pressed(KeyCode::Space), shift_held);
        let fly_boost = self.input.is_key_pressed(KeyCode::ControlLeft);

        while self.accumulator >= FIXED_DT {
            self.prev_eye_pos = self.player.eye_position();
            let player_input = PlayerInput {
                forward,
                right,
                vertical,
                fly_boost,
                jump_pressed: self.input.take_jump_queued(),
            };
            self.player
                .step(&player_input, &self.chunks, &self.registry, FIXED_DT);
            self.accumulator -= FIXED_DT;
        }

        self.fps_frame_count = self.fps_frame_count.saturating_add(1);
        self.update_window_title(now);
        self.sync_chunks_to_renderer();

        let alpha = (self.accumulator / FIXED_DT).clamp(0.0, 1.0);
        let render_eye = WorldPos(
            self.prev_eye_pos
                .0
                .lerp(self.player.eye_position().0, alpha),
        );
        let frame = self
            .camera
            .to_camera_frame(render_eye, self.player.yaw, self.player.pitch);
        if let Some(renderer) = self.renderer.as_mut()
            && let Err(err) = renderer.render(&frame)
        {
            eprintln!("Render error: {err}");
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = WindowAttributes::default()
            .with_title("Markward")
            .with_inner_size(LogicalSize::new(1280, 720))
            .with_resizable(true);

        let window = match event_loop.create_window(attrs) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                eprintln!("Failed to create window: {err}");
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let renderer =
            match pollster::block_on(Renderer::new(Arc::clone(&window), size.width, size.height)) {
                Ok(renderer) => renderer,
                Err(err) => {
                    eprintln!("Failed to initialize renderer: {err}");
                    event_loop.exit();
                    return;
                }
            };

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.sync_chunks_to_renderer();
        self.last_frame = Some(Instant::now());
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.set_cursor_captured(false);
                self.input.clear_keys();
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.input.is_cursor_captured() {
                    self.set_cursor_captured(true);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && event.physical_key == PhysicalKey::Code(KeyCode::KeyF)
                {
                    self.player.toggle_fly_mode();
                    self.prev_eye_pos = self.player.eye_position();
                    self.last_title_update = None;
                    return;
                }
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape)
                    && self.input.is_cursor_captured()
                {
                    self.set_cursor_captured(false);
                    return;
                }
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && event.physical_key == PhysicalKey::Code(KeyCode::Space)
                {
                    self.input.queue_jump();
                }
                self.input.on_key(event.physical_key, event.state);
            }
            WindowEvent::RedrawRequested => {
                self.tick_and_render(event_loop);
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            self.input.on_mouse_motion(delta);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn axis_from_keys(positive: bool, negative: bool) -> f64 {
    match (positive, negative) {
        (true, false) => 1.0,
        (false, true) => -1.0,
        _ => 0.0,
    }
}

fn build_placeholder_registry() -> (Arc<VoxelRegistry>, LandscapePalette) {
    let mut registry = VoxelRegistry::new();
    let grass = registry
        .register(VoxelDef {
            name: "grass".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::top_bottom_sides(TEX_GRASS_TOP, TEX_DIRT, TEX_GRASS_SIDE),
        })
        .expect("register grass");
    let dirt = registry
        .register(VoxelDef {
            name: "dirt".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_DIRT),
        })
        .expect("register dirt");
    let stone = registry
        .register(VoxelDef {
            name: "stone".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_STONE),
        })
        .expect("register stone");
    let sand = registry
        .register(VoxelDef {
            name: "sand".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_SAND),
        })
        .expect("register sand");
    let stone_brick = registry
        .register(VoxelDef {
            name: "stone_brick".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_STONE_BRICK),
        })
        .expect("register stone_brick");
    let cobblestone = registry
        .register(VoxelDef {
            name: "cobblestone".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_COBBLESTONE),
        })
        .expect("register cobblestone");
    let wood_planks = registry
        .register(VoxelDef {
            name: "wood_planks".to_owned(),
            render_kind: RenderKind::Opaque,
            solid: true,
            textures: FaceTextures::all(TEX_WOOD_PLANKS),
        })
        .expect("register wood_planks");

    let palette = LandscapePalette {
        grass,
        dirt,
        stone,
        sand,
        stone_brick,
        cobblestone,
        wood_planks,
    };
    (Arc::new(registry), palette)
}
