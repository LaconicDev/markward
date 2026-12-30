use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::DVec3;
use markward_core::{ClipmapConfig, ClipmapRingUpdate, LodChunkCoord, VoxelRegistry, WorldPos};
use markward_render::{ChunkNeighborhood, DEBUG_FLAG_LOD_TINT, Renderer};
use markward_sim::{
    CAPTURE_FORMAT_VERSION, CAPTURE_META_FILE, CAPTURE_SCREENSHOT_FILE, CaptureMeta, ChunkMap,
    ChunkStreamer, ClipmapStreamer, CoastMode, ColumnMap, DEFAULT_RAYCAST_MAX_DISTANCE,
    LodChunkMap, Player, PlayerConfig, PlayerInput, PlayerMoveMode, StreamingConfig,
    WorldOpenOptions, choose_spawn_xz, compute_spawn_position, create_unique_capture_dir,
    open_or_create_world, raycast_voxels,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use crate::camera::PlayerCamera;
use crate::cli::LaunchOptions;
use crate::input::InputState;

const FIXED_DT: f64 = 1.0 / 60.0;
const MAX_FRAME_DT: f64 = 0.25;
const TITLE_UPDATE_INTERVAL: Duration = Duration::from_millis(250);

pub struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    registry: Arc<VoxelRegistry>,
    textures_dir: PathBuf,
    texture_names: Vec<String>,
    chunks: ChunkMap,
    lod_chunks: LodChunkMap,
    columns: ColumnMap,
    streamer: ChunkStreamer,
    clipmap_streamer: ClipmapStreamer,
    pending_visibility: Vec<(LodChunkCoord, bool)>,
    pending_clipmap_updates: Vec<ClipmapRingUpdate>,
    world_dir: PathBuf,
    world_seed: u64,
    coast_mode: CoastMode,
    world_size_meters: u32,
    load_radius: i32,
    input: InputState,
    player: Player,
    prev_eye_pos: WorldPos,
    camera: PlayerCamera,
    last_frame: Option<Instant>,
    last_title_update: Option<Instant>,
    capture_banner: Option<(String, Instant)>,
    fps_frame_count: u32,
    fps_last_sample: Option<Instant>,
    displayed_fps: f64,
    displayed_frame_ms: f64,
    accumulator: f64,
}

impl App {
    pub fn new(options: &LaunchOptions) -> Self {
        let assets_dir = resolve_assets_dir();
        let materials_path = assets_dir.join("materials").join("voxels.ron");
        let loaded = VoxelRegistry::load_from_ron_file(&materials_path).unwrap_or_else(|err| {
            panic!(
                "failed to load voxel materials from {}: {err}",
                materials_path.display()
            )
        });
        let registry = Arc::new(loaded.registry);
        let textures_dir = assets_dir.join("textures");

        let loaded_capture = options.from_capture.as_ref().map(|path| {
            let (meta, _) = CaptureMeta::load_from_path(path).unwrap_or_else(|err| {
                panic!("failed to load capture from {}: {err}", path.display())
            });
            meta
        });

        let (effective_world_dir, outcome, streaming_config) =
            open_world_and_streaming(options, loaded_capture.as_ref());
        let world_cfg = outcome.generator.config().clone();
        let world_seed = world_cfg.seed;
        let coast_mode = world_cfg.coast_mode;
        let world_size_meters = world_cfg.world_size_meters;
        let load_radius = streaming_config.lod0_radius_chunks();

        let mut streamer = ChunkStreamer::new(outcome.generator, &registry, streaming_config)
            .unwrap_or_else(|err| panic!("failed to initialize world streamer: {err}"));
        let clipmap_config =
            ClipmapConfig::from_lod_config(streaming_config.lod, world_size_meters);
        let mut clipmap_streamer =
            ClipmapStreamer::new(Arc::clone(streamer.generator()), &registry, clipmap_config)
                .unwrap_or_else(|err| panic!("failed to initialize clipmap streamer: {err}"));

        let mut chunks = ChunkMap::new();
        let mut lod_chunks = LodChunkMap::new();
        let mut columns = ColumnMap::new();
        let mut pending_visibility = Vec::new();
        let mut pending_clipmap_updates = Vec::new();
        let player_config = PlayerConfig::default();

        let (mut spawn_position, mut spawn_yaw, mut spawn_pitch, mut spawn_mode, mut camera) =
            resolve_spawn_pose(
                loaded_capture.as_ref(),
                options,
                &mut streamer,
                &mut chunks,
                &mut columns,
                &registry,
                &player_config,
            );

        if let Some(pos) = options.pos {
            spawn_position = WorldPos::new(pos[0], pos[1], pos[2]);
            spawn_mode = PlayerMoveMode::Fly;
        }
        if let Some([yaw_deg, pitch_deg]) = options.look_deg {
            spawn_yaw = yaw_deg.to_radians();
            spawn_pitch = pitch_deg.to_radians();
        }
        let _ = &mut camera;

        let spawn_col = spawn_position.to_chunk_coord().to_column();
        streamer.populate_initial_area(spawn_col, &mut chunks, &mut columns);
        pending_visibility.extend(streamer.update(
            spawn_position,
            &[],
            &mut chunks,
            &mut columns,
            &mut lod_chunks,
        ));
        pending_clipmap_updates.extend(clipmap_streamer.update(spawn_position));

        let mut player = Player::new(spawn_position, spawn_yaw, spawn_pitch, player_config);
        player.mode = spawn_mode;
        let prev_eye_pos = player.eye_position();
        Self {
            window: None,
            renderer: None,
            registry,
            textures_dir,
            texture_names: loaded.texture_names,
            chunks,
            lod_chunks,
            columns,
            streamer,
            clipmap_streamer,
            pending_visibility,
            pending_clipmap_updates,
            world_dir: effective_world_dir,
            world_seed,
            coast_mode,
            world_size_meters,
            load_radius,
            input: InputState::default(),
            player,
            prev_eye_pos,
            camera,
            last_frame: None,
            last_title_update: None,
            capture_banner: None,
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
        for coord in self.lod_chunks.drain_removed() {
            renderer.remove_lod_chunk_mesh(coord);
        }
        for (coord, visible) in self.pending_visibility.drain(..) {
            renderer.set_lod_chunk_visible(coord, visible);
        }
        for (coord, generation) in self.chunks.drain_dirty() {
            let lod_coord = LodChunkCoord::from_lod0(coord);
            self.streamer.notify_chunk_submitted(lod_coord, generation);
            let neighborhood = ChunkNeighborhood::new(self.chunks.snapshot_neighborhood(coord));
            let visible = self.streamer.is_column_visible(lod_coord.to_column());
            renderer.submit_lod_chunk_mesh(
                lod_coord,
                generation,
                neighborhood,
                Arc::clone(&self.registry),
                visible,
            );
        }
        for (coord, generation) in self.lod_chunks.drain_dirty() {
            self.streamer.notify_chunk_submitted(coord, generation);
            let neighborhood = ChunkNeighborhood::new(self.lod_chunks.snapshot_neighborhood(coord));
            let visible = self.streamer.is_column_visible(coord.to_column());
            renderer.submit_lod_chunk_mesh(
                coord,
                generation,
                neighborhood,
                Arc::clone(&self.registry),
                visible,
            );
        }
    }

    fn sync_clipmap_to_renderer(&mut self) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        for update in self.pending_clipmap_updates.drain(..) {
            renderer.apply_clipmap_update(&update, &self.registry);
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
        let [v0, v1, v2] = self
            .renderer
            .as_ref()
            .map_or([0; 3], Renderer::visible_chunk_counts_by_lod);
        let gpu_visible = self
            .renderer
            .as_ref()
            .map_or(0, Renderer::visible_chunk_count);
        let gpu_loaded = self
            .renderer
            .as_ref()
            .map_or(0, Renderer::loaded_chunk_count);

        let banner = if let Some((msg, at)) = self.capture_banner.as_ref() {
            if now.duration_since(*at) < Duration::from_secs(3) {
                format!(" | {msg}")
            } else {
                self.capture_banner = None;
                String::new()
            }
        } else {
            String::new()
        };

        let lod_tint = if self
            .renderer
            .as_ref()
            .is_some_and(|r| (r.debug_flags() & DEBUG_FLAG_LOD_TINT) != 0)
        {
            " | LOD Tint: ON"
        } else {
            ""
        };

        window.set_title(&format!(
            "Markward | {:.0} FPS ({:.1} ms) | Seed {} | Feet ({:.1}, {:.1}, {:.1}) | Chunk ({}, {}, {}) | LOD (0/1/2): {v0}/{v1}/{v2} | GPU: {gpu_visible}/{gpu_loaded} | Mode [F]: {move_mode} | {mode}{lod_tint}{banner}",
            self.displayed_fps,
            self.displayed_frame_ms,
            self.world_seed,
            pos.0.x,
            pos.0.y,
            pos.0.z,
            chunk.x,
            chunk.y,
            chunk.z,
        ));
    }

    fn capture_debug_bundle(&mut self) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let eye = self.player.eye_position();
        let frame = self
            .camera
            .to_camera_frame(eye, self.player.yaw, self.player.pitch);
        let raycast_hit = raycast_voxels(
            eye,
            frame.forward().as_dvec3(),
            DEFAULT_RAYCAST_MAX_DISTANCE,
            &self.chunks,
            &self.registry,
        );
        let (width, height) = renderer.size();
        let loaded_gpu_chunks = renderer.loaded_chunk_count();

        let base_dir = Path::new("debug").join("captures");
        let capture_dir = match create_unique_capture_dir(&base_dir) {
            Ok(dir) => dir,
            Err(err) => {
                eprintln!("Failed to create capture directory: {err}");
                return;
            }
        };

        let screenshot_path = capture_dir.join(CAPTURE_SCREENSHOT_FILE);
        if let Err(err) = renderer.capture_png(&frame, &screenshot_path, true) {
            eprintln!("Failed to save capture screenshot: {err}");
            return;
        }

        let meta = CaptureMeta {
            format_version: CAPTURE_FORMAT_VERSION,
            world_dir: self.world_dir.clone(),
            seed: self.world_seed,
            coast_mode: self.coast_mode,
            world_size_meters: self.world_size_meters,
            load_radius: self.load_radius,
            player_feet: self.player.feet.0.to_array(),
            player_eye: eye.0.to_array(),
            yaw: self.player.yaw,
            pitch: self.player.pitch,
            fov_y_radians: self.camera.fov_y_radians,
            move_mode: self.player.mode,
            grounded: self.player.grounded,
            window_size: [width, height],
            raycast_hit,
            loaded_columns: self.columns.len(),
            loaded_sim_chunks: self.chunks.len() + self.lod_chunks.chunk_count(),
            loaded_gpu_chunks,
            note: None,
        };

        let meta_path = capture_dir.join(CAPTURE_META_FILE);
        if let Err(err) = meta.save_to_file(&meta_path) {
            eprintln!("Failed to save capture metadata: {err}");
            return;
        }

        println!("Captured debug bundle -> {}", capture_dir.display());
        self.capture_banner = Some((
            format!("Captured -> {}", capture_dir.display()),
            Instant::now(),
        ));
        self.last_title_update = None;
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

        let ready_meshes = self
            .renderer
            .as_mut()
            .map_or_else(Vec::new, Renderer::drain_ready_meshes);
        self.pending_visibility.extend(self.streamer.update(
            self.player.feet,
            &ready_meshes,
            &mut self.chunks,
            &mut self.columns,
            &mut self.lod_chunks,
        ));

        while self.accumulator >= FIXED_DT {
            self.prev_eye_pos = self.player.eye_position();
            let player_input = PlayerInput {
                forward,
                right,
                vertical,
                fly_boost,
                jump_pressed: self.input.take_jump_queued(),
            };
            let current_col = self.player.feet.to_chunk_coord().to_column();
            if self.player.mode == PlayerMoveMode::Walk
                && self.streamer.contains_column(current_col)
                && !self.columns.contains(current_col)
            {
                self.player.velocity = DVec3::ZERO;
            } else {
                self.player
                    .step(&player_input, &self.chunks, &self.registry, FIXED_DT);
            }
            self.accumulator -= FIXED_DT;
        }

        self.pending_visibility.extend(self.streamer.update(
            self.player.feet,
            &[],
            &mut self.chunks,
            &mut self.columns,
            &mut self.lod_chunks,
        ));
        self.pending_clipmap_updates
            .extend(self.clipmap_streamer.update(self.player.feet));

        self.fps_frame_count = self.fps_frame_count.saturating_add(1);
        self.update_window_title(now);
        self.sync_chunks_to_renderer();
        self.sync_clipmap_to_renderer();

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
        let mut renderer = match pollster::block_on(Renderer::new(
            Arc::clone(&window),
            size.width,
            size.height,
            &self.textures_dir,
            &self.texture_names,
        )) {
            Ok(renderer) => renderer,
            Err(err) => {
                eprintln!("Failed to initialize renderer: {err}");
                event_loop.exit();
                return;
            }
        };
        renderer.set_clipmap_config(self.clipmap_streamer.config());
        renderer
            .atmosphere_mut()
            .set_fog_for_lod_config(self.streamer.config().lod);

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.sync_chunks_to_renderer();
        self.sync_clipmap_to_renderer();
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
                    && !event.repeat
                    && event.physical_key == PhysicalKey::Code(KeyCode::F3)
                {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.toggle_lod_tint();
                        self.last_title_update = None;
                    }
                    return;
                }
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && event.physical_key == PhysicalKey::Code(KeyCode::F9)
                {
                    self.capture_debug_bundle();
                    return;
                }
                if event.state == ElementState::Pressed
                    && physical_escape(event.physical_key)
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

fn open_world_and_streaming(
    options: &LaunchOptions,
    loaded_capture: Option<&CaptureMeta>,
) -> (PathBuf, markward_sim::WorldOpenOutcome, StreamingConfig) {
    let open_started = Instant::now();
    let (effective_world_dir, outcome) = open_world_for_app(options, loaded_capture);
    let world_cfg = outcome.generator.config();
    let river_segments = outcome.generator.hydrology().segments().len();
    let action = if outcome.created_new {
        "Created"
    } else {
        "Loaded"
    };

    let streaming_config = if let Some(r) = options.load_radius {
        StreamingConfig::default().with_lod0_chunks(r)
    } else {
        StreamingConfig::default()
    };
    let lod_cfg = streaming_config.lod;
    println!(
        "{action} world at '{}' in {:.2?} (seed={}, coast={:?}, rivers={}, LOD0={:.0}m, LOD1={:.0}m, LOD2={:.0}m)",
        effective_world_dir.display(),
        open_started.elapsed(),
        world_cfg.seed,
        world_cfg.coast_mode,
        river_segments,
        lod_cfg.lod0_radius_meters,
        lod_cfg.lod1_radius_meters,
        lod_cfg.lod2_radius_meters
    );

    (effective_world_dir, outcome, streaming_config)
}

fn open_world_for_app(
    options: &LaunchOptions,
    loaded_capture: Option<&CaptureMeta>,
) -> (PathBuf, markward_sim::WorldOpenOutcome) {
    let effective_world_dir = if options.world_dir_explicit {
        options.world_dir.clone()
    } else if let Some(capture) = loaded_capture {
        capture.world_dir.clone()
    } else {
        options.world_dir.clone()
    };

    let open_options = WorldOpenOptions {
        world_dir: effective_world_dir.clone(),
        new_world: options.new_world,
        seed: options.seed,
        coast_mode: options.coast_mode,
    };
    let outcome = open_or_create_world(&open_options).unwrap_or_else(|err| {
        panic!(
            "failed to open or create world at {}: {err} (pass --new-world to recreate the saved world)",
            effective_world_dir.display()
        )
    });
    if let Some(warning) = outcome.ignored_overrides_warning.as_ref() {
        eprintln!("{warning}");
    }
    (effective_world_dir, outcome)
}

fn resolve_spawn_pose(
    loaded_capture: Option<&CaptureMeta>,
    options: &LaunchOptions,
    streamer: &mut ChunkStreamer,
    chunks: &mut ChunkMap,
    columns: &mut ColumnMap,
    registry: &VoxelRegistry,
    player_config: &PlayerConfig,
) -> (WorldPos, f32, f32, PlayerMoveMode, PlayerCamera) {
    if let Some(capture) = loaded_capture {
        let feet = WorldPos::new(
            capture.player_feet[0],
            capture.player_feet[1],
            capture.player_feet[2],
        );
        let cam = PlayerCamera {
            fov_y_radians: capture.fov_y_radians,
            ..PlayerCamera::default()
        };
        (feet, capture.yaw, capture.pitch, PlayerMoveMode::Fly, cam)
    } else if let Some(pos) = options.pos {
        (
            WorldPos::new(pos[0], pos[1], pos[2]),
            0.0,
            0.0,
            PlayerMoveMode::Fly,
            PlayerCamera::default(),
        )
    } else {
        let (spawn_x, spawn_z) = choose_spawn_xz(streamer.generator());
        let spawn_col = WorldPos::new(spawn_x, 0.0, spawn_z)
            .to_chunk_coord()
            .to_column();
        streamer.populate_initial_area(spawn_col, chunks, columns);
        let pos = compute_spawn_position(
            spawn_x,
            spawn_z,
            streamer.generator(),
            chunks,
            registry,
            player_config.half_width,
        );
        (pos, 0.0, 0.0, PlayerMoveMode::Walk, PlayerCamera::default())
    }
}

fn physical_escape(key: PhysicalKey) -> bool {
    key == PhysicalKey::Code(KeyCode::Escape)
}

fn axis_from_keys(positive: bool, negative: bool) -> f64 {
    match (positive, negative) {
        (true, false) => 1.0,
        (false, true) => -1.0,
        _ => 0.0,
    }
}

fn resolve_assets_dir() -> PathBuf {
    let cwd_assets = PathBuf::from("assets");
    if cwd_assets.join("materials").join("voxels.ron").is_file() {
        return cwd_assets;
    }
    if let Ok(exe_path) = std::env::current_exe()
        && let Some(exe_dir) = exe_path.parent()
    {
        for ancestor in exe_dir.ancestors().take(4) {
            let candidate = ancestor.join("assets");
            if candidate.join("materials").join("voxels.ron").is_file() {
                return candidate;
            }
        }
    }
    cwd_assets
}
