use std::collections::HashSet;

use winit::event::ElementState;
use winit::keyboard::{KeyCode, PhysicalKey};

#[derive(Debug, Default)]
pub struct InputState {
    pressed_keys: HashSet<KeyCode>,
    mouse_delta: (f64, f64),
    cursor_captured: bool,
    jump_queued: bool,
}

impl InputState {
    pub fn on_key(&mut self, physical_key: PhysicalKey, state: ElementState) {
        let PhysicalKey::Code(code) = physical_key else {
            return;
        };
        match state {
            ElementState::Pressed => {
                self.pressed_keys.insert(code);
            }
            ElementState::Released => {
                self.pressed_keys.remove(&code);
            }
        }
    }

    pub fn on_mouse_motion(&mut self, delta: (f64, f64)) {
        if self.cursor_captured {
            self.mouse_delta.0 += delta.0;
            self.mouse_delta.1 += delta.1;
        }
    }

    pub fn is_key_pressed(&self, code: KeyCode) -> bool {
        self.pressed_keys.contains(&code)
    }

    pub fn take_mouse_delta(&mut self) -> (f64, f64) {
        let delta = self.mouse_delta;
        self.mouse_delta = (0.0, 0.0);
        delta
    }

    pub fn queue_jump(&mut self) {
        self.jump_queued = true;
    }

    pub fn take_jump_queued(&mut self) -> bool {
        std::mem::take(&mut self.jump_queued)
    }

    pub fn clear_keys(&mut self) {
        self.pressed_keys.clear();
        self.mouse_delta = (0.0, 0.0);
        self.jump_queued = false;
    }

    pub fn set_cursor_captured(&mut self, captured: bool) {
        self.cursor_captured = captured;
        self.mouse_delta = (0.0, 0.0);
    }

    pub fn is_cursor_captured(&self) -> bool {
        self.cursor_captured
    }
}
