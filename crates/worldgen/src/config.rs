pub const DEFAULT_WORLD_SIZE_METERS: u32 = 96_000;
pub const MAX_WORLD_SIZE_METERS: u32 = 96_000;
pub const DEFAULT_PUSH_SEGMENT_COUNT: u32 = 200_000;

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoastEdge {
    North,
    South,
    East,
    West,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoastMode {
    OceanEdge(CoastEdge),
    Landlocked,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldGenConfig {
    pub seed: u64,
    pub world_size_meters: u32,
    pub coast_mode: CoastMode,
    pub push_segment_count: u32,
    pub micro_detail_amplitude: f32,
}

impl Default for WorldGenConfig {
    fn default() -> Self {
        Self {
            seed: 1470,
            world_size_meters: DEFAULT_WORLD_SIZE_METERS,
            coast_mode: CoastMode::OceanEdge(CoastEdge::West),
            push_segment_count: DEFAULT_PUSH_SEGMENT_COUNT,
            micro_detail_amplitude: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    InvalidWorldSize(u32),
    InvalidPushSegmentCount(u32),
    InvalidMicroDetailAmplitude,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorldSize(size) => write!(
                f,
                "invalid world_size_meters {size}: must be in 1024..={MAX_WORLD_SIZE_METERS} and divisible by 128"
            ),
            Self::InvalidPushSegmentCount(count) => {
                write!(f, "invalid push_segment_count {count}: must be > 0")
            }
            Self::InvalidMicroDetailAmplitude => {
                write!(f, "invalid micro_detail_amplitude: must be finite and >= 0")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl WorldGenConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.world_size_meters < 1024
            || self.world_size_meters > MAX_WORLD_SIZE_METERS
            || !self.world_size_meters.is_multiple_of(128)
        {
            return Err(ConfigError::InvalidWorldSize(self.world_size_meters));
        }
        if self.push_segment_count == 0 {
            return Err(ConfigError::InvalidPushSegmentCount(
                self.push_segment_count,
            ));
        }
        if !self.micro_detail_amplitude.is_finite() || self.micro_detail_amplitude < 0.0 {
            return Err(ConfigError::InvalidMicroDetailAmplitude);
        }
        Ok(())
    }

    pub fn half_size_meters(&self) -> f32 {
        self.world_size_meters as f32 * 0.5
    }

    pub fn min_bound_meters(&self) -> f32 {
        -self.half_size_meters()
    }

    pub fn max_bound_meters(&self) -> f32 {
        self.half_size_meters()
    }

    pub fn contains_world_xz(&self, x: f64, z: f64) -> bool {
        let min = f64::from(self.min_bound_meters());
        let max = f64::from(self.max_bound_meters());
        x >= min && x < max && z >= min && z < max
    }
}
