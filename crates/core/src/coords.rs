use glam::{DVec3, IVec2, IVec3, Vec3};

pub const VOXEL_SIZE_METERS: f64 = 0.5;
pub const VOXEL_SIZE_METERS_F32: f32 = 0.5;
pub const VOXELS_PER_METER: i32 = 2;

pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_SIZE_I32: i32 = 32;
pub const CHUNK_SIZE_U32: u32 = 32;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
pub const CHUNK_SIZE_METERS: f64 = 16.0;
pub const CHUNK_SIZE_METERS_F32: f32 = 16.0;

pub const SUBVOXEL_GRID: usize = 8;
pub const SUBVOXEL_SIZE_METERS: f64 = 0.0625;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Face {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl Face {
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn normal(self) -> IVec3 {
        match self {
            Self::PosX => IVec3::X,
            Self::NegX => IVec3::NEG_X,
            Self::PosY => IVec3::Y,
            Self::NegY => IVec3::NEG_Y,
            Self::PosZ => IVec3::Z,
            Self::NegZ => IVec3::NEG_Z,
        }
    }

    pub const fn opposite(self) -> Self {
        match self {
            Self::PosX => Self::NegX,
            Self::NegX => Self::PosX,
            Self::PosY => Self::NegY,
            Self::NegY => Self::PosY,
            Self::PosZ => Self::NegZ,
            Self::NegZ => Self::PosZ,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WorldPos(pub DVec3);

impl WorldPos {
    pub const ZERO: Self = Self(DVec3::ZERO);

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self(DVec3::new(x, y, z))
    }

    pub fn to_voxel_coord(self) -> VoxelCoord {
        VoxelCoord((self.0 / VOXEL_SIZE_METERS).floor().as_ivec3())
    }

    pub fn to_chunk_coord(self) -> ChunkCoord {
        ChunkCoord((self.0 / CHUNK_SIZE_METERS).floor().as_ivec3())
    }

    pub fn to_chunk_local_meters(self, origin: ChunkCoord) -> Vec3 {
        (self.0 - origin.to_world_origin().0).as_vec3()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VoxelCoord(pub IVec3);

impl VoxelCoord {
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    pub fn to_chunk_coord(self) -> ChunkCoord {
        ChunkCoord(IVec3::new(
            self.0.x.div_euclid(CHUNK_SIZE_I32),
            self.0.y.div_euclid(CHUNK_SIZE_I32),
            self.0.z.div_euclid(CHUNK_SIZE_I32),
        ))
    }

    pub fn to_local_coord(self) -> LocalVoxelCoord {
        LocalVoxelCoord {
            x: self.0.x.rem_euclid(CHUNK_SIZE_I32) as u8,
            y: self.0.y.rem_euclid(CHUNK_SIZE_I32) as u8,
            z: self.0.z.rem_euclid(CHUNK_SIZE_I32) as u8,
        }
    }

    pub fn to_chunk_and_local(self) -> (ChunkCoord, LocalVoxelCoord) {
        (self.to_chunk_coord(), self.to_local_coord())
    }

    pub fn from_chunk_and_local(chunk: ChunkCoord, local: LocalVoxelCoord) -> Self {
        let origin = chunk.to_voxel_origin().0;
        Self(origin + IVec3::new(i32::from(local.x), i32::from(local.y), i32::from(local.z)))
    }

    pub fn to_world_min(self) -> WorldPos {
        WorldPos(self.0.as_dvec3() * VOXEL_SIZE_METERS)
    }

    pub fn to_world_center(self) -> WorldPos {
        WorldPos((self.0.as_dvec3() + DVec3::splat(0.5)) * VOXEL_SIZE_METERS)
    }

    pub fn offset(self, face: Face) -> Self {
        Self(self.0 + face.normal())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ChunkCoord(pub IVec3);

impl ChunkCoord {
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    pub const fn to_column(self) -> ColumnCoord {
        ColumnCoord(IVec2::new(self.0.x, self.0.z))
    }

    pub fn to_voxel_origin(self) -> VoxelCoord {
        VoxelCoord(self.0 * CHUNK_SIZE_I32)
    }

    pub fn to_world_origin(self) -> WorldPos {
        WorldPos(self.0.as_dvec3() * CHUNK_SIZE_METERS)
    }

    pub fn offset(self, face: Face) -> Self {
        Self(self.0 + face.normal())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ColumnCoord(pub IVec2);

impl ColumnCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self(IVec2::new(x, z))
    }

    pub const fn with_y(self, y: i32) -> ChunkCoord {
        ChunkCoord(IVec3::new(self.0.x, y, self.0.y))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LocalVoxelCoord {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl LocalVoxelCoord {
    pub const fn new(x: u8, y: u8, z: u8) -> Option<Self> {
        if x < 32 && y < 32 && z < 32 {
            Some(Self { x, y, z })
        } else {
            None
        }
    }

    pub fn new_unchecked(x: u8, y: u8, z: u8) -> Self {
        debug_assert!(x < 32 && y < 32 && z < 32);
        Self { x, y, z }
    }

    pub const fn to_index(self) -> u16 {
        ((self.y as u16) << 10) | ((self.z as u16) << 5) | (self.x as u16)
    }

    pub const fn from_index(index: u16) -> Self {
        debug_assert!(index < CHUNK_VOLUME as u16);
        Self {
            x: (index & 31) as u8,
            z: ((index >> 5) & 31) as u8,
            y: ((index >> 10) & 31) as u8,
        }
    }
}
