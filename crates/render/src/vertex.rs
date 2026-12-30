use bytemuck::{Pod, Zeroable};
use markward_core::{ChunkCoord, Face, LocalVoxelCoord, LodChunkCoord, TextureLayer};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedVoxelFace {
    pub word0: u32,
    pub word1: u32,
}

impl PackedVoxelFace {
    pub fn pack(
        local: LocalVoxelCoord,
        face: Face,
        ao_packed: u8,
        diag_flip: bool,
        texture_layer: TextureLayer,
    ) -> Self {
        Self::pack_with_skirt(local, face, ao_packed, diag_flip, false, texture_layer)
    }

    pub fn pack_with_skirt(
        local: LocalVoxelCoord,
        face: Face,
        ao_packed: u8,
        diag_flip: bool,
        skirt: bool,
        texture_layer: TextureLayer,
    ) -> Self {
        debug_assert!(local.x < 32 && local.y < 32 && local.z < 32);
        let word0 = u32::from(local.x)
            | (u32::from(local.y) << 5)
            | (u32::from(local.z) << 10)
            | ((face.index() as u32) << 15)
            | (u32::from(ao_packed) << 18)
            | (u32::from(diag_flip) << 26)
            | (u32::from(skirt) << 27);
        let word1 = u32::from(texture_layer.0);
        Self { word0, word1 }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct ChunkGpuMeta {
    pub chunk_coord: [i32; 3],
    pub lod_level: u32,
}

impl ChunkGpuMeta {
    pub const fn new(coord: LodChunkCoord) -> Self {
        Self {
            chunk_coord: coord.to_lod0_origin().0.to_array(),
            lod_level: coord.level.as_u8() as u32,
        }
    }

    pub const fn from_lod0(coord: ChunkCoord) -> Self {
        Self::new(LodChunkCoord::from_lod0(coord))
    }
}
