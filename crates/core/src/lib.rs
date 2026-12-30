pub mod chunk;
pub mod clipmap;
pub mod collision;
pub mod coords;
pub mod lod;
pub mod voxel;

pub use chunk::{ChiselLayer, Chunk, ChunkStorage, FluidLayer, LightLayer, RoofLayer};
pub use clipmap::{
    CLIPMAP_BASE_SPACING_METERS, CLIPMAP_GRID_CELLS, CLIPMAP_RING_COUNT, CLIPMAP_TEX_SIZE,
    CLIPMAP_WINDOW_MARGIN, ClipmapConfig, ClipmapRectUpdate, ClipmapRingUpdate, ClipmapSample,
};
pub use collision::{
    Aabb, Axis, COLLISION_SKIN_EPSILON, MoveSlideResult, SweepAxisResult, VerticalHit,
    VoxelCollider, move_and_slide, sweep_axis,
};
pub use coords::{
    CHUNK_SIZE, CHUNK_SIZE_I32, CHUNK_SIZE_METERS, CHUNK_SIZE_METERS_F32, CHUNK_SIZE_U32,
    CHUNK_VOLUME, ChunkCoord, ColumnCoord, Face, LocalVoxelCoord, SUBVOXEL_GRID,
    SUBVOXEL_SIZE_METERS, VOXEL_SIZE_METERS, VOXEL_SIZE_METERS_F32, VOXELS_PER_METER, VoxelCoord,
    WorldPos,
};
pub use lod::{
    DEFAULT_FAR_HORIZON_RADIUS_METERS, DEFAULT_LOD0_HYSTERESIS_METERS, DEFAULT_LOD0_RADIUS_METERS,
    DEFAULT_LOD1_HYSTERESIS_METERS, DEFAULT_LOD1_RADIUS_METERS, DEFAULT_LOD2_HYSTERESIS_METERS,
    DEFAULT_LOD2_RADIUS_METERS, LodChunkCoord, LodColumnCoord, LodConfig, LodLevel,
    downsample_2x2x2,
};
pub use voxel::{
    FaceTextureRefs, FaceTextures, LoadedMaterials, MaterialLoadError, RegistryError, RenderKind,
    TextureLayer, VoxelAttribute, VoxelAttributes, VoxelDef, VoxelDefRon, VoxelId, VoxelRegistry,
};
