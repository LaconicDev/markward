use std::collections::HashMap;
use std::fmt;

use crate::coords::Face;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VoxelId(pub u16);

impl VoxelId {
    pub const AIR: Self = Self(0);

    pub const fn is_air(self) -> bool {
        self.0 == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderKind {
    #[default]
    Empty,
    Opaque,
    Cutout,
    Transparent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureLayer(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FaceTextures(pub [TextureLayer; 6]);

impl FaceTextures {
    pub const fn all(layer: TextureLayer) -> Self {
        Self([layer; 6])
    }

    pub const fn top_bottom_sides(
        top: TextureLayer,
        bottom: TextureLayer,
        side: TextureLayer,
    ) -> Self {
        Self([side, side, top, bottom, side, side])
    }

    pub const fn for_face(self, face: Face) -> TextureLayer {
        self.0[face.index()]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelDef {
    pub name: String,
    pub render_kind: RenderKind,
    pub solid: bool,
    pub textures: FaceTextures,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    DuplicateName(String),
    CapacityExceeded,
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(f, "duplicate voxel name: {name}"),
            Self::CapacityExceeded => write!(f, "voxel registry capacity exceeded u16::MAX"),
        }
    }
}

impl std::error::Error for RegistryError {}

#[derive(Debug, Clone)]
pub struct VoxelRegistry {
    defs: Vec<VoxelDef>,
    by_name: HashMap<String, VoxelId>,
}

impl Default for VoxelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelRegistry {
    pub fn new() -> Self {
        let mut by_name = HashMap::new();
        by_name.insert("air".to_owned(), VoxelId::AIR);
        let air = VoxelDef {
            name: "air".to_owned(),
            render_kind: RenderKind::Empty,
            solid: false,
            textures: FaceTextures::all(TextureLayer(0)),
        };
        Self {
            defs: vec![air],
            by_name,
        }
    }

    pub fn register(&mut self, def: VoxelDef) -> Result<VoxelId, RegistryError> {
        if self.by_name.contains_key(&def.name) {
            return Err(RegistryError::DuplicateName(def.name));
        }
        let Ok(raw_id) = u16::try_from(self.defs.len()) else {
            return Err(RegistryError::CapacityExceeded);
        };
        let id = VoxelId(raw_id);
        self.by_name.insert(def.name.clone(), id);
        self.defs.push(def);
        Ok(id)
    }

    pub fn get(&self, id: VoxelId) -> &VoxelDef {
        &self.defs[usize::from(id.0)]
    }

    pub fn try_get(&self, id: VoxelId) -> Option<&VoxelDef> {
        self.defs.get(usize::from(id.0))
    }

    pub fn id_by_name(&self, name: &str) -> Option<VoxelId> {
        self.by_name.get(name).copied()
    }

    pub fn len(&self) -> usize {
        self.defs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    pub fn is_solid(&self, id: VoxelId) -> bool {
        self.get(id).solid
    }

    pub fn render_kind(&self, id: VoxelId) -> RenderKind {
        self.get(id).render_kind
    }
}
