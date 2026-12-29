use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use serde::Deserialize;

use crate::coords::Face;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VoxelId(pub u16);

impl VoxelId {
    pub const AIR: Self = Self(0);

    pub const fn is_air(self) -> bool {
        self.0 == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize)]
pub enum RenderKind {
    #[default]
    Empty,
    Opaque,
    Cutout,
    Transparent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureLayer(pub u16);

impl TextureLayer {
    pub const FALLBACK: Self = Self(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FaceTextures(pub [TextureLayer; 6]);

impl Default for FaceTextures {
    fn default() -> Self {
        Self([TextureLayer::FALLBACK; 6])
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
pub enum VoxelAttribute {
    Loose,
}

impl VoxelAttribute {
    pub const fn bit(self) -> u64 {
        match self {
            Self::Loose => 1u64 << 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VoxelAttributes(u64);

impl VoxelAttributes {
    pub const EMPTY: Self = Self(0);

    pub const fn from_attribute(attr: VoxelAttribute) -> Self {
        Self(attr.bit())
    }

    pub const fn with(self, attr: VoxelAttribute) -> Self {
        Self(self.0 | attr.bit())
    }

    pub const fn contains(self, attr: VoxelAttribute) -> bool {
        (self.0 & attr.bit()) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn bits(self) -> u64 {
        self.0
    }
}

impl FromIterator<VoxelAttribute> for VoxelAttributes {
    fn from_iter<T: IntoIterator<Item = VoxelAttribute>>(iter: T) -> Self {
        let mut bits = 0u64;
        for attr in iter {
            bits |= attr.bit();
        }
        Self(bits)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelDef {
    pub name: String,
    pub render_kind: RenderKind,
    pub solid: bool,
    pub textures: FaceTextures,
    pub attributes: VoxelAttributes,
}

impl VoxelDef {
    pub const fn has_attribute(&self, attr: VoxelAttribute) -> bool {
        self.attributes.contains(attr)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub enum FaceTextureRefs {
    All(String),
    TopBottomSides {
        top: String,
        bottom: String,
        side: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct VoxelDefRon {
    pub name: String,
    pub render_kind: RenderKind,
    pub solid: bool,
    #[serde(default)]
    pub attributes: Vec<VoxelAttribute>,
    pub textures: FaceTextureRefs,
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

#[derive(Debug)]
pub enum MaterialLoadError {
    Io(std::io::Error),
    Parse(ron::error::SpannedError),
    Registry(RegistryError),
    TextureCapacityExceeded,
}

impl fmt::Display for MaterialLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read material file: {err}"),
            Self::Parse(err) => write!(f, "failed to parse material RON: {err}"),
            Self::Registry(err) => write!(f, "failed to register material: {err}"),
            Self::TextureCapacityExceeded => {
                write!(f, "texture layer count exceeded u16::MAX")
            }
        }
    }
}

impl std::error::Error for MaterialLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Parse(err) => Some(err),
            Self::Registry(err) => Some(err),
            Self::TextureCapacityExceeded => None,
        }
    }
}

impl From<std::io::Error> for MaterialLoadError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ron::error::SpannedError> for MaterialLoadError {
    fn from(err: ron::error::SpannedError) -> Self {
        Self::Parse(err)
    }
}

impl From<RegistryError> for MaterialLoadError {
    fn from(err: RegistryError) -> Self {
        Self::Registry(err)
    }
}

#[derive(Debug, Clone)]
pub struct LoadedMaterials {
    pub registry: VoxelRegistry,
    pub texture_names: Vec<String>,
}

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
            textures: FaceTextures::all(TextureLayer::FALLBACK),
            attributes: VoxelAttributes::EMPTY,
        };
        Self {
            defs: vec![air],
            by_name,
        }
    }

    pub fn load_from_ron_file(
        path: impl AsRef<Path>,
    ) -> Result<LoadedMaterials, MaterialLoadError> {
        let source = std::fs::read_to_string(path)?;
        Self::load_from_ron_str(&source)
    }

    pub fn load_from_ron_str(source: &str) -> Result<LoadedMaterials, MaterialLoadError> {
        let entries: Vec<VoxelDefRon> = ron::from_str(source)?;
        let mut registry = Self::new();
        let mut texture_names = Vec::new();
        let mut texture_layers: HashMap<String, TextureLayer> = HashMap::new();

        for entry in entries {
            let textures = match entry.textures {
                FaceTextureRefs::All(name) => {
                    let layer =
                        intern_texture_layer(&name, &mut texture_names, &mut texture_layers)?;
                    FaceTextures::all(layer)
                }
                FaceTextureRefs::TopBottomSides { top, bottom, side } => {
                    let top_layer =
                        intern_texture_layer(&top, &mut texture_names, &mut texture_layers)?;
                    let bottom_layer =
                        intern_texture_layer(&bottom, &mut texture_names, &mut texture_layers)?;
                    let side_layer =
                        intern_texture_layer(&side, &mut texture_names, &mut texture_layers)?;
                    FaceTextures::top_bottom_sides(top_layer, bottom_layer, side_layer)
                }
            };

            let attributes = entry.attributes.into_iter().collect();
            registry.register(VoxelDef {
                name: entry.name,
                render_kind: entry.render_kind,
                solid: entry.solid,
                textures,
                attributes,
            })?;
        }

        Ok(LoadedMaterials {
            registry,
            texture_names,
        })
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

    pub fn has_attribute(&self, id: VoxelId, attr: VoxelAttribute) -> bool {
        self.get(id).has_attribute(attr)
    }

    pub fn iter(&self) -> impl Iterator<Item = (VoxelId, &VoxelDef)> {
        self.defs
            .iter()
            .enumerate()
            .map(|(idx, def)| (VoxelId(idx as u16), def))
    }
}

fn intern_texture_layer(
    name: &str,
    texture_names: &mut Vec<String>,
    texture_layers: &mut HashMap<String, TextureLayer>,
) -> Result<TextureLayer, MaterialLoadError> {
    if let Some(&layer) = texture_layers.get(name) {
        return Ok(layer);
    }
    let raw_layer = u16::try_from(texture_names.len() + 1)
        .map_err(|_| MaterialLoadError::TextureCapacityExceeded)?;
    let layer = TextureLayer(raw_layer);
    texture_names.push(name.to_owned());
    texture_layers.insert(name.to_owned(), layer);
    Ok(layer)
}
