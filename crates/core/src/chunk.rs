use crate::coords::{CHUNK_VOLUME, LocalVoxelCoord};
use crate::voxel::VoxelId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkStorage {
    Uniform(VoxelId),
    Paletted {
        palette: Vec<VoxelId>,
        bits_per_voxel: u8,
        data: Vec<u64>,
    },
    Direct(Box<[VoxelId; CHUNK_VOLUME]>),
}

impl Default for ChunkStorage {
    fn default() -> Self {
        Self::empty()
    }
}

impl ChunkStorage {
    pub const fn empty() -> Self {
        Self::Uniform(VoxelId::AIR)
    }

    pub const fn new_uniform(id: VoxelId) -> Self {
        Self::Uniform(id)
    }

    pub fn from_voxels(voxels: &[VoxelId]) -> Self {
        assert_eq!(
            voxels.len(),
            CHUNK_VOLUME,
            "voxel slice length must equal CHUNK_VOLUME"
        );
        let mut last_id = voxels[0];
        let mut palette = vec![last_id];
        for &v in &voxels[1..] {
            if v == last_id {
                continue;
            }
            last_id = v;
            if !palette.contains(&v) {
                if palette.len() >= 256 {
                    let direct: Box<[VoxelId; CHUNK_VOLUME]> = voxels
                        .to_vec()
                        .into_boxed_slice()
                        .try_into()
                        .expect("voxel slice length equals CHUNK_VOLUME");
                    return Self::Direct(direct);
                }
                palette.push(v);
            }
        }

        if palette.len() == 1 {
            return Self::Uniform(palette[0]);
        }

        let bits = bits_for_palette_len(palette.len());
        let mut data = alloc_packed(bits);
        let mut last_pack_id = palette[0];
        let mut last_pidx = 0usize;
        for (cell_idx, &v) in voxels.iter().enumerate() {
            if v != last_pack_id {
                last_pack_id = v;
                last_pidx = palette
                    .iter()
                    .position(|&p| p == v)
                    .expect("voxel present in palette");
            }
            write_packed(&mut data, bits, cell_idx, last_pidx);
        }

        Self::Paletted {
            palette,
            bits_per_voxel: bits,
            data,
        }
    }

    pub const fn is_uniform(&self) -> bool {
        matches!(self, Self::Uniform(_))
    }

    pub fn fill(&mut self, id: VoxelId) {
        *self = Self::Uniform(id);
    }

    pub fn get(&self, local: LocalVoxelCoord) -> VoxelId {
        self.get_index(usize::from(local.to_index()))
    }

    pub fn get_index(&self, idx: usize) -> VoxelId {
        match self {
            Self::Uniform(id) => *id,
            Self::Paletted {
                palette,
                bits_per_voxel,
                data,
            } => {
                let palette_idx = read_packed(data, *bits_per_voxel, idx);
                palette[palette_idx]
            }
            Self::Direct(voxels) => voxels[idx],
        }
    }

    pub fn set(&mut self, local: LocalVoxelCoord, id: VoxelId) {
        self.set_index(usize::from(local.to_index()), id);
    }

    pub fn set_index(&mut self, idx: usize, id: VoxelId) {
        match self {
            Self::Uniform(current) => {
                if *current == id {
                    return;
                }
                let palette = vec![*current, id];
                let mut data = alloc_packed(1);
                write_packed(&mut data, 1, idx, 1);
                *self = Self::Paletted {
                    palette,
                    bits_per_voxel: 1,
                    data,
                };
            }
            Self::Paletted {
                palette,
                bits_per_voxel,
                data,
            } => {
                if let Some(palette_idx) = palette.iter().position(|&entry| entry == id) {
                    write_packed(data, *bits_per_voxel, idx, palette_idx);
                    return;
                }
                let new_palette_idx = palette.len();
                if new_palette_idx >= 256 {
                    let mut direct = alloc_direct(VoxelId::AIR);
                    for (cell_idx, slot) in direct.iter_mut().enumerate() {
                        *slot = palette[read_packed(data, *bits_per_voxel, cell_idx)];
                    }
                    direct[idx] = id;
                    *self = Self::Direct(direct);
                    return;
                }
                palette.push(id);
                let required_bits = bits_for_palette_len(palette.len());
                if required_bits > *bits_per_voxel {
                    *data = repack_bits(data, *bits_per_voxel, required_bits);
                    *bits_per_voxel = required_bits;
                }
                write_packed(data, *bits_per_voxel, idx, new_palette_idx);
            }
            Self::Direct(voxels) => {
                voxels[idx] = id;
            }
        }
    }

    pub fn compact(&mut self) {
        match self {
            Self::Uniform(_) => {}
            Self::Paletted {
                palette,
                bits_per_voxel,
                data,
            } => {
                let mut used = vec![false; palette.len()];
                for cell_idx in 0..CHUNK_VOLUME {
                    used[read_packed(data, *bits_per_voxel, cell_idx)] = true;
                }
                let mut remap = vec![0usize; palette.len()];
                let mut new_palette = Vec::new();
                for (old_idx, &is_used) in used.iter().enumerate() {
                    if is_used {
                        remap[old_idx] = new_palette.len();
                        new_palette.push(palette[old_idx]);
                    }
                }
                if new_palette.len() <= 1 {
                    let single = new_palette.first().copied().unwrap_or(VoxelId::AIR);
                    *self = Self::Uniform(single);
                    return;
                }
                let new_bits = bits_for_palette_len(new_palette.len());
                if new_bits == *bits_per_voxel && new_palette.len() == palette.len() {
                    return;
                }
                let mut new_data = alloc_packed(new_bits);
                for cell_idx in 0..CHUNK_VOLUME {
                    let old_p = read_packed(data, *bits_per_voxel, cell_idx);
                    write_packed(&mut new_data, new_bits, cell_idx, remap[old_p]);
                }
                *palette = new_palette;
                *bits_per_voxel = new_bits;
                *data = new_data;
            }
            Self::Direct(voxels) => {
                let first = voxels[0];
                if voxels.iter().all(|&v| v == first) {
                    *self = Self::Uniform(first);
                    return;
                }
                let mut palette: Vec<VoxelId> = Vec::new();
                let mut remap = vec![0usize; usize::from(u16::MAX) + 1];
                let mut seen = vec![false; usize::from(u16::MAX) + 1];
                for &v in voxels.iter() {
                    let raw = usize::from(v.0);
                    if !seen[raw] {
                        if palette.len() >= 256 {
                            return;
                        }
                        seen[raw] = true;
                        remap[raw] = palette.len();
                        palette.push(v);
                    }
                }
                let bits = bits_for_palette_len(palette.len());
                let mut data = alloc_packed(bits);
                for (cell_idx, &v) in voxels.iter().enumerate() {
                    write_packed(&mut data, bits, cell_idx, remap[usize::from(v.0)]);
                }
                *self = Self::Paletted {
                    palette,
                    bits_per_voxel: bits,
                    data,
                };
            }
        }
    }
}

const fn bits_for_palette_len(len: usize) -> u8 {
    if len <= 2 {
        1
    } else if len <= 4 {
        2
    } else if len <= 16 {
        4
    } else {
        8
    }
}

fn alloc_packed(bits_per_voxel: u8) -> Vec<u64> {
    let total_bits = CHUNK_VOLUME * usize::from(bits_per_voxel);
    vec![0u64; total_bits / 64]
}

fn read_packed(data: &[u64], bits_per_voxel: u8, idx: usize) -> usize {
    let bits = usize::from(bits_per_voxel);
    let per_word = 64 / bits;
    let word_idx = idx / per_word;
    let bit_offset = (idx % per_word) * bits;
    let mask = (1u64 << bits) - 1;
    ((data[word_idx] >> bit_offset) & mask) as usize
}

fn write_packed(data: &mut [u64], bits_per_voxel: u8, idx: usize, value: usize) {
    let bits = usize::from(bits_per_voxel);
    let per_word = 64 / bits;
    let word_idx = idx / per_word;
    let bit_offset = (idx % per_word) * bits;
    let mask = (1u64 << bits) - 1;
    data[word_idx] =
        (data[word_idx] & !(mask << bit_offset)) | (((value as u64) & mask) << bit_offset);
}

fn repack_bits(old_data: &[u64], old_bits: u8, new_bits: u8) -> Vec<u64> {
    let mut new_data = alloc_packed(new_bits);
    for cell_idx in 0..CHUNK_VOLUME {
        let val = read_packed(old_data, old_bits, cell_idx);
        write_packed(&mut new_data, new_bits, cell_idx, val);
    }
    new_data
}

fn alloc_direct(fill: VoxelId) -> Box<[VoxelId; CHUNK_VOLUME]> {
    vec![fill; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("vec length equals CHUNK_VOLUME")
}

const FLUID_WORDS: usize = CHUNK_VOLUME / 64;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChiselLayer;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoofLayer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FluidLayer {
    occupied: [u64; FLUID_WORDS],
}

impl Default for FluidLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl FluidLayer {
    pub const fn new() -> Self {
        Self {
            occupied: [0u64; FLUID_WORDS],
        }
    }

    pub fn get(&self, local: LocalVoxelCoord) -> bool {
        self.get_index(usize::from(local.to_index()))
    }

    pub fn get_index(&self, idx: usize) -> bool {
        let word = idx / 64;
        let bit = idx % 64;
        ((self.occupied[word] >> bit) & 1) != 0
    }

    pub fn set(&mut self, local: LocalVoxelCoord, filled: bool) {
        self.set_index(usize::from(local.to_index()), filled);
    }

    pub fn set_index(&mut self, idx: usize, filled: bool) {
        let word = idx / 64;
        let bit = idx % 64;
        if filled {
            self.occupied[word] |= 1u64 << bit;
        } else {
            self.occupied[word] &= !(1u64 << bit);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.occupied.iter().all(|&w| w == 0)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LightLayer;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Chunk {
    pub voxels: ChunkStorage,
    pub chisel_overrides: Option<Box<ChiselLayer>>,
    pub roofs: Option<Box<RoofLayer>>,
    pub fluids: Option<Box<FluidLayer>>,
    pub light: Option<Box<LightLayer>>,
}

impl Chunk {
    pub const fn new_empty() -> Self {
        Self {
            voxels: ChunkStorage::empty(),
            chisel_overrides: None,
            roofs: None,
            fluids: None,
            light: None,
        }
    }

    pub const fn new_uniform(id: VoxelId) -> Self {
        Self {
            voxels: ChunkStorage::new_uniform(id),
            chisel_overrides: None,
            roofs: None,
            fluids: None,
            light: None,
        }
    }

    pub fn from_voxels(voxels: &[VoxelId]) -> Self {
        Self {
            voxels: ChunkStorage::from_voxels(voxels),
            chisel_overrides: None,
            roofs: None,
            fluids: None,
            light: None,
        }
    }

    pub fn get_voxel(&self, local: LocalVoxelCoord) -> VoxelId {
        self.voxels.get(local)
    }

    pub fn set_voxel(&mut self, local: LocalVoxelCoord, id: VoxelId) {
        self.voxels.set(local, id);
    }

    pub fn has_fluid(&self, local: LocalVoxelCoord) -> bool {
        self.fluids.as_ref().is_some_and(|layer| layer.get(local))
    }

    pub fn compact(&mut self) {
        self.voxels.compact();
    }
}
