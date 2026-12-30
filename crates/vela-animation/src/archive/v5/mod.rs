//! Little-endian VANIM v5. Offsets are file-relative even for range errors.
pub mod container;
pub mod wire;
pub use container::*;
pub use wire::*;
pub type Id = [u8; 32];
pub type Tag = [u8; 4];
pub type Result<T> = std::result::Result<T, Error>;
pub const MAGIC: &[u8; 8] = b"VANIM\0\x05\0";
pub const HEADER: usize = 96;
pub const ENTRY: usize = 32;
pub const RIG: Tag = *b"RIG0";
pub const SKIN: Tag = *b"SKIN";
pub const MESH: Tag = *b"MESH";
pub const CLIP: Tag = *b"CLIP";
pub const BLOCK: Tag = *b"BLK0";
pub const RAW: Tag = *b"RAW0";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub tag: Tag,
    pub owner: u32,
    pub id: u32,
}
impl Key {
    pub const fn new(tag: Tag, owner: u32, id: u32) -> Self {
        Self { tag, owner, id }
    }
    pub const fn clip(id: u32) -> Self {
        Self::new(CLIP, id, id)
    }
    pub const fn at(self, offset: u64) -> Location {
        Location { key: self, offset }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Location {
    pub key: Key,
    pub offset: u64,
}
impl Location {
    pub fn plus(self, n: usize) -> Self {
        Self {
            offset: self.offset.saturating_add(n as u64),
            ..self
        }
    }
    pub fn error(self, field: &'static str) -> Error {
        Error {
            at: self,
            field,
            shortage: None,
        }
    }
    pub fn ensure(self, valid: bool, field: &'static str) -> Result<()> {
        if valid {
            Ok(())
        } else {
            Err(self.error(field))
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub at: Location,
    pub field: &'static str,
    /// Requested and remaining bytes for a memory budget failure.
    pub shortage: Option<(usize, usize)>,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let k = self.at.key;
        write!(
            f,
            "VANIM {} owner {} id {} at byte {}: {}",
            String::from_utf8_lossy(&k.tag),
            k.owner,
            k.id,
            self.at.offset,
            self.field
        )?;
        if let Some((need, left)) = self.shortage {
            write!(f, " ({need} bytes required, {left} available)")?;
        }
        Ok(())
    }
}
impl std::error::Error for Error {}

/// Local resource policy. Format maxima still apply when the policy is raised.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub file: u64,
    pub sections: usize,
    pub section: usize,
    pub page: usize,
    pub memory: usize,
    pub strings: usize,
}
impl Default for Limits {
    fn default() -> Self {
        let mib = 1 << 20;
        let web = cfg!(target_arch = "wasm32");
        Self {
            file: 64 << 30,
            sections: 65536,
            section: if web { 64 * mib } else { 256 * mib },
            page: if web { 8 * mib } else { 16 * mib },
            memory: if web { 128 * mib } else { 512 * mib },
            strings: 8 * mib,
        }
    }
}
impl Limits {
    pub fn section_limit(self, tag: Tag) -> usize {
        if tag == BLOCK {
            self.page.min(16 << 20)
        } else {
            self.section.min(256 << 20)
        }
        .min(self.memory)
    }
}
#[derive(Debug)]
pub struct Budget {
    pub limits: Limits,
    pub remaining: usize,
    pub strings: usize,
}
impl Budget {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            remaining: limits.memory,
            strings: limits.strings.min(8 << 20),
        }
    }
    pub fn charge(&mut self, bytes: usize, at: Location) -> Result<()> {
        self.remaining = self.remaining.checked_sub(bytes).ok_or(Error {
            shortage: Some((bytes, self.remaining)),
            ..at.error("memory limit")
        })?;
        Ok(())
    }
    pub fn vector<T>(&mut self, n: usize, at: Location) -> Result<Vec<T>> {
        self.charge(
            n.checked_mul(size_of::<T>())
                .ok_or(at.error("allocation overflow"))?,
            at,
        )?;
        let mut v = Vec::with_capacity(0);
        v.try_reserve_exact(n).map_err(|_| at.error("allocation"))?;
        Ok(v)
    }
}
pub fn rig_digest(bytes: &[u8]) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(b"VANIM5-RIG").update(bytes);
    *h.finalize().as_bytes()
}

pub mod rig;
pub use rig::*;

pub mod clip;
pub use clip::*;

pub mod block;
pub use block::*;

pub mod pack;
pub use pack::*;

pub mod raw;
pub use raw::*;

pub mod read;
pub use read::*;
pub mod lod;

#[cfg(feature = "streaming")]
pub mod stream;
