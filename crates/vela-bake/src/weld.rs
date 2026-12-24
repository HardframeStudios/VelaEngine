//! Keep only the vertices a primitive draws, and each of them once.
//!
//! glTF primitives may index a small part of a shared vertex buffer, or repeat
//! a vertex for every corner. Both only cost memory, culling and vertex work.
//! Kept vertices stay in source order and triangles are never reordered, so a
//! primitive without spare vertices passes through unchanged.
use anyhow::{Result, ensure};
use bytemuck::NoUninit;

/// Drop the vertices no index refers to. Returns the source of every kept
/// vertex, or `None` when all are used. Indices must be below `vertices`.
pub fn compact(indices: &mut [u32], vertices: usize) -> Option<Vec<u32>> {
    renumber(indices, vertices, |_| None)
}

/// Renumber the used vertices in source order. `twin` may name an earlier used
/// vertex that replaces the given one.
pub fn renumber(
    indices: &mut [u32],
    vertices: usize,
    mut twin: impl FnMut(u32) -> Option<u32>,
) -> Option<Vec<u32>> {
    const UNUSED: u32 = u32::MAX;
    let mut remap = vec![UNUSED; vertices];
    for &i in indices.iter() {
        remap[i as usize] = 0;
    }
    let mut next = 0;
    for v in 0..vertices {
        if remap[v] == UNUSED {
            continue;
        }
        remap[v] = if let Some(first) = twin(v as u32) {
            remap[first as usize]
        } else {
            next += 1;
            next - 1
        };
    }
    if next as usize == vertices {
        return None;
    }
    for i in indices {
        *i = remap[*i as usize];
    }
    // New numbers count up in source order, and a twin repeats a lower one. The
    // list of kept vertices never overtakes the numbers it is read from.
    let mut end = 0;
    for v in 0..vertices {
        if remap[v] as usize == end {
            remap[end] = v as u32;
            end += 1;
        }
    }
    remap.truncate(end);
    Some(remap)
}

/// Keep the elements `kept`, in place. They ascend, so none is overwritten
/// before it has moved. An absent stream stays empty.
pub fn gather<T: Copy>(stream: &mut Vec<T>, kept: &[u32]) {
    if stream.is_empty() {
        return;
    }
    for (to, &from) in kept.iter().enumerate() {
        stream[to] = stream[from as usize];
    }
    stream.truncate(kept.len());
}

/// Lossless vertex weld: vertices merge when the bits of every added stream are
/// equal, so `-0.0` and `0.0` stay apart and equal NaN payloads do not. Add
/// every stream the output stores; the weld cannot see a missing one.
pub struct Weld<'a> {
    pub hashes: Vec<u32>,
    /// Vertices whose hash repeated at [`Weld::narrow`]; all when `None`.
    pub candidates: Option<Vec<u32>>,
    /// Whether two vertices have the same bits, for each stream.
    pub equal: Vec<Box<dyn Fn(usize, usize) -> bool + 'a>>,
}

impl<'a> Weld<'a> {
    pub fn new(vertices: usize) -> Self {
        Self {
            hashes: vec![0; vertices],
            candidates: None,
            equal: Vec::with_capacity(8),
        }
    }

    /// Add one element per vertex to the identity.
    pub fn stream<T: NoUninit>(self, data: &'a [T]) -> Result<Self> {
        self.stream_by(data, |v| *v)
    }

    /// Add elements that are not plain data through a plain copy of all their bits.
    pub fn stream_by<T, K: NoUninit>(
        mut self,
        data: &'a [T],
        key: impl Fn(&T) -> K + 'a,
    ) -> Result<Self> {
        ensure!(
            data.len() == self.hashes.len(),
            "weld stream length mismatch"
        );
        let add = |hash: &mut u32, row: &T| {
            let key = key(row);
            let (words, tail) = bytemuck::bytes_of(&key).as_chunks::<8>();
            for &word in words {
                *hash = mix(*hash, u64::from_ne_bytes(word));
            }
            if !tail.is_empty() {
                let mut word = [0; 8];
                word[..tail.len()].copy_from_slice(tail);
                *hash = mix(*hash, u64::from_ne_bytes(word));
            }
        };
        if let Some(candidates) = &self.candidates {
            for &v in candidates {
                add(&mut self.hashes[v as usize], &data[v as usize]);
            }
        } else {
            for (hash, row) in self.hashes.iter_mut().zip(data) {
                add(hash, row);
            }
        }
        self.equal.push(Box::new(move |a, b| {
            bytemuck::bytes_of(&key(&data[a])) == bytemuck::bytes_of(&key(&data[b]))
        }));
        Ok(self)
    }

    /// Hash the streams added from here on only for vertices that still share a
    /// hash with another one. Worth its pass over the vertices before many
    /// more streams, such as morph targets. The result does not change.
    pub fn narrow(mut self) -> Self {
        let mut repeated = vec![false; self.hashes.len()];
        let mut table = Table::new(self.hashes.len());
        for (v, &hash) in (0..).zip(&self.hashes) {
            if let Some(first) = table.insert(v, hash, |first| self.hashes[first as usize] == hash)
            {
                repeated[first as usize] = true;
                repeated[v as usize] = true;
            }
        }
        let candidates = (0..).zip(repeated).filter(|&(_, r)| r).map(|(v, _)| v);
        self.candidates = Some(candidates.collect());
        self
    }

    pub fn same(&self, a: u32, b: u32) -> bool {
        self.equal.iter().all(|equal| equal(a as usize, b as usize))
    }

    /// Merge equal vertices and drop unused ones, as [`compact`] does.
    pub fn run(self, indices: &mut [u32]) -> Option<Vec<u32>> {
        let mut table = Table::new(self.hashes.len().min(indices.len()));
        renumber(indices, self.hashes.len(), |v| {
            let hash = self.hashes[v as usize];
            if let Some(&ahead) = self.hashes.get(v as usize + PREFETCH_DISTANCE) {
                table.prefetch(ahead);
            }
            table.insert(v, hash, |first| {
                self.hashes[first as usize] == hash && self.same(first, v)
            })
        })
    }
}

/// How many vertices ahead of its probe a slot is requested.
pub const PREFETCH_DISTANCE: usize = 16;

/// Open addressing over vertex numbers, at most three quarters full.
pub struct Table {
    /// Vertex + 1. Zero is empty, so the allocator can hand out zero pages.
    pub slots: Vec<u32>,
}

impl Table {
    pub fn new(vertices: usize) -> Self {
        Self {
            slots: vec![0; (vertices + vertices / 3 + 1).next_power_of_two()],
        }
    }

    /// Start loading the slot of `hash`. The table of a large mesh does not fit
    /// the cache, and a probe that waits for memory also stalls its branches.
    pub fn prefetch(&self, hash: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let at = hash as usize & (self.slots.len() - 1);
            // SAFETY: SSE is part of x86_64, and a prefetch reads nothing the
            // program can observe. The address is inside `slots`, whose length
            // is a power of two.
            unsafe { _mm_prefetch::<_MM_HINT_T0>((&raw const self.slots[at]).cast()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    /// Find an earlier vertex accepted by `same`, or remember this one.
    pub fn insert(&mut self, v: u32, hash: u32, same: impl Fn(u32) -> bool) -> Option<u32> {
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        loop {
            let Some(first) = self.slots[at].checked_sub(1) else {
                self.slots[at] = v + 1;
                return None;
            };
            if same(first) {
                return Some(first);
            }
            at = (at + 1) & mask;
        }
    }
}

/// Folded 64 x 64 -> 128 bit multiply: every input bit reaches the result.
pub fn mix(hash: u32, word: u64) -> u32 {
    let seed = (u64::from(hash) << 32 | u64::from(hash)) ^ 0x9E37_79B9_7F4A_7C15;
    let wide = u128::from(seed ^ word) * 0xA076_1D64_78BD_642F;
    let folded = wide as u64 ^ (wide >> 64) as u64;
    // The rotation keeps a zero product from forgetting the earlier words.
    hash.rotate_left(11) ^ folded as u32 ^ (folded >> 32) as u32
}
