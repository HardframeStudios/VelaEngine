//! Per-meshlet triangle order for vertex reuse.
//!
//! The spatial meshlet partition (`select_nth_unstable_by`) leaves the
//! triangles of a leaf in arbitrary order. That order is also the base index
//! buffer of a virtualized mesh, so whole-mesh prepass and shadow draws lose
//! most vertex reuse. [`TriOrder::grow`] restores it by growing one connected
//! front per leaf, the order the adjacency meshlet builder used to emit. On
//! Apple M3 this beat Tipsify at every modelled FIFO size (6..64 entries).
//! The scratch is fixed-size: no heap allocation per meshlet. Cluster
//! membership and bounds are untouched.

use crate::clusters::MAX_GPU_CLUSTER_TRIANGLES;

/// Triangles reordered per call. Larger inputs are truncated to this.
pub const TRI_ORDER_MAX_TRIS: usize = MAX_GPU_CLUSTER_TRIANGLES;
/// Distinct vertices a leaf can reference (three per triangle).
pub const TRI_ORDER_MAX_VERTS: usize = TRI_ORDER_MAX_TRIS * 3;
/// Open-addressing slots for the global-to-local vertex map (power of two).
pub const TRI_ORDER_SLOTS: usize = 1024;

/// Reusable triangle-order workspace. Keep one per worker (about 10 KiB).
pub struct TriOrder {
    /// Local vertex IDs of each input triangle.
    pub local: [[u16; 3]; TRI_ORDER_MAX_TRIS],
    /// Triangles per local vertex.
    pub degree: [u16; TRI_ORDER_MAX_VERTS],
    /// CSR offsets of the vertex-to-triangle adjacency.
    pub offsets: [u16; TRI_ORDER_MAX_VERTS + 1],
    /// CSR fill cursor while building [`Self::adjacency`].
    pub cursor: [u16; TRI_ORDER_MAX_VERTS],
    /// Triangle IDs around each vertex.
    pub adjacency: [u8; TRI_ORDER_MAX_VERTS],
    /// Whether each local vertex has been emitted.
    pub seen: [bool; TRI_ORDER_MAX_VERTS],
    /// Whether each triangle has been emitted.
    pub emitted: [bool; TRI_ORDER_MAX_TRIS],
    /// Emitted corners per triangle.
    pub score: [u8; TRI_ORDER_MAX_TRIS],
    /// LIFO candidate stacks indexed by score (index 0 stays unused).
    pub buckets: [[u8; TRI_ORDER_MAX_TRIS]; 4],
    /// Length of each stack in [`Self::buckets`].
    pub bucket_len: [usize; 4],
    /// Output permutation: position `i` holds the input triangle to emit `i`-th.
    pub order: [u8; TRI_ORDER_MAX_TRIS],
    /// Global vertex IDs stored in each hash slot.
    pub slot_key: [u32; TRI_ORDER_SLOTS],
    /// Local vertex ID stored in each hash slot.
    pub slot_local: [u16; TRI_ORDER_SLOTS],
    /// A slot is occupied for the current call iff it holds [`Self::generation`].
    pub slot_generation: [u32; TRI_ORDER_SLOTS],
    /// Generation of the current call; avoids clearing the map per meshlet.
    pub generation: u32,
}

impl Default for TriOrder {
    fn default() -> Self {
        Self {
            local: [[0; 3]; TRI_ORDER_MAX_TRIS],
            degree: [0; TRI_ORDER_MAX_VERTS],
            offsets: [0; TRI_ORDER_MAX_VERTS + 1],
            cursor: [0; TRI_ORDER_MAX_VERTS],
            adjacency: [0; TRI_ORDER_MAX_VERTS],
            seen: [false; TRI_ORDER_MAX_VERTS],
            emitted: [false; TRI_ORDER_MAX_TRIS],
            score: [0; TRI_ORDER_MAX_TRIS],
            buckets: [[0; TRI_ORDER_MAX_TRIS]; 4],
            bucket_len: [0; 4],
            order: [0; TRI_ORDER_MAX_TRIS],
            slot_key: [0; TRI_ORDER_SLOTS],
            slot_local: [0; TRI_ORDER_SLOTS],
            slot_generation: [0; TRI_ORDER_SLOTS],
            generation: 0,
        }
    }
}

impl TriOrder {
    /// Map each corner of `tris` to a dense local vertex ID and return the
    /// number of triangles and distinct vertices.
    pub fn localize(&mut self, tris: impl IntoIterator<Item = [u32; 3]>) -> (usize, usize) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slot_generation.fill(0);
            self.generation = 1;
        }
        let mask = TRI_ORDER_SLOTS - 1;
        let mut tri_count = 0;
        let mut vert_count = 0u16;
        for (dst, tri) in self.local.iter_mut().zip(tris) {
            for (corner, id) in dst.iter_mut().zip(tri) {
                let mut h = (id.wrapping_mul(0x9E37_79B9) >> 22) as usize & mask;
                while self.slot_generation[h] == self.generation && self.slot_key[h] != id {
                    h = (h + 1) & mask;
                }
                if self.slot_generation[h] != self.generation {
                    self.slot_generation[h] = self.generation;
                    self.slot_key[h] = id;
                    self.slot_local[h] = vert_count;
                    vert_count += 1;
                }
                *corner = self.slot_local[h];
            }
            tri_count += 1;
        }
        (tri_count, usize::from(vert_count))
    }

    /// Count, prefix-sum and fill the vertex-to-triangle CSR for `n` triangles.
    pub fn build_adjacency(&mut self, n: usize, nv: usize) {
        self.degree[..nv].fill(0);
        for v in self.local[..n].iter().flatten() {
            self.degree[usize::from(*v)] += 1;
        }
        self.offsets[0] = 0;
        for v in 0..nv {
            self.offsets[v + 1] = self.offsets[v] + self.degree[v];
        }
        self.cursor[..nv].copy_from_slice(&self.offsets[..nv]);
        for (t, tri) in self.local[..n].iter().enumerate() {
            for v in tri.map(usize::from) {
                self.adjacency[usize::from(self.cursor[v])] = t as u8;
                self.cursor[v] += 1;
            }
        }
    }

    /// Reorder up to [`TRI_ORDER_MAX_TRIS`] triangles by growing one connected
    /// front: always emit the newest triangle with the most emitted corners
    /// (3, then 2, then 1), and reseed in input order when the front closes.
    /// Returns the permutation of input positions.
    pub fn grow(&mut self, tris: impl IntoIterator<Item = [u32; 3]>) -> &[u8] {
        let (n, nv) = self.localize(tris);
        self.build_adjacency(n, nv);
        self.seen[..nv].fill(false);
        self.score[..n].fill(0);
        self.emitted[..n].fill(false);
        self.bucket_len = [0; 4];
        let mut emitted = 0;
        let mut scan = 0;
        while emitted < n {
            let next = (1..4).rev().find_map(|b| self.pop_bucket(b)).or_else(|| {
                let seed = (scan..n).find(|&t| !self.emitted[t])?;
                scan = seed + 1;
                Some(seed)
            });
            let Some(t) = next else { break };
            self.emitted[t] = true;
            self.order[emitted] = t as u8;
            emitted += 1;
            for v in self.local[t].map(usize::from) {
                if !std::mem::replace(&mut self.seen[v], true) {
                    self.raise_neighbours(v);
                }
            }
        }
        &self.order[..emitted]
    }

    /// Credit every pending triangle around a newly emitted vertex and push it
    /// onto the stack for its new score.
    pub fn raise_neighbours(&mut self, v: usize) {
        let around = usize::from(self.offsets[v])..usize::from(self.offsets[v + 1]);
        for &nb in &self.adjacency[around] {
            let nb = usize::from(nb);
            if self.emitted[nb] {
                continue;
            }
            self.score[nb] += 1;
            let b = usize::from(self.score[nb]);
            self.buckets[b][self.bucket_len[b]] = nb as u8;
            self.bucket_len[b] += 1;
        }
    }

    /// Pop the newest pending triangle with exactly `b` emitted corners.
    pub fn pop_bucket(&mut self, b: usize) -> Option<usize> {
        while let Some(top) = self.bucket_len[b].checked_sub(1) {
            self.bucket_len[b] = top;
            let t = usize::from(self.buckets[b][top]);
            if !self.emitted[t] && usize::from(self.score[t]) == b {
                return Some(t);
            }
        }
        None
    }
}
