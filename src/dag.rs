//! Stage 3 offline watertight cluster DAG builder: parallel 30-bit Morton radix sort,
//! adjacency-aware meshlet construction (`<= 128` tris, `<= 256` verts), 21-bit dyadic
//! crack-free cluster quantization (`12 B/vert`), coarse-to-fine `G <= 16` hierarchy with
//! bounded terminal pages, and spatial 32-group Morton macro-BVH tiles.

use crate::{
    clusters::MAX_GPU_CLUSTER_TRIANGLES,
    geometry::{Bounds, Vertex},
    simd::{
        self, BoundingSphere, compute_packed_normal_cone, compute_sphere_epos14,
        oct_decode_snorm16x2, oct_encode_snorm16x2,
    },
};
use glam::Vec3;

#[path = "dag_meshlets.rs"]
pub mod meshlets;
pub use meshlets::*;
#[path = "dag_simplify.rs"]
pub mod simplify;
pub use simplify::*;
#[path = "dag_tiles.rs"]
pub mod tiles;
pub use tiles::*;
#[path = "dag_tri_order.rs"]
pub mod tri_order;
pub use tri_order::*;

/// The fixed parent list bounds the number of clusters a group may emit.
pub const DAG_GROUP_SIZE: usize = 16;
/// Maximum unique vertices per meshlet (`<= 256 < 512 = 2^9`).
pub const MAX_CLUSTER_VERTICES: usize = 256;
/// Sentinel indicating no generating/parent group (leaf or root boundary).
pub const INVALID_GROUP: u32 = u32::MAX;
/// Bit 31 set on `GpuClusterMeta::vert_offset` marks 12-byte dyadic-quantized vertices.
pub const QUANTIZED_VERT_FLAG: u32 = 0x8000_0000;
/// Bit 30 alone marks six inline f32 words (position followed by normal).
/// Both bits mean dyadic vertices with UNORM16 UVs. Neither bit is set for
/// flat meshlets, whose words index the shared base vertex buffer.
pub const FULL_VERT_FLAG: u32 = 0x4000_0000;
/// Bit 31 set on `group_residency[gid]` marks a resident group (`bits 1..30 = cluster_offset`).
pub const RESIDENT_GROUP_FLAG: u32 = 0x8000_0000;

/// Builder parameters for [`crate::geometry::Geometry::virtualized_with`].
#[derive(Clone, Copy, Debug)]
pub struct DagBuildConfig {
    pub max_triangles: u32,
    pub max_vertices: u32,
    /// Upper bound. Keep LOD-0 pages small, then increase when more vertices
    /// would otherwise be locked to seams than available for simplification.
    pub group_size: u32,
    pub fem_normals: bool,
    /// Measure bidirectional Hausdorff surface deviation after each group
    /// collapse (`true` = exact error bound, `false` = fast QEM-only bound).
    pub surface_error: bool,
    /// Use dyadic positions and oct normals instead of full 24-byte vertices.
    pub quantize_vertices: bool,
    /// Error in metres for a difference of one in baked linear RGB. More keeps finer
    /// clusters where the light changes, zero lets the shape alone decide.
    #[cfg(feature = "asset-light")]
    pub light_metres_per_unit: f32,
}

impl DagBuildConfig {
    /// Fast DAG build preset skipping Hammer-Stroud FEM normal refitting and
    /// bidirectional Hausdorff surface sampling (5-10x faster on multi-million
    /// triangle levels while keeping watertight dyadic quantization).
    pub fn fast(max_triangles: u32) -> Self {
        Self {
            max_triangles,
            fem_normals: false,
            surface_error: false,
            ..Self::default()
        }
    }
}

impl Default for DagBuildConfig {
    fn default() -> Self {
        Self {
            max_triangles: MAX_GPU_CLUSTER_TRIANGLES as u32,
            max_vertices: MAX_CLUSTER_VERTICES as u32,
            group_size: DAG_GROUP_SIZE as u32,
            fem_normals: true,
            surface_error: true,
            quantize_vertices: true,
            #[cfg(feature = "asset-light")]
            light_metres_per_unit: LIGHT_METRES_PER_UNIT,
        }
    }
}

/// Mesh-wide 21-bit dyadic integer lattice (`quantum = 2^exp`) ensuring 0-ULP bit-identical
/// vertex reconstruction across every cluster and LOD level in a [`ClusterDag`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DyadicLattice {
    pub origin: [f32; 3],
    pub exp: i32,
    pub quantum: f32,
    pub inv_quantum: f32,
}

impl DyadicLattice {
    /// Maximum 21-bit unsigned integer coordinate (`2^21 - 1`).
    pub const MAX_COORD: u32 = (1u32 << 21) - 1;

    pub fn from_bounds(bounds: Bounds) -> Self {
        let min = bounds.center - bounds.half_size;
        let extent = (bounds.half_size * 2.0).max_element().max(1e-5);
        // Choose exact power-of-two quantum = 2^exp so extent / quantum <= 2^21 - 2.
        let min_step = extent / (Self::MAX_COORD - 1) as f32;
        let exp = min_step.log2().ceil() as i32;
        let quantum = 2.0_f32.powi(exp);
        let inv_quantum = 2.0_f32.powi(-exp);
        Self {
            origin: min.to_array(),
            exp,
            quantum,
            inv_quantum,
        }
    }

    #[inline]
    pub fn quantize(&self, p: [f32; 3]) -> [u32; 3] {
        let q = |v: f32, o: f32| {
            ((v - o) * self.inv_quantum)
                .round()
                .clamp(0.0, Self::MAX_COORD as f32) as u32
        };
        [
            q(p[0], self.origin[0]),
            q(p[1], self.origin[1]),
            q(p[2], self.origin[2]),
        ]
    }

    #[inline]
    pub fn dequantize(&self, q: [u32; 3]) -> [f32; 3] {
        [
            (q[0] as f32).mul_add(self.quantum, self.origin[0]),
            (q[1] as f32).mul_add(self.quantum, self.origin[1]),
            (q[2] as f32).mul_add(self.quantum, self.origin[2]),
        ]
    }

    #[inline]
    pub fn snap(&self, p: [f32; 3]) -> [f32; 3] {
        self.dequantize(self.quantize(p))
    }
}

/// Pack a 21-bit dyadic position + `snorm16x2` octahedral normal into `3 x u32` (12 bytes).
#[inline]
pub fn pack_quantized_vertex(q: [u32; 3], normal: [f32; 3]) -> [u32; 3] {
    let w0 = (q[0] & 0x1F_FFFF) | ((q[1] & 0x7FF) << 21);
    let w1 = ((q[1] >> 11) & 0x3FF) | ((q[2] & 0x1F_FFFF) << 10);
    let w2 = oct_encode_snorm16x2(normal.into());
    [w0, w1, w2]
}

/// Unpack a 12-byte quantized cluster vertex using the cluster's 4-word lattice header.
#[inline]
pub fn unpack_quantized_vertex(header: [u32; 4], words: [u32; 3]) -> Vertex {
    let ox = f32::from_bits(header[0]);
    let oy = f32::from_bits(header[1]);
    let oz = f32::from_bits(header[2]);
    let q = f32::from_bits(header[3]);
    let dx = (words[0] & 0x1F_FFFF) as f32;
    let dy = ((words[0] >> 21) | ((words[1] & 0x3FF) << 11)) as f32;
    let dz = ((words[1] >> 10) & 0x1F_FFFF) as f32;
    Vertex {
        position: [dx.mul_add(q, ox), dy.mul_add(q, oy), dz.mul_add(q, oz)],
        normal: oct_decode_snorm16x2(words[2]).to_array(),
    }
}

/// Store the actual vertex of this level, not an index into a temporary simplifier array.
#[inline]
pub fn pack_full_vertex(v: Vertex) -> [u32; 6] {
    let [x, y, z] = v.position;
    let [nx, ny, nz] = v.normal;
    [x, y, z, nx, ny, nz].map(f32::to_bits)
}

/// Inverse of [`pack_full_vertex`], including non-unit normals and signed zeros.
#[inline]
pub fn unpack_full_vertex(words: [u32; 6]) -> Vertex {
    let [x, y, z, nx, ny, nz] = words.map(f32::from_bits);
    Vertex {
        position: [x, y, z],
        normal: [nx, ny, nz],
    }
}

/// One cluster node inside a [`ClusterDag`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DagCluster {
    pub center: [f32; 3],
    pub radius: f32,
    pub half: [f32; 3],
    pub sphere: BoundingSphere,
    pub cone: u32,
    /// Streaming group (`0..groups.len()`) storing and controlling refinement of this cluster.
    pub storage_group: u32,
    /// Finer group whose simplification produced this cluster (`INVALID_GROUP` for LOD-0 leaves).
    pub generating_group: u32,
    pub lod_level: u16,
    pub tri_count: u16,
    pub vert_count: u16,
    pub quantized: bool,
    /// Whether the page ends with a word per vertex for the light maps, see
    /// [`ClusterDag::cluster_light_uvs`].
    pub light_uvs: bool,
    /// Slice in [`ClusterDag::vert_words`].
    pub vert_word_offset: u32,
    pub vert_word_count: u32,
    /// Slice in [`ClusterDag::local_tris`].
    pub tri_offset: u32,
}

/// One atomic simplification and streaming group (`1..=16` clusters) in a [`ClusterDag`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DagGroup {
    pub sphere: BoundingSphere,
    /// Strictly monotone object-space geometric error (`f32::MAX` for the pinned coarsest pages).
    pub error: f32,
    pub lod_level: u16,
    pub cluster_count: u16,
    /// Contiguous range `first_cluster .. first_cluster + cluster_count` in [`ClusterDag::clusters`].
    pub first_cluster: u32,
    /// Contiguous vertex-word range across all clusters in this group.
    pub vert_word_offset: u32,
    pub vert_word_count: u32,
    /// Contiguous packed-triangle range across all clusters in this group.
    pub tri_offset: u32,
    pub tri_count: u32,
    /// Distinct coarser parent groups that contain clusters generated by this group (`<= 16`).
    pub parents: [u32; 16],
    pub parent_count: u8,
}

/// Prefix counts at a group error. A cluster enters the orthographic cut
/// at its generating group's error and exits at its storage group's error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CutEvent {
    pub error: f32,
    pub generated: [u32; 2],
    pub stored: [u32; 2],
}

/// Number of log-spaced error thresholds in [`ClusterDag`]'s precomputed cut upper-bound table.
pub const DAG_CUT_BUCKETS: usize = 16;

/// Complete multi-level watertight cluster DAG ordered coarse-to-fine (pinned coarsest pages first).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterDag {
    pub lattice: DyadicLattice,
    pub clusters: Vec<DagCluster>,
    pub groups: Vec<DagGroup>,
    pub tiles: Vec<DagTile>,
    pub vert_words: Vec<u32>,
    pub local_tris: Vec<u32>,
    /// Largest child error, or `1e29` to disable the single-page GPU shortcut.
    pub max_child_error: f32,
    pub max_lod: u16,
    pub leaf_clusters: u32,
    pub leaf_triangles: u32,
    /// Sorted cumulative counts for uniform orthographic LOD thresholds.
    pub cut_events: Vec<CutEvent>,
    /// Monotone log-spaced object-space error thresholds (`[0] = 0.0`, `[15]` covers the last refinement).
    pub cut_thresholds: [f32; DAG_CUT_BUCKETS],
    /// Precomputed upper-bound emitted cluster counts for `(lo_bucket, hi_bucket)` error bands.
    pub cut_band_clusters: [[u32; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
    /// Precomputed upper-bound emitted triangle counts for `(lo_bucket, hi_bucket)` error bands.
    pub cut_band_tris: [[u32; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
}

impl ClusterDag {
    /// Count the union of cuts in a parallel projection without rounding
    /// thresholds out to log buckets. Storage errors are monotone, so every
    /// cluster removed at `lo` has already been generated by `hi`. Missing
    /// pages can expose any ancestor, so include all outputs when streaming.
    pub fn orthographic_cut_bound(&self, lo: f32, hi: f32, immediate: bool) -> (u32, u32) {
        let prefix = |limit| {
            let end = self
                .cut_events
                .partition_point(|event| event.error <= limit);
            self.cut_events[..end].last().copied().unwrap_or_default()
        };
        let upper = if immediate { hi.max(lo) } else { f32::MAX };
        let [added_c, added_t] = prefix(upper).generated;
        let [removed_c, removed_t] = prefix(lo).stored;
        let clusters = self.leaf_clusters.saturating_add(added_c);
        // Keep the saturated bound for malformed counts outside the cluster index space.
        let triangles = if self.leaf_clusters.checked_add(added_c).is_none() {
            self.leaf_triangles
                .saturating_add(added_t)
                .saturating_sub(removed_t)
        } else {
            // A valid cut can fit even when leaves + generated exceeds u32. Only
            // revisit the source counts if the compact prefix itself saturated.
            let added = if added_t == u32::MAX && !self.clusters.is_empty() {
                self.clusters
                    .iter()
                    .filter(|c| {
                        self.groups
                            .get(c.generating_group as usize)
                            .is_some_and(|g| g.error != f32::MAX && g.error <= upper)
                    })
                    .map(|c| u64::from(c.tri_count))
                    .sum()
            } else {
                u64::from(added_t)
            };
            let removed = if removed_t == u32::MAX && !self.groups.is_empty() {
                self.groups
                    .iter()
                    .filter(|g| g.error != f32::MAX && g.error <= lo)
                    .map(|g| u64::from(g.tri_count))
                    .sum()
            } else {
                u64::from(removed_t)
            };
            let count = (u64::from(self.leaf_triangles) + added).saturating_sub(removed);
            count.min(u64::from(u32::MAX)) as u32
        };
        (clusters.saturating_sub(removed_c), triangles)
    }

    pub fn build_cut_events(&mut self) {
        self.cut_events.clear();
        self.cut_events.extend(self.groups.iter().map(|g| CutEvent {
            error: g.error,
            stored: [u32::from(g.cluster_count), g.tri_count],
            generated: [0; 2],
        }));
        for c in &self.clusters {
            if let Some(event) = self.cut_events.get_mut(c.generating_group as usize) {
                event.generated[0] = event.generated[0].saturating_add(1);
                event.generated[1] = event.generated[1].saturating_add(u32::from(c.tri_count));
            }
        }
        // Pinned terminal pages never exit, regardless of projected scale.
        self.cut_events.retain(|event| event.error != f32::MAX);
        self.cut_events
            .sort_unstable_by(|a, b| a.error.total_cmp(&b.error));
        let mut totals = CutEvent::default();
        for event in &mut self.cut_events {
            for i in 0..2 {
                totals.generated[i] = totals.generated[i].saturating_add(event.generated[i]);
                totals.stored[i] = totals.stored[i].saturating_add(event.stored[i]);
            }
            event.generated = totals.generated;
            event.stored = totals.stored;
        }
    }

    /// Precompute the conservative 16×16 `(E_lo, E_hi)` error-band cut table in one pass.
    pub fn build_cut_table(&mut self) {
        self.build_cut_events();
        self.cut_thresholds = [0.0; DAG_CUT_BUCKETS];
        self.cut_band_clusters = [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS];
        self.cut_band_tris = [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS];
        if self.groups.is_empty() || self.clusters.is_empty() {
            return;
        }
        let max_err = self
            .cut_events
            .last()
            .map_or(0.0, |event| event.error)
            .max(1e-7);
        let mut min_err = self
            .cut_events
            .iter()
            .find(|e| e.error > 0.0)
            .map_or(max_err, |e| e.error);
        if min_err >= max_err {
            min_err = max_err * 0.5;
        }
        self.cut_thresholds[0] = 0.0;
        let ratio = (max_err / min_err).max(1.0);
        for (i, slot) in self
            .cut_thresholds
            .iter_mut()
            .enumerate()
            .take(DAG_CUT_BUCKETS - 1)
            .skip(1)
        {
            let t = (i - 1) as f32 / (DAG_CUT_BUCKETS - 2) as f32;
            *slot = min_err * ratio.powf(t);
        }
        self.cut_thresholds[DAG_CUT_BUCKETS - 1] = max_err;
        // A band is exactly the union of uniform cuts over its interval.
        // Reuse the prefix counts instead of visiting each cluster 136 times.
        for (lo, &a) in self.cut_thresholds.iter().enumerate() {
            for (hi, &b) in self.cut_thresholds.iter().enumerate().skip(lo) {
                (self.cut_band_clusters[lo][hi], self.cut_band_tris[lo][hi]) =
                    self.orthographic_cut_bound(a, b, true);
            }
        }
    }

    /// Conservative O(1) upper bound `(clusters, triangles)` for any valid cut whose
    /// per-group error threshold across the instance lies within `[min_error, max_error]`.
    #[inline]
    pub fn upper_bound_cut(&self, min_error: f32, max_error: f32, immediate: bool) -> (u32, u32) {
        let (clusters, triangles) = self.upper_bound_band(min_error, max_error, immediate);
        (
            clusters.min(self.leaf_clusters.max(1)),
            triangles.min(self.leaf_triangles.max(1)),
        )
    }

    /// Union of all candidate cuts, without the single-cut leaf cap. During
    /// a crossfade both sides (and newly admitted ancestors) may be submitted.
    #[inline]
    pub fn upper_bound_band(&self, min_error: f32, max_error: f32, immediate: bool) -> (u32, u32) {
        if self.groups.is_empty() {
            return (1, 1);
        }
        if min_error >= self.cut_thresholds[DAG_CUT_BUCKETS - 1] {
            let last = DAG_CUT_BUCKETS - 1;
            return (
                self.cut_band_clusters[last][last],
                self.cut_band_tris[last][last],
            );
        }
        let mut lo = 0usize;
        for (i, &thr) in self.cut_thresholds.iter().enumerate().skip(1) {
            if thr <= min_error {
                lo = i;
            } else {
                break;
            }
        }
        let mut hi = DAG_CUT_BUCKETS - 1;
        if immediate {
            for (i, &thr) in self.cut_thresholds.iter().enumerate().skip(lo) {
                if thr >= max_error {
                    hi = i;
                    break;
                }
            }
        }
        (
            self.cut_band_clusters[lo][hi].max(1),
            self.cut_band_tris[lo][hi].max(1),
        )
    }

    /// Byte size of one streaming group's GPU payload (`clusters + vert_words + local_tris`).
    #[inline]
    pub fn group_payload_bytes(&self, local_gid: usize) -> u64 {
        let Some(g) = self.groups.get(local_gid) else {
            return 0;
        };
        u64::from(g.cluster_count) * 48
            + u64::from(g.vert_word_count) * 4
            + u64::from(g.tri_count) * 4
    }

    #[cfg(feature = "dag-uv")]
    pub fn cluster_uvs(
        &self,
        cluster: usize,
    ) -> Option<impl ExactSizeIterator<Item = [f32; 2]> + '_> {
        let c = self.clusters.get(cluster)?;
        if !c.has_uvs() {
            return None;
        }
        let n = usize::from(c.vert_count);
        // The set for the light maps comes last.
        let end = (c.vert_word_offset + c.attribute_words()) as usize;
        let packed = c.packed_uvs();
        let stride = if packed { 1 } else { 2 };
        let words = self.vert_words.get(end - n * stride..end)?;
        Some((0..n).map(move |i| {
            if packed {
                let pair = words[i];
                [(pair & 65535) as f32 / 65535., (pair >> 16) as f32 / 65535.]
            } else {
                [
                    f32::from_bits(words[2 * i]),
                    f32::from_bits(words[2 * i + 1]),
                ]
            }
        }))
    }

    /// Position in its light map of every vertex of a cluster, UNORM16×2.
    pub fn cluster_light_uvs(&self, cluster: usize) -> Option<&[u32]> {
        let c = self.clusters.get(cluster).filter(|c| c.light_uvs)?;
        let end = (c.vert_word_offset + c.vert_word_count) as usize;
        self.vert_words.get(end - usize::from(c.vert_count)..end)
    }

    /// Vertices of all clusters, those shared by clusters counted in each. A plane of light
    /// for the hierarchy has as many values.
    pub fn light_vertices(&self) -> usize {
        self.clusters
            .iter()
            .map(|c| usize::from(c.vert_count))
            .sum()
    }

    /// Where the light of `cluster` starts in a plane. Clusters follow each other in the
    /// order of the pages, so a group is one range. A prefix sum: keep it for many clusters.
    pub fn light_start(&self, cluster: usize) -> usize {
        let before = self.clusters.iter().take(cluster);
        before.map(|c| usize::from(c.vert_count)).sum()
    }

    /// Decode the local vertices of `cluster_idx` for verification or picking.
    /// Both formats are self-contained; the source slice is retained for API compatibility.
    pub fn decode_cluster_vertices(
        &self,
        cluster_idx: usize,
        _source_vertices: &[Vertex],
    ) -> Vec<Vertex> {
        let Some(c) = self.clusters.get(cluster_idx) else {
            return Vec::new();
        };
        let Some(words) = self
            .vert_words
            .get(c.vert_word_offset as usize..)
            .and_then(|w| w.get(..c.vert_word_count as usize))
        else {
            return Vec::new();
        };
        let count = usize::from(c.vert_count);
        if c.quantized {
            let Some((header, data)) = words.split_first_chunk::<4>() else {
                return Vec::new();
            };
            data.as_chunks::<3>()
                .0
                .iter()
                .take(count)
                .map(|&w| unpack_quantized_vertex(*header, w))
                .collect()
        } else {
            words
                .as_chunks::<6>()
                .0
                .iter()
                .take(count)
                .copied()
                .map(unpack_full_vertex)
                .collect()
        }
    }
}

/// Expand 10 bits into 30 bits with 2 zero bits between every input bit for 3D Morton coding.
#[inline]
pub fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// 30-bit 3D Morton code for a point inside `[min, min + inv_extent^-1]`.
#[inline]
pub fn morton3d_10bit(p: Vec3, min: Vec3, inv_extent: Vec3) -> u32 {
    let n = ((p - min) * inv_extent * 1023.0).clamp(Vec3::ZERO, Vec3::splat(1023.0));
    expand_bits_10(n.x as u32)
        | (expand_bits_10(n.y as u32) << 1)
        | (expand_bits_10(n.z as u32) << 2)
}

/// Linear-time 4-pass 8-bit LSB radix sort on `(morton_key, index)` pairs (zero `O(N log N)` comparisons).
pub fn radix_sort_morton(items: &mut Vec<(u32, u32)>) {
    let n = items.len();
    if n <= 64 {
        // Stable zero-allocation insertion sort keeps equal-key ordering identical
        // to the 4-pass stable radix sort across single- and multi-worker buckets.
        for i in 1..n {
            let cur = items[i];
            let mut j = i;
            while j > 0 && items[j - 1].0 > cur.0 {
                items[j] = items[j - 1];
                j -= 1;
            }
            items[j] = cur;
        }
        return;
    }
    let mut scratch = vec![(0u32, 0u32); n];
    let mut counts = [0usize; 256];
    let (mut src, mut dst) = (items.as_mut_slice(), scratch.as_mut_slice());
    for shift in [0u32, 8, 16, 24] {
        counts.fill(0);
        for &(k, _) in src.iter() {
            counts[((k >> shift) & 0xFF) as usize] += 1;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &item in src.iter() {
            let b = ((item.0 >> shift) & 0xFF) as usize;
            let pos = counts[b];
            counts[b] = pos + 1;
            dst[pos] = item;
        }
        std::mem::swap(&mut src, &mut dst);
    }
    // 4 swaps leave the sorted data back in `items`.
}

/// Fast-path packer reusing [`MeshletRaw`]'s precomputed EPOS-14 sphere, normal cone, and bounds.
pub fn pack_dag_cluster_from_meshlet(
    vertices: &[Vertex],
    m: &MeshletRaw,
    lattice: &DyadicLattice,
    quantize: bool,
    vert_words: &mut Vec<u32>,
    local_tris: &mut Vec<u32>,
) -> DagCluster {
    let source = PageSource {
        vertices,
        #[cfg(feature = "dag-uv")]
        uvs: None,
        #[cfg(feature = "asset-light")]
        light: None,
    };
    pack_meshlet_attributes(
        &source,
        m,
        lattice,
        quantize,
        vert_words,
        local_tris,
        #[cfg(feature = "asset-light")]
        &mut Vec::new(),
    )
}

/// The vertices of a level that go into cluster pages.
#[derive(Clone, Copy, Debug)]
pub struct PageSource<'a> {
    pub vertices: &'a [Vertex],
    /// With `true` as UNORM16×2, else as floats.
    #[cfg(feature = "dag-uv")]
    pub uvs: Option<(&'a [[f32; 2]], bool)>,
    #[cfg(feature = "asset-light")]
    pub light: Option<&'a LightValues>,
}

/// Compact normalized charts only when the *entire asset* uses [0,1].
/// Adjacent pages must encode a shared UV identically even across LODs.
/// The light goes to `light`, all planes of a vertex together.
pub fn pack_meshlet_attributes(
    source: &PageSource<'_>,
    m: &MeshletRaw,
    lattice: &DyadicLattice,
    quantize: bool,
    vert_words: &mut Vec<u32>,
    local_tris: &mut Vec<u32>,
    #[cfg(feature = "asset-light")] light: &mut Vec<u32>,
) -> DagCluster {
    let vert_word_offset = vert_words.len() as u32;
    let tri_offset = local_tris.len() as u32;
    if quantize {
        vert_words.extend_from_slice(&[
            lattice.origin[0].to_bits(),
            lattice.origin[1].to_bits(),
            lattice.origin[2].to_bits(),
            lattice.quantum.to_bits(),
        ]);
    } else {
        vert_words.reserve(6 * (m.tris.len() * 3).min(MAX_CLUSTER_VERTICES));
    }
    #[cfg(feature = "dag-uv")]
    let mut sources = [0u32; MAX_CLUSTER_VERTICES];
    let mut keys = [u32::MAX; 512];
    let mut vals = [0u16; 512];
    let mut local_count = 0u16;

    for &t in &m.tris {
        let mut lv = [0u32; 3];
        for k in 0..3 {
            let gi = t[k];
            let mut h = (gi.wrapping_mul(0x9E37_79B9) as usize) & 511;
            let li = loop {
                if keys[h] == gi {
                    break vals[h];
                }
                if keys[h] == u32::MAX {
                    let next = local_count;
                    keys[h] = gi;
                    vals[h] = next;
                    local_count += 1;
                    #[cfg(feature = "dag-uv")]
                    {
                        sources[usize::from(next)] = gi;
                    }
                    let v = source.vertices[gi as usize];
                    if quantize {
                        let qpos = lattice.quantize(v.position);
                        vert_words.extend_from_slice(&pack_quantized_vertex(qpos, v.normal));
                    } else {
                        vert_words.extend_from_slice(&pack_full_vertex(v));
                    }
                    break next;
                }
                h = (h + 1) & 511;
            };
            lv[k] = u32::from(li);
        }
        local_tris.push(lv[0] | (lv[1] << 9) | (lv[2] << 18));
    }

    #[cfg(feature = "dag-uv")]
    if let Some((uvs, packed)) = source.uvs {
        vert_words.reserve(usize::from(local_count) * if packed { 1 } else { 2 });
        let ordered = sources[..usize::from(local_count)]
            .iter()
            .map(|&index| uvs[index as usize]);
        if packed {
            vert_words.extend(ordered.map(|uv| {
                let [u, v] = uv.map(|x| (x.clamp(0., 1.) * 65535.).round() as u32);
                u | (v << 16)
            }));
        } else {
            vert_words.extend(ordered.flat_map(|uv| uv.map(f32::to_bits)));
        }
    }
    #[cfg(not(feature = "asset-light"))]
    let light_uvs = false;
    #[cfg(feature = "asset-light")]
    let light_uvs = source.light.is_some_and(|values| values.uvs);
    #[cfg(feature = "asset-light")]
    if let Some(values) = source.light {
        let ordered = sources[..usize::from(local_count)].iter();
        if light_uvs {
            vert_words.extend(ordered.clone().map(|&v| values.packed_uv(v as usize)));
        }
        light.extend(ordered.flat_map(|&v| values.packed_light(v as usize)));
    }
    let pad = if quantize { lattice.quantum } else { 0.0 };
    let bounds = Bounds::from_min_max(m.aabb_min, m.aabb_max);
    let half = bounds.half_size + Vec3::splat(pad);
    let mut sphere = m.sphere;
    sphere.radius += pad;

    DagCluster {
        center: bounds.center.to_array(),
        radius: m.box_radius + pad,
        half: half.to_array(),
        sphere,
        cone: m.cone,
        storage_group: INVALID_GROUP,
        generating_group: INVALID_GROUP,
        lod_level: 0,
        tri_count: m.tris.len() as u16,
        vert_count: local_count,
        quantized: quantize,
        light_uvs,
        vert_word_offset,
        vert_word_count: vert_words.len() as u32 - vert_word_offset,
        tri_offset,
    }
}

/// Pack one cluster's local vertices and triangles into [`ClusterDag`]'s quantized/unquantized buffers.
pub fn pack_dag_cluster_data(
    vertices: &[Vertex],
    tris: &[[u32; 3]],
    lattice: &DyadicLattice,
    quantize: bool,
    vert_words: &mut Vec<u32>,
    local_tris: &mut Vec<u32>,
) -> DagCluster {
    let vert_word_offset = vert_words.len() as u32;
    let tri_offset = local_tris.len() as u32;
    if quantize {
        vert_words.extend_from_slice(&[
            lattice.origin[0].to_bits(),
            lattice.origin[1].to_bits(),
            lattice.origin[2].to_bits(),
            lattice.quantum.to_bits(),
        ]);
    } else {
        vert_words.reserve(6 * (tris.len() * 3).min(MAX_CLUSTER_VERTICES));
    }
    // Small per-cluster open-addressed remap (`<= 256` unique verts -> 512-entry stack table).
    let mut keys = [u32::MAX; 512];
    let mut vals = [0u16; 512];
    let mut local_count = 0u16;
    let mut aabb_min = Vec3::INFINITY;
    let mut aabb_max = Vec3::NEG_INFINITY;
    let mut pts = Vec::with_capacity(tris.len().min(MAX_GPU_CLUSTER_TRIANGLES) * 3);
    let mut tri_pos = Vec::with_capacity(tris.len());
    let mut tri_nrm = Vec::with_capacity(tris.len());

    for &t in tris {
        let mut lv = [0u32; 3];
        let mut tp = [[0.0_f32; 3]; 3];
        let mut tn = [[0.0_f32; 3]; 3];
        for k in 0..3 {
            let gi = t[k];
            let v = vertices[gi as usize];
            let qpos = if quantize {
                lattice.quantize(v.position)
            } else {
                [0; 3]
            };
            let pos = if quantize {
                lattice.dequantize(qpos)
            } else {
                v.position
            };
            tp[k] = pos;
            tn[k] = v.normal;
            let pv = Vec3::from(pos);
            aabb_min = aabb_min.min(pv);
            aabb_max = aabb_max.max(pv);

            let mut h = (gi.wrapping_mul(0x9E37_79B9) as usize) & 511;
            let li = loop {
                if keys[h] == gi {
                    break vals[h];
                }
                if keys[h] == u32::MAX {
                    let next = local_count;
                    keys[h] = gi;
                    vals[h] = next;
                    local_count += 1;
                    pts.push(pos);
                    if quantize {
                        let pw = pack_quantized_vertex(qpos, v.normal);
                        vert_words.extend_from_slice(&pw);
                    } else {
                        vert_words.extend_from_slice(&pack_full_vertex(v));
                    }
                    break next;
                }
                h = (h + 1) & 511;
            };
            lv[k] = u32::from(li);
        }
        local_tris.push(lv[0] | (lv[1] << 9) | (lv[2] << 18));
        tri_pos.push(tp);
        tri_nrm.push(tn);
    }

    if !aabb_min.is_finite() {
        aabb_min = Vec3::ZERO;
        aabb_max = Vec3::ZERO;
    }
    let Bounds {
        center,
        half_size: half,
    } = Bounds::from_min_max(aabb_min, aabb_max);
    let mut box_r2 = 0.0_f32;
    for &p in &pts {
        box_r2 = box_r2.max((Vec3::from(p) - center).length_squared());
    }
    let box_radius = box_r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
    let sphere = compute_sphere_epos14(&pts);
    let cone = compute_packed_normal_cone(&tri_pos, Some(&tri_nrm));

    DagCluster {
        center: center.to_array(),
        radius: box_radius,
        half: half.to_array(),
        sphere,
        cone,
        storage_group: INVALID_GROUP,
        generating_group: INVALID_GROUP,
        lod_level: 0,
        tri_count: tris.len() as u16,
        vert_count: local_count,
        quantized: quantize,
        light_uvs: false,
        vert_word_offset,
        vert_word_count: vert_words.len() as u32 - vert_word_offset,
        tri_offset,
    }
}

/// Evaluate whether a group `(sphere, error)` refines under perspective or orthographic LOD scale.
#[inline]
pub fn dag_group_refines(
    sphere: BoundingSphere,
    error: f32,
    eye: Vec3,
    lod_scale: f32,
    z_near: f32,
    is_ortho: bool,
) -> bool {
    if error >= 1e29 {
        return true;
    }
    let scaled = error * lod_scale;
    if is_ortho {
        scaled > 1.0
    } else {
        simd::lod_splits_perspective(sphere, eye, scaled, z_near)
    }
}

impl DagCluster {
    /// Words of the page without the UV set of the light maps.
    pub fn attribute_words(&self) -> u32 {
        self.vert_word_count - u32::from(self.light_uvs) * u32::from(self.vert_count)
    }
}

#[cfg(feature = "dag-uv")]
impl DagCluster {
    pub fn packed_uvs(&self) -> bool {
        self.quantized && self.attribute_words() == 4 + 4 * u32::from(self.vert_count)
    }

    pub fn has_uvs(&self) -> bool {
        let n = u32::from(self.vert_count);
        self.packed_uvs()
            || self.attribute_words() == if self.quantized { 4 + 5 * n } else { 8 * n }
    }
}
