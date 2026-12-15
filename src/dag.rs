//! Stage 3 offline watertight cluster DAG builder: parallel 30-bit Morton radix sort,
//! adjacency-aware meshlet construction (`<= 128` tris, `<= 256` verts), 21-bit dyadic
//! crack-free cluster quantization (`12 B/vert`), coarse-to-fine `G = 8` hierarchy with
//! 1-cluster root guarantee, and spatial 32-group Morton macro-BVH tiles.

use crate::{
    clusters::MAX_GPU_CLUSTER_TRIANGLES,
    geometry::{Bounds, Vertex},
    simd::{
        self, BoundingSphere, compute_normal_cone, compute_sphere_epos14, oct_decode_snorm16x2,
        oct_encode_snorm16x2,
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

/// Target number of sibling clusters merged into one simplification group (`G = 8`).
pub const DAG_GROUP_SIZE: usize = 8;
/// Maximum unique vertices per meshlet (`<= 256 < 512 = 2^9`).
pub const MAX_CLUSTER_VERTICES: usize = 256;
/// Sentinel indicating no generating/parent group (leaf or root boundary).
pub const INVALID_GROUP: u32 = u32::MAX;
/// Bit 31 set on `GpuClusterMeta::vert_offset` marks 12-byte dyadic-quantized vertices.
pub const QUANTIZED_VERT_FLAG: u32 = 0x8000_0000;
/// Bit 31 set on `group_residency[gid]` marks a resident group (`bits 0..30 = cluster_offset`).
pub const RESIDENT_GROUP_FLAG: u32 = 0x8000_0000;

/// Builder parameters for [`crate::geometry::Geometry::virtualized_with`].
#[derive(Clone, Copy, Debug)]
pub struct DagBuildConfig {
    pub max_triangles: u32,
    pub max_vertices: u32,
    pub group_size: u32,
    pub fem_normals: bool,
    pub quantize_vertices: bool,
}

impl Default for DagBuildConfig {
    fn default() -> Self {
        Self {
            max_triangles: MAX_GPU_CLUSTER_TRIANGLES as u32,
            max_vertices: MAX_CLUSTER_VERTICES as u32,
            group_size: DAG_GROUP_SIZE as u32,
            fem_normals: true,
            quantize_vertices: true,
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

/// One cluster node inside a [`ClusterDag`].
#[derive(Clone, Copy, Debug, Default)]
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
    /// Slice in [`ClusterDag::vert_words`].
    pub vert_word_offset: u32,
    pub vert_word_count: u32,
    /// Slice in [`ClusterDag::local_tris`].
    pub tri_offset: u32,
}

/// One atomic simplification and streaming group (`1..=10` clusters) in a [`ClusterDag`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DagGroup {
    pub sphere: BoundingSphere,
    /// Strictly monotone object-space geometric error (`f32::MAX` for pinned root group `0`).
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

/// Number of log-spaced error thresholds in [`ClusterDag`]'s precomputed cut upper-bound table.
pub const DAG_CUT_BUCKETS: usize = 16;

/// Complete multi-level watertight cluster DAG ordered coarse-to-fine (`groups[0]` = 1-cluster root).
#[derive(Clone, Debug, Default)]
pub struct ClusterDag {
    pub lattice: DyadicLattice,
    pub clusters: Vec<DagCluster>,
    pub groups: Vec<DagGroup>,
    pub tiles: Vec<DagTile>,
    pub vert_words: Vec<u32>,
    pub local_tris: Vec<u32>,
    /// Maximum error among all groups with `gid > 0` (used for O(1) 1-cluster root shortcut).
    pub max_child_error: f32,
    pub max_lod: u16,
    pub leaf_clusters: u32,
    pub leaf_triangles: u32,
    /// Monotone log-spaced object-space error thresholds (`[0] = 0.0`, `[15] = max_child_error`).
    pub cut_thresholds: [f32; DAG_CUT_BUCKETS],
    /// Precomputed upper-bound emitted cluster counts for `(lo_bucket, hi_bucket)` error bands.
    pub cut_band_clusters: [[u32; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
    /// Precomputed upper-bound emitted triangle counts for `(lo_bucket, hi_bucket)` error bands.
    pub cut_band_tris: [[u32; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
}

impl ClusterDag {
    /// Precompute the conservative 16×16 `(E_lo, E_hi)` error-band cut table in one pass.
    pub fn build_cut_table(&mut self) {
        self.cut_thresholds = [0.0; DAG_CUT_BUCKETS];
        self.cut_band_clusters = [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS];
        self.cut_band_tris = [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS];
        if self.groups.is_empty() || self.clusters.is_empty() {
            return;
        }
        let mut min_err = f32::MAX;
        let max_err = self.max_child_error.max(1e-7);
        for g in self.groups.iter().skip(1) {
            if g.error > 0.0 && g.error < 1e29 {
                min_err = min_err.min(g.error);
            }
        }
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
        for c in &self.clusters {
            let s_err = if c.storage_group == 0 {
                f32::MAX
            } else {
                self.groups
                    .get(c.storage_group as usize)
                    .map_or(0.0, |g| g.error)
            };
            let g_err = if c.generating_group == INVALID_GROUP {
                0.0
            } else {
                self.groups
                    .get(c.generating_group as usize)
                    .map_or(0.0, |g| g.error)
            };
            let tris = u32::from(c.tri_count);
            for lo in 0..DAG_CUT_BUCKETS {
                if s_err <= self.cut_thresholds[lo] {
                    continue;
                }
                for hi in lo..DAG_CUT_BUCKETS {
                    if hi + 1 == DAG_CUT_BUCKETS || g_err <= self.cut_thresholds[hi] {
                        self.cut_band_clusters[lo][hi] =
                            self.cut_band_clusters[lo][hi].saturating_add(1);
                        self.cut_band_tris[lo][hi] =
                            self.cut_band_tris[lo][hi].saturating_add(tris);
                    }
                }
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
        if min_error > self.max_child_error {
            let root = &self.groups[0];
            return (u32::from(root.cluster_count).max(1), root.tri_count.max(1));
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

    /// Decode all triangles of `cluster_idx` into `(positions, normals)` for verification or picking.
    pub fn decode_cluster_vertices(
        &self,
        cluster_idx: usize,
        source_vertices: &[Vertex],
    ) -> Vec<Vertex> {
        let Some(c) = self.clusters.get(cluster_idx) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(c.vert_count as usize);
        let off = c.vert_word_offset as usize;
        if c.quantized {
            if off + 4 > self.vert_words.len() {
                return out;
            }
            let hdr = [
                self.vert_words[off],
                self.vert_words[off + 1],
                self.vert_words[off + 2],
                self.vert_words[off + 3],
            ];
            for v in 0..c.vert_count as usize {
                let p = off + 4 + v * 3;
                if p + 2 < self.vert_words.len() {
                    out.push(unpack_quantized_vertex(
                        hdr,
                        [
                            self.vert_words[p],
                            self.vert_words[p + 1],
                            self.vert_words[p + 2],
                        ],
                    ));
                }
            }
        } else {
            for v in 0..c.vert_count as usize {
                if let Some(&gi) = self.vert_words.get(off + v)
                    && let Some(&vert) = source_vertices.get(gi as usize)
                {
                    out.push(vert);
                }
            }
        }
        out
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
        items.sort_unstable_by_key(|&(k, _)| k);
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
    let vert_word_offset = vert_words.len() as u32;
    let tri_offset = local_tris.len() as u32;
    if quantize {
        vert_words.extend_from_slice(&[
            lattice.origin[0].to_bits(),
            lattice.origin[1].to_bits(),
            lattice.origin[2].to_bits(),
            lattice.quantum.to_bits(),
        ]);
    }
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
                    if quantize {
                        let v = vertices[gi as usize];
                        let qpos = lattice.quantize(v.position);
                        vert_words.extend_from_slice(&pack_quantized_vertex(qpos, v.normal));
                    } else {
                        vert_words.push(gi);
                    }
                    break next;
                }
                h = (h + 1) & 511;
            };
            lv[k] = u32::from(li);
        }
        local_tris.push(lv[0] | (lv[1] << 9) | (lv[2] << 18));
    }

    let pad = if quantize { lattice.quantum } else { 0.0 };
    let center = (m.aabb_min + m.aabb_max) * 0.5;
    let half = (m.aabb_max - m.aabb_min) * 0.5 + Vec3::splat(pad);
    let mut sphere = m.sphere;
    sphere.radius += pad;

    DagCluster {
        center: center.to_array(),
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
                        vert_words.push(gi);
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
    let center = (aabb_min + aabb_max) * 0.5;
    let half = (aabb_max - aabb_min) * 0.5;
    let mut box_r2 = 0.0_f32;
    for &p in &pts {
        box_r2 = box_r2.max((Vec3::from(p) - center).length_squared());
    }
    let box_radius = box_r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
    let sphere = compute_sphere_epos14(&pts);
    let cone = compute_normal_cone(&tri_pos, Some(&tri_nrm)).pack_snorm8x4();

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
