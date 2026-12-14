//! Stage 3 offline watertight cluster DAG builder: parallel 30-bit Morton radix sort,
//! adjacency-aware meshlet construction (`<= 128` tris, `<= 256` verts), 21-bit dyadic
//! crack-free cluster quantization (`12 B/vert`), coarse-to-fine `G = 8` hierarchy with
//! 1-cluster root guarantee, and 64-group macro-BVH tiles.

use crate::{
    clusters::{Clusters, GpuClusterDesc, MAX_GPU_CLUSTER_TRIANGLES},
    geometry::{Bounds, Vertex},
    simd::{
        self, BoundingSphere, compute_normal_cone, compute_sphere_epos14, merge_spheres,
        oct_decode_snorm16x2, oct_encode_snorm16x2,
    },
};
use glam::Vec3;
use std::thread;

#[path = "dag_simplify.rs"]
pub mod simplify;
pub use simplify::*;

/// Target number of sibling clusters merged into one simplification group (`G = 8`).
pub const DAG_GROUP_SIZE: usize = 8;
/// Maximum unique vertices per meshlet (`<= 256 < 512 = 2^9`).
pub const MAX_CLUSTER_VERTICES: usize = 256;
/// Number of consecutive coarse-to-fine groups covered by one macro-BVH [`DagTile`].
pub const DAG_TILE_GROUPS: usize = 64;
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
    /// Distinct coarser parent groups that contain clusters generated by this group (`<= 4`).
    pub parents: [u32; 4],
    pub parent_count: u8,
}

/// 64-group macro-BVH tile for O(1) frustum and LOD-error pruning on the GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct DagTile {
    pub sphere: BoundingSphere,
    pub aabb_center: [f32; 3],
    pub aabb_half: [f32; 3],
    /// Maximum `DagGroup::error` across all groups in this tile (`f32::MAX` when tile holds root).
    pub max_group_error: f32,
    pub group_start: u32,
    pub group_count: u32,
}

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
}

impl ClusterDag {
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

/// One raw meshlet produced during LOD-0 or coarse re-partitioning.
#[derive(Clone, Debug)]
pub struct MeshletRaw {
    pub tris: Vec<[u32; 3]>,
    pub center: Vec3,
    pub sphere: BoundingSphere,
    pub box_radius: f32,
    pub cone: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub generating_group: u32,
}

/// Partition a slice of Morton-ordered triangles into connected, bounded meshlets
/// (`<= max_tris`, `<= max_verts`) using local CSR adjacency and frontier scoring.
pub fn build_meshlets_slice(
    vertices: &[Vertex],
    triangles: &[[u32; 3]],
    tri_ids: &[(u32, u32)],
    max_tris: usize,
    max_verts: usize,
) -> Vec<MeshletRaw> {
    let nt = tri_ids.len();
    if nt == 0 {
        return Vec::new();
    }
    let max_tris = max_tris.clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_verts = max_verts.clamp(3, MAX_CLUSTER_VERTICES);

    // Map global vertices appearing in this slice to dense local IDs via open-addressed table.
    let cap = (nt * 3).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut ht_key = vec![u32::MAX; cap];
    let mut ht_val = vec![0u32; cap];
    let mut local_tris = Vec::with_capacity(nt);
    let mut vert_deg = Vec::with_capacity(nt);
    let mut local_to_global = Vec::with_capacity(nt);

    for &(_, tid) in tri_ids {
        let t = triangles[tid as usize];
        let mut lt = [0u32; 3];
        for k in 0..3 {
            let gv = t[k];
            let mut h = (gv.wrapping_mul(0x9E37_79B9) as usize) & mask;
            loop {
                let k_cur = ht_key[h];
                if k_cur == gv {
                    let lv = ht_val[h];
                    lt[k] = lv;
                    vert_deg[lv as usize] += 1;
                    break;
                }
                if k_cur == u32::MAX {
                    let lv = local_to_global.len() as u32;
                    ht_key[h] = gv;
                    ht_val[h] = lv;
                    local_to_global.push(gv);
                    vert_deg.push(1u32);
                    lt[k] = lv;
                    break;
                }
                h = (h + 1) & mask;
            }
        }
        local_tris.push(lt);
    }

    let nv = local_to_global.len();
    let mut csr_off = vec![0u32; nv + 1];
    for v in 0..nv {
        csr_off[v + 1] = csr_off[v] + vert_deg[v];
    }
    let mut csr_cur = csr_off[..nv].to_vec();
    let mut csr_adj = vec![0u32; nt * 3];
    for (ti, &[a, b, c]) in local_tris.iter().enumerate() {
        for v in [a as usize, b as usize, c as usize] {
            let p = csr_cur[v] as usize;
            csr_cur[v] = (p + 1) as u32;
            csr_adj[p] = ti as u32;
        }
    }

    let mut used = vec![false; nt];
    let mut v_stamp = vec![0u32; nv];
    let mut f_stamp = vec![0u32; nt];
    let mut stamp = 0u32;
    let mut frontier = Vec::with_capacity(max_tris * 3);
    let mut out = Vec::with_capacity(nt.div_ceil(max_tris) + 2);
    let mut seed_cursor = 0usize;
    let mut scratch_pts = Vec::with_capacity(max_verts);
    let mut scratch_tpos = Vec::with_capacity(max_tris);
    let mut scratch_tnrm = Vec::with_capacity(max_tris);

    while seed_cursor < nt {
        while seed_cursor < nt && used[seed_cursor] {
            seed_cursor += 1;
        }
        if seed_cursor >= nt {
            break;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            v_stamp.fill(0);
            f_stamp.fill(0);
            stamp = 1;
        }
        let cur_stamp = stamp;
        frontier.clear();
        let mut m_tris = Vec::with_capacity(max_tris);
        let mut m_vcount = 0usize;
        let mut min_p = Vec3::INFINITY;
        let mut max_p = Vec3::NEG_INFINITY;
        let mut centroid_sum = Vec3::ZERO;
        scratch_pts.clear();
        scratch_tpos.clear();
        scratch_tnrm.clear();

        let mut cur = seed_cursor;
        loop {
            used[cur] = true;
            let lt = local_tris[cur];
            let gt = [
                local_to_global[lt[0] as usize],
                local_to_global[lt[1] as usize],
                local_to_global[lt[2] as usize],
            ];
            m_tris.push(gt);
            let mut tc = Vec3::ZERO;
            let mut tp = [[0.0_f32; 3]; 3];
            let mut tn = [[0.0_f32; 3]; 3];
            for k in 0..3 {
                let lv = lt[k] as usize;
                let gv = vertices[gt[k] as usize];
                let p = Vec3::from(gv.position);
                tp[k] = gv.position;
                tn[k] = gv.normal;
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                tc += p;
                if v_stamp[lv] != cur_stamp {
                    v_stamp[lv] = cur_stamp;
                    m_vcount += 1;
                    scratch_pts.push(gv.position);
                    let s = csr_off[lv] as usize;
                    let e = csr_off[lv + 1] as usize;
                    // Skip pathological hub vertices to keep growth O(1).
                    if e - s <= 24 {
                        for &nb in &csr_adj[s..e] {
                            let nbu = nb as usize;
                            if !used[nbu] && f_stamp[nbu] != cur_stamp {
                                f_stamp[nbu] = cur_stamp;
                                frontier.push(nbu);
                            }
                        }
                    }
                }
            }
            scratch_tpos.push(tp);
            scratch_tnrm.push(tn);
            centroid_sum += tc * (1.0 / 3.0);
            if m_tris.len() >= max_tris {
                break;
            }
            let cur_center = centroid_sum / (m_tris.len() as f32);
            let mut best_pos = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut i = 0usize;
            while i < frontier.len() {
                let cand = frontier[i];
                if used[cand] {
                    frontier.swap_remove(i);
                    continue;
                }
                let clt = local_tris[cand];
                let mut shared = 0usize;
                for &lv in &clt {
                    if v_stamp[lv as usize] == cur_stamp {
                        shared += 1;
                    }
                }
                let added = 3 - shared;
                if m_vcount + added > max_verts {
                    i += 1;
                    continue;
                }
                let p0 = Vec3::from(vertices[local_to_global[clt[0] as usize] as usize].position);
                let dist_sq = p0.distance_squared(cur_center);
                let score =
                    (shared as f32) * 4.0 + if shared == 3 { 8.0 } else { 0.0 } - dist_sq * 0.05;
                if score > best_score {
                    best_score = score;
                    best_pos = Some(i);
                }
                i += 1;
            }
            if let Some(pos) = best_pos {
                cur = frontier.swap_remove(pos);
            } else {
                // Spatial lookahead in Morton order when disconnected inside this slice.
                let mut next_cand = None;
                let end_scan = (seed_cursor + 128).min(nt);
                for (scan, &u) in used.iter().enumerate().take(end_scan).skip(seed_cursor) {
                    if u {
                        continue;
                    }
                    let clt = local_tris[scan];
                    let mut shared = 0usize;
                    for &lv in &clt {
                        if v_stamp[lv as usize] == cur_stamp {
                            shared += 1;
                        }
                    }
                    if m_vcount + (3 - shared) <= max_verts {
                        next_cand = Some(scan);
                        break;
                    }
                }
                if let Some(nc) = next_cand
                    && m_tris.len() * 4 < max_tris * 3
                {
                    cur = nc;
                } else {
                    break;
                }
            }
        }
        let center = (min_p + max_p) * 0.5;
        let mut box_r2 = 0.0_f32;
        for &p in &scratch_pts {
            box_r2 = box_r2.max((Vec3::from(p) - center).length_squared());
        }
        let box_radius = box_r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
        let sphere = compute_sphere_epos14(&scratch_pts);
        let cone = compute_normal_cone(&scratch_tpos, Some(&scratch_tnrm)).pack_snorm8x4();
        out.push(MeshletRaw {
            tris: m_tris,
            center,
            sphere,
            box_radius,
            cone,
            aabb_min: min_p,
            aabb_max: max_p,
            generating_group: INVALID_GROUP,
        });
    }
    out
}

/// Build LOD-0 meshlets in parallel across scoped threads, plus compatible flat [`Clusters`]
/// streams for CPU picking, software rendering, and cluster bounds queries.
pub fn build_lod0_meshlets(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
) -> (Vec<MeshletRaw>, Vec<u32>, Clusters) {
    let triangles = indices.as_chunks::<3>().0;
    let nt = triangles.len();
    let min_b = bounds.center - bounds.half_size;
    let extent = (bounds.half_size * 2.0).max(Vec3::splat(1e-5));
    let inv_extent = Vec3::ONE / extent;

    let mut morton = vec![(0u32, 0u32); nt];
    let workers = if nt >= 16_384 {
        thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)
    } else {
        1
    };
    if workers == 1 {
        for (i, t) in triangles.iter().enumerate() {
            let c = (Vec3::from(vertices[t[0] as usize].position)
                + Vec3::from(vertices[t[1] as usize].position)
                + Vec3::from(vertices[t[2] as usize].position))
                * (1.0 / 3.0);
            morton[i] = (morton3d_10bit(c, min_b, inv_extent), i as u32);
        }
    } else {
        let chunk = nt.div_ceil(workers);
        thread::scope(|s| {
            for (w_idx, dst) in morton.chunks_mut(chunk).enumerate() {
                let start = w_idx * chunk;
                let src = &triangles[start..start + dst.len()];
                s.spawn(move || {
                    for (j, t) in src.iter().enumerate() {
                        let c = (Vec3::from(vertices[t[0] as usize].position)
                            + Vec3::from(vertices[t[1] as usize].position)
                            + Vec3::from(vertices[t[2] as usize].position))
                            * (1.0 / 3.0);
                        dst[j] = (morton3d_10bit(c, min_b, inv_extent), (start + j) as u32);
                    }
                });
            }
        });
    }
    radix_sort_morton(&mut morton);

    let max_tris = (cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_verts = (cfg.max_vertices as usize).clamp(3, MAX_CLUSTER_VERTICES);
    // Split Morton stream into L2-cache-resident spatial windows (`slice_target = 8192` tris)
    // inside each parallel worker so per-thread hash/CSR tables stay < 256 KB.
    let slice_target = (max_tris * 64).max(4096);
    let mut meshlets = if workers == 1 || nt <= slice_target {
        let mut all = Vec::with_capacity(nt.div_ceil(max_tris) + 8);
        for sub in morton.chunks(slice_target) {
            all.extend(build_meshlets_slice(
                vertices, triangles, sub, max_tris, max_verts,
            ));
        }
        all
    } else {
        let chunk = nt.div_ceil(workers).max(slice_target);
        let mut parts: Vec<Vec<MeshletRaw>> = Vec::with_capacity(workers);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for slice in morton.chunks(chunk) {
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(slice.len().div_ceil(max_tris) + 8);
                    for sub in slice.chunks(slice_target) {
                        local.extend(build_meshlets_slice(
                            vertices, triangles, sub, max_tris, max_verts,
                        ));
                    }
                    local
                }));
            }
            for h in handles {
                if let Ok(p) = h.join() {
                    parts.push(p);
                }
            }
        });
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut p in parts {
            all.append(&mut p);
        }
        all
    };

    // Pack LOD-0 reordered indices + flat `Clusters` reusing parallel-computed spheres & cones.
    let mut reordered = Vec::with_capacity(indices.len());
    let mut clusters = Clusters::with_capacities(meshlets.len(), nt);
    let mut vert_stamp = vec![0u32; vertices.len()];
    let mut vert_local = vec![0u16; vertices.len()];
    let mut stamp = 0u32;

    for m in &mut meshlets {
        let first = reordered.len() as u32;
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            vert_stamp.fill(0);
            stamp = 1;
        }
        let cur_stamp = stamp;
        let vert_offset = clusters.local_verts.len() as u32;
        let tri_offset = clusters.local_tris.len() as u32;
        let mut local_count = 0u32;

        for &tri in &m.tris {
            let mut lv = [0u32; 3];
            for k in 0..3 {
                let gi = tri[k] as usize;
                reordered.push(tri[k]);
                if vert_stamp[gi] != cur_stamp {
                    vert_stamp[gi] = cur_stamp;
                    vert_local[gi] = local_count as u16;
                    clusters.local_verts.push(tri[k]);
                    local_count += 1;
                }
                lv[k] = u32::from(vert_local[gi]);
            }
            clusters
                .local_tris
                .push(lv[0] | (lv[1] << 9) | (lv[2] << 18));
        }
        let center = (m.aabb_min + m.aabb_max) * 0.5;
        let half = (m.aabb_max - m.aabb_min) * 0.5;

        clusters
            .ranges
            .push([first, reordered.len() as u32 - first]);
        clusters.cx.push(center.x);
        clusters.cy.push(center.y);
        clusters.cz.push(center.z);
        clusters.hx.push(half.x);
        clusters.hy.push(half.y);
        clusters.hz.push(half.z);
        clusters.spheres.push(m.sphere);
        clusters.cones.push(m.cone);
        clusters.gpu_clusters.push(GpuClusterDesc {
            center: center.to_array(),
            radius: m.box_radius,
            half: half.to_array(),
            cone: m.cone,
            vert_offset,
            vert_count: local_count,
            tri_offset,
            tri_count: m.tris.len() as u32,
        });
    }

    (meshlets, reordered, clusters)
}

/// Build 64-group macro-BVH [`DagTile`] records from finalized coarse-to-fine groups and clusters.
pub fn build_dag_tiles(groups: &[DagGroup], clusters: &[DagCluster]) -> Vec<DagTile> {
    let mut tiles = Vec::with_capacity(groups.len().div_ceil(DAG_TILE_GROUPS));
    let mut start = 0usize;
    while start < groups.len() {
        let end = (start + DAG_TILE_GROUPS).min(groups.len());
        let mut sphere = groups[start].sphere;
        let mut max_err = groups[start].error;
        let mut aabb_min = Vec3::INFINITY;
        let mut aabb_max = Vec3::NEG_INFINITY;
        for g in &groups[start..end] {
            sphere = merge_spheres(sphere, g.sphere);
            if g.error > max_err {
                max_err = g.error;
            }
            let cs = g.first_cluster as usize;
            let ce = cs + g.cluster_count as usize;
            for c in &clusters[cs..ce] {
                let cc = Vec3::from(c.center);
                let ch = Vec3::from(c.half);
                aabb_min = aabb_min.min(cc - ch);
                aabb_max = aabb_max.max(cc + ch);
            }
        }
        if !aabb_min.is_finite() {
            aabb_min = Vec3::ZERO;
            aabb_max = Vec3::ZERO;
        }
        tiles.push(DagTile {
            sphere,
            aabb_center: ((aabb_min + aabb_max) * 0.5).to_array(),
            aabb_half: ((aabb_max - aabb_min) * 0.5).to_array(),
            max_group_error: max_err,
            group_start: start as u32,
            group_count: (end - start) as u32,
        });
        start = end;
    }
    tiles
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
