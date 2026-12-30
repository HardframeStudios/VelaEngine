//! Cache-resident LOD-0 meshlet builder with reusable per-worker scratch buffers,
//! core-count-deterministic fixed Morton slicing, and persistent worker pool dispatch.

use crate::{
    clusters::{Clusters, GpuClusterDesc, MAX_GPU_CLUSTER_TRIANGLES},
    dag::{
        DagBuildConfig, INVALID_GROUP, MAX_CLUSTER_VERTICES, TriOrder, morton3d_10bit,
        radix_sort_morton,
    },
    geometry::{Bounds, Vertex},
    simd::{BoundingSphere, compute_packed_normal_cone, compute_sphere_epos14},
};
use glam::{Vec3, Vec3A};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One raw meshlet produced during LOD-0 or coarse re-partitioning.
#[derive(Clone, Debug)]
pub struct MeshletRaw {
    pub tris: Vec<[u32; 3]>,
    /// Original triangle indices corresponding 1:1 with `tris` for LOD-0 meshlets.
    pub source_tris: Vec<u32>,
    pub center: Vec3,
    pub sphere: BoundingSphere,
    pub box_radius: f32,
    pub cone: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub generating_group: u32,
    /// Points of the source on its faces, in the order of the faces.
    #[cfg(feature = "asset-light")]
    pub samples: Vec<super::LightSample>,
}

/// Reusable per-worker scratch buffers for [`build_meshlets_slice_with_scratch`] (zero per-call heap churn).
#[derive(Default)]
pub struct MeshletScratch {
    pub spatial_faces: Vec<SpatialFace>,
    /// Copy of one leaf while it is permuted into vertex-reuse order.
    pub leaf_faces: Vec<SpatialFace>,
    /// Workspace for the triangle order inside each spatial leaf.
    pub tri_order: TriOrder,
    pub ht_key: Vec<u32>,
    pub ht_val: Vec<u32>,
    pub local_tris: Vec<[u32; 3]>,
    pub vert_deg: Vec<u32>,
    pub local_to_global: Vec<u32>,
    pub csr_off: Vec<u32>,
    pub csr_cur: Vec<u32>,
    pub csr_adj: Vec<u32>,
    pub used: Vec<bool>,
    pub v_stamp: Vec<u32>,
    pub f_stamp: Vec<u32>,
    pub frontier: Vec<usize>,
    pub scratch_pts: Vec<[f32; 3]>,
    pub scratch_tpos: Vec<[[f32; 3]; 3]>,
    pub scratch_tnrm: Vec<[[f32; 3]; 3]>,
}

/// Disjoint output slot pointer for parallel deterministic Morton slice collection.
pub struct SliceOutPtr {
    pub ptr: *mut Vec<MeshletRaw>,
    pub len: usize,
}

// SAFETY: Each slice index `si in 0..len` is claimed at most once via atomic `fetch_add`.
unsafe impl Sync for SliceOutPtr {}

impl SliceOutPtr {
    /// Store the meshlets built for slice `si`.
    ///
    /// # Safety
    /// `si < self.len` and no other thread accesses slot `si`.
    #[inline]
    pub unsafe fn write_slot(&self, si: usize, value: Vec<MeshletRaw>) {
        // SAFETY: Upheld by caller.
        unsafe {
            *self.ptr.add(si) = value;
        }
    }
}

/// Disjoint output pointer for parallel Morton code generation.
pub struct MortonPtr {
    pub ptr: *mut (u32, u32),
    pub len: usize,
}

// SAFETY: Each worker `wid` writes exclusively to its disjoint `[start..end)` range.
unsafe impl Sync for MortonPtr {}

impl MortonPtr {
    /// Fill Morton keys for triangles `start..end`.
    ///
    /// # Safety
    /// `start <= end <= self.len` and no other thread accesses `start..end`.
    #[inline]
    pub unsafe fn fill_range(
        &self,
        vertices: &[Vertex],
        triangles: &[[u32; 3]],
        min_b: Vec3,
        inv_extent: Vec3,
        start: usize,
        end: usize,
    ) {
        // SAFETY: Upheld by caller.
        let dst = unsafe { core::slice::from_raw_parts_mut(self.ptr.add(start), end - start) };
        for (j, t) in triangles[start..end].iter().enumerate() {
            let c = (Vec3::from(vertices[t[0] as usize].position)
                + Vec3::from(vertices[t[1] as usize].position)
                + Vec3::from(vertices[t[2] as usize].position))
                * (1.0 / 3.0);
            dst[j] = (morton3d_10bit(c, min_b, inv_extent), (start + j) as u32);
        }
    }
}

/// Partition a slice of Morton-ordered triangles into connected, bounded meshlets
/// (`<= max_tris`, `<= max_verts`) using local CSR adjacency and frontier scoring,
/// reusing all intermediate buffers inside `scratch`.
pub fn build_meshlets_slice_with_scratch(
    scratch: &mut MeshletScratch,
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

    let cap = (nt * 3).next_power_of_two().max(16);
    let mask = cap - 1;
    scratch.ht_key.clear();
    scratch.ht_key.resize(cap, u32::MAX);
    scratch.ht_val.clear();
    scratch.ht_val.resize(cap, 0);
    scratch.local_tris.clear();
    scratch.local_tris.reserve(nt);
    scratch.vert_deg.clear();
    scratch.vert_deg.reserve(nt);
    scratch.local_to_global.clear();
    scratch.local_to_global.reserve(nt);

    let mut slice_min = Vec3::INFINITY;
    let mut slice_max = Vec3::NEG_INFINITY;
    for &(_, tid) in tri_ids {
        let t = triangles[tid as usize];
        let mut lt = [0u32; 3];
        for k in 0..3 {
            let gv = t[k];
            let mut h = (gv.wrapping_mul(0x9E37_79B9) as usize) & mask;
            loop {
                let k_cur = scratch.ht_key[h];
                if k_cur == gv {
                    let lv = scratch.ht_val[h];
                    lt[k] = lv;
                    scratch.vert_deg[lv as usize] += 1;
                    break;
                }
                if k_cur == u32::MAX {
                    let lv = scratch.local_to_global.len() as u32;
                    scratch.ht_key[h] = gv;
                    scratch.ht_val[h] = lv;
                    scratch.local_to_global.push(gv);
                    scratch.vert_deg.push(1u32);
                    let p = Vec3::from(vertices[gv as usize].position);
                    slice_min = slice_min.min(p);
                    slice_max = slice_max.max(p);
                    lt[k] = lv;
                    break;
                }
                h = (h + 1) & mask;
            }
        }
        scratch.local_tris.push(lt);
    }

    let inv_scale_sq = 1.0 / (slice_max - slice_min).length_squared().max(1e-12);
    let nv = scratch.local_to_global.len();
    scratch.csr_off.clear();
    scratch.csr_off.resize(nv + 1, 0);
    for v in 0..nv {
        scratch.csr_off[v + 1] = scratch.csr_off[v] + scratch.vert_deg[v];
    }
    scratch.csr_cur.clear();
    scratch.csr_cur.extend_from_slice(&scratch.csr_off[..nv]);
    scratch.csr_adj.clear();
    scratch.csr_adj.resize(nt * 3, 0);
    for (ti, &[a, b, c]) in scratch.local_tris.iter().enumerate() {
        for v in [a as usize, b as usize, c as usize] {
            let p = scratch.csr_cur[v] as usize;
            scratch.csr_cur[v] = (p + 1) as u32;
            scratch.csr_adj[p] = ti as u32;
        }
    }

    scratch.used.clear();
    scratch.used.resize(nt, false);
    scratch.v_stamp.clear();
    scratch.v_stamp.resize(nv, 0);
    scratch.f_stamp.clear();
    scratch.f_stamp.resize(nt, 0);
    let mut stamp = 0u32;
    scratch.frontier.clear();
    if scratch.frontier.capacity() < max_tris * 3 {
        scratch.frontier.reserve(max_tris * 3);
    }
    let mut out = Vec::with_capacity(nt.div_ceil(max_tris) + 2);
    let mut seed_cursor = 0usize;

    while seed_cursor < nt {
        while seed_cursor < nt && scratch.used[seed_cursor] {
            seed_cursor += 1;
        }
        if seed_cursor >= nt {
            break;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            scratch.v_stamp.fill(0);
            scratch.f_stamp.fill(0);
            stamp = 1;
        }
        let cur_stamp = stamp;
        scratch.frontier.clear();
        let mut m_tris = Vec::with_capacity(max_tris);
        let mut m_src_tris = Vec::with_capacity(max_tris);
        let mut m_vcount = 0usize;
        let mut min_p = Vec3::INFINITY;
        let mut max_p = Vec3::NEG_INFINITY;
        let mut centroid_sum = Vec3::ZERO;
        scratch.scratch_pts.clear();
        scratch.scratch_tpos.clear();
        scratch.scratch_tnrm.clear();

        let mut cur = seed_cursor;
        loop {
            scratch.used[cur] = true;
            let lt = scratch.local_tris[cur];
            let gt = [
                scratch.local_to_global[lt[0] as usize],
                scratch.local_to_global[lt[1] as usize],
                scratch.local_to_global[lt[2] as usize],
            ];
            m_tris.push(gt);
            m_src_tris.push(tri_ids[cur].1);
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
                if scratch.v_stamp[lv] != cur_stamp {
                    scratch.v_stamp[lv] = cur_stamp;
                    m_vcount += 1;
                    scratch.scratch_pts.push(gv.position);
                    let s = scratch.csr_off[lv] as usize;
                    let e = scratch.csr_off[lv + 1] as usize;
                    if e - s <= 24 {
                        for &nb in &scratch.csr_adj[s..e] {
                            let nbu = nb as usize;
                            if !scratch.used[nbu] && scratch.f_stamp[nbu] != cur_stamp {
                                scratch.f_stamp[nbu] = cur_stamp;
                                scratch.frontier.push(nbu);
                            }
                        }
                    }
                }
            }
            scratch.scratch_tpos.push(tp);
            scratch.scratch_tnrm.push(tn);
            centroid_sum += tc * (1.0 / 3.0);
            if m_tris.len() >= max_tris {
                break;
            }
            let cur_center = centroid_sum / (m_tris.len() as f32);
            let mut best_pos = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut i = 0usize;
            while i < scratch.frontier.len() {
                let cand = scratch.frontier[i];
                if scratch.used[cand] {
                    scratch.frontier.swap_remove(i);
                    continue;
                }
                let clt = scratch.local_tris[cand];
                let mut shared = 0usize;
                for &lv in &clt {
                    if scratch.v_stamp[lv as usize] == cur_stamp {
                        shared += 1;
                    }
                }
                let added = 3 - shared;
                if m_vcount + added > max_verts {
                    i += 1;
                    continue;
                }
                let p0 = Vec3::from(
                    vertices[scratch.local_to_global[clt[0] as usize] as usize].position,
                );
                // Scale-invariant normalized distance term so meshlets are invariant to mesh scale.
                let dist_sq_norm = p0.distance_squared(cur_center) * inv_scale_sq;
                let score = (shared as f32) * 4.0 + if shared == 3 { 8.0 } else { 0.0 }
                    - dist_sq_norm * 16.0;
                if score > best_score {
                    best_score = score;
                    best_pos = Some(i);
                }
                i += 1;
            }
            if let Some(pos) = best_pos {
                cur = scratch.frontier.swap_remove(pos);
            } else {
                let mut next_cand = None;
                let end_scan = (seed_cursor + 128).min(nt);
                for (scan, &u) in scratch
                    .used
                    .iter()
                    .enumerate()
                    .take(end_scan)
                    .skip(seed_cursor)
                {
                    if u {
                        continue;
                    }
                    let clt = scratch.local_tris[scan];
                    let mut shared = 0usize;
                    for &lv in &clt {
                        if scratch.v_stamp[lv as usize] == cur_stamp {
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
        for &p in &scratch.scratch_pts {
            box_r2 = box_r2.max((Vec3::from(p) - center).length_squared());
        }
        let box_radius = box_r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
        let sphere = compute_sphere_epos14(&scratch.scratch_pts);
        let cone = compute_packed_normal_cone(&scratch.scratch_tpos, Some(&scratch.scratch_tnrm));
        out.push(MeshletRaw {
            tris: m_tris,
            source_tris: m_src_tris,
            center,
            sphere,
            box_radius,
            cone,
            aabb_min: min_p,
            aabb_max: max_p,
            generating_group: INVALID_GROUP,
            #[cfg(feature = "asset-light")]
            samples: Vec::new(),
        });
    }
    out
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
    let mut scratch = MeshletScratch::default();
    build_meshlets_slice_with_scratch(
        &mut scratch,
        vertices,
        triangles,
        tri_ids,
        max_tris,
        max_verts,
    )
}

/// One triangle centroid plus its original ID, packed into 16 bytes.
#[derive(Clone, Copy)]
pub struct SpatialFace {
    pub center: Vec3,
    pub source: u32,
}

/// Bisect on the longest physical axis, at a multiple of the triangle
/// budget. Only the final leaf can be short. Unlike taking consecutive
/// Morton runs this does not bridge discontinuities in the space-filling curve.
pub fn partition_faces(faces: &mut [SpatialFace], budget: usize) {
    partition_by_center(faces, budget, |face| &face.center);
}

/// Split flat clusters and DAG leaves with the same tie order and leaf boundaries.
pub fn partition_by_center<T>(faces: &mut [T], budget: usize, center: impl Fn(&T) -> &Vec3 + Copy) {
    let budget = budget.max(1);
    if faces.len() <= budget {
        return;
    }
    // Independent SIMD accumulators break the min/max dependency chain
    // without padding the 16-byte centroid + source records.
    let (blocks, tail) = faces.as_chunks::<4>();
    let mut lo = [Vec3A::INFINITY; 4];
    let mut hi = [Vec3A::NEG_INFINITY; 4];
    for block in blocks {
        for lane in 0..4 {
            let p = Vec3A::from(*center(&block[lane]));
            lo[lane] = lo[lane].min(p);
            hi[lane] = hi[lane].max(p);
        }
    }
    let mut min = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
    let mut max = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
    for face in tail {
        let p = Vec3A::from(*center(face));
        min = min.min(p);
        max = max.max(p);
    }
    let span = max - min;
    let mid = faces.len().div_ceil(budget) / 2 * budget;
    // Choose the coordinate once per split, not on every comparison.
    if span.x >= span.y && span.x >= span.z {
        faces.select_nth_unstable_by(mid, |a, b| center(a).x.total_cmp(&center(b).x));
    } else if span.y >= span.z {
        faces.select_nth_unstable_by(mid, |a, b| center(a).y.total_cmp(&center(b).y));
    } else {
        faces.select_nth_unstable_by(mid, |a, b| center(a).z.total_cmp(&center(b).z));
    }
    let (left, right) = faces.split_at_mut(mid);
    if left.len() > budget {
        partition_by_center(left, budget, center);
    }
    if right.len() > budget {
        partition_by_center(right, budget, center);
    }
}

/// Pack spatial leaves directly. A leaf of disconnected or split-normal
/// faces can exceed the vertex limit; use the adjacency builder for just
/// that leaf instead of splitting all leaves at the worst-case 3 verts/tri.
pub fn spatial_meshlets(
    scratch: &mut MeshletScratch,
    vertices: &[Vertex],
    triangles: &[[u32; 3]],
    ids: &[(u32, u32)],
    max_tris: usize,
    max_verts: usize,
) -> Vec<MeshletRaw> {
    let max_tris = max_tris.clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_verts = max_verts.clamp(3, MAX_CLUSTER_VERTICES);
    let mut faces = std::mem::take(&mut scratch.spatial_faces);
    faces.clear();
    faces.reserve(ids.len());
    let face = |source: u32| {
        let [a, b, c] =
            triangles[source as usize].map(|i| Vec3::from(vertices[i as usize].position));
        SpatialFace {
            center: (a + b + c) * (1.0 / 3.0),
            source,
        }
    };
    if ids.len() <= max_tris {
        // A single leaf needs no split. Emit it in vertex-reuse order directly,
        // without allocating and copying a second leaf to apply the permutation.
        let order = scratch
            .tri_order
            .grow(ids.iter().map(|&(_, source)| triangles[source as usize]));
        faces.extend(order.iter().map(|&i| face(ids[usize::from(i)].1)));
    } else {
        faces.extend(ids.iter().map(|&(_, source)| face(source)));
        partition_faces(&mut faces, max_tris);
        // Partitioning scrambles triangles inside a leaf. Their order is also the
        // base index buffer, so restore vertex reuse for every draw.
        scratch.leaf_faces.clear();
        scratch.leaf_faces.reserve(max_tris);
        for leaf in faces.chunks_mut(max_tris) {
            scratch.leaf_faces.clear();
            scratch.leaf_faces.extend_from_slice(leaf);
            let order = scratch
                .tri_order
                .grow(leaf.iter().map(|f| triangles[f.source as usize]));
            for (dst, &src) in leaf.iter_mut().zip(order) {
                *dst = scratch.leaf_faces[usize::from(src)];
            }
        }
    }
    let mut out = Vec::with_capacity(ids.len().div_ceil(max_tris));
    let mut keys = [u32::MAX; MAX_CLUSTER_VERTICES * 2];
    scratch.scratch_pts.clear();
    scratch.scratch_tpos.clear();
    scratch.scratch_tnrm.clear();
    scratch.scratch_pts.reserve(max_verts);
    scratch.scratch_tpos.reserve(max_tris);
    scratch.scratch_tnrm.reserve(max_tris);
    'leaves: for leaf in faces.chunks(max_tris) {
        keys.fill(u32::MAX);
        scratch.scratch_pts.clear();
        scratch.scratch_tpos.clear();
        scratch.scratch_tnrm.clear();
        let mut lo = Vec3::INFINITY;
        let mut hi = Vec3::NEG_INFINITY;
        for face in leaf {
            let tri = triangles[face.source as usize];
            let v = tri.map(|i| vertices[i as usize]);
            scratch.scratch_tpos.push(v.map(|v| v.position));
            scratch.scratch_tnrm.push(v.map(|v| v.normal));
            for (id, vertex) in tri.into_iter().zip(v) {
                let mut h = (id.wrapping_mul(0x9E37_79B9) >> (32 - keys.len().ilog2())) as usize;
                while keys[h] != u32::MAX && keys[h] != id {
                    h = (h + 1) & (keys.len() - 1);
                }
                if keys[h] == id {
                    continue;
                }
                if scratch.scratch_pts.len() == max_verts {
                    let mut subset = [(0, 0); MAX_GPU_CLUSTER_TRIANGLES];
                    for (dst, src) in subset.iter_mut().zip(leaf) {
                        dst.1 = src.source;
                    }
                    out.extend(build_meshlets_slice_with_scratch(
                        scratch,
                        vertices,
                        triangles,
                        &subset[..leaf.len()],
                        max_tris,
                        max_verts,
                    ));
                    continue 'leaves;
                }
                keys[h] = id;
                scratch.scratch_pts.push(vertex.position);
                let p = Vec3::from(vertex.position);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let center = (lo + hi) * 0.5;
        let r2 = scratch
            .scratch_pts
            .iter()
            .map(|&p| Vec3::from(p).distance_squared(center))
            .fold(0.0, f32::max);
        out.push(MeshletRaw {
            tris: leaf.iter().map(|f| triangles[f.source as usize]).collect(),
            source_tris: leaf.iter().map(|f| f.source).collect(),
            center,
            box_radius: r2.sqrt() * (1.0 + 4.0 * f32::EPSILON),
            sphere: compute_sphere_epos14(&scratch.scratch_pts),
            cone: compute_packed_normal_cone(&scratch.scratch_tpos, Some(&scratch.scratch_tnrm)),
            aabb_min: lo,
            aabb_max: hi,
            generating_group: INVALID_GROUP,
            #[cfg(feature = "asset-light")]
            samples: Vec::new(),
        });
    }
    scratch.spatial_faces = faces;
    out
}

/// [`radix_sort_morton`] on several workers: split the pairs by the top byte
/// of their 30-bit key, keeping their order, then sort every bucket on its
/// own. A bucket fits the second-level cache, where the scattered writes of a
/// radix pass over the whole list each miss it.
pub fn sort_morton(items: &mut Vec<(u32, u32)>, workers: usize) {
    const BUCKETS: usize = 256;
    const SHIFT: u32 = 22;
    if workers <= 1 || items.len() < 1 << 16 {
        return radix_sort_morton(items);
    }
    let chunk = items.len().div_ceil(workers);
    let chunks: Vec<&[(u32, u32)]> = items.chunks(chunk).collect();
    let split = crate::workers::parallel_map(chunks.len(), workers, |at| {
        let mut counts = [0u32; BUCKETS];
        for &(key, _) in chunks[at] {
            counts[(key >> SHIFT) as usize & (BUCKETS - 1)] += 1;
        }
        let mut buckets: Vec<Vec<(u32, u32)>> = counts
            .iter()
            .map(|&count| Vec::with_capacity(count as usize))
            .collect();
        for &item in chunks[at] {
            buckets[(item.0 >> SHIFT) as usize & (BUCKETS - 1)].push(item);
        }
        buckets
    });
    let sorted = crate::workers::parallel_map(BUCKETS, workers, |bucket| {
        let total = split.iter().map(|buckets| buckets[bucket].len()).sum();
        let mut pairs = Vec::with_capacity(total);
        for buckets in &split {
            pairs.extend_from_slice(&buckets[bucket]);
        }
        radix_sort_morton(&mut pairs);
        pairs
    });
    let slices: Vec<&[(u32, u32)]> = sorted.iter().map(Vec::as_slice).collect();
    *items = crate::workers::parallel_concat(&slices, workers);
}

/// The flat streams of one run of LOD-0 meshlets: packed on any worker, then
/// appended in meshlet order.
pub struct Lod0Part {
    /// Every corner of every triangle, as a vertex of the geometry.
    pub reordered: Vec<u32>,
    /// The vertices of each meshlet in order of first use.
    pub local_verts: Vec<u32>,
    /// Three 9-bit indices into the meshlet's vertices per triangle.
    pub local_tris: Vec<u32>,
    /// Vertices of each meshlet.
    pub vert_counts: Vec<u32>,
}

impl Lod0Part {
    /// Meshlets per unit of parallel work.
    pub const CHUNK: usize = 256;
    /// Slots of the table that numbers a meshlet's vertices: a power of two
    /// well above the 384 corners of a full meshlet.
    pub const SLOTS: usize = 1024;

    /// Pack the first [`Self::CHUNK`] of `meshlets`. The table of one meshlet
    /// stays in the first-level cache, where one stamp per vertex of the
    /// geometry does not.
    pub fn pack(meshlets: &[MeshletRaw]) -> Self {
        let chunk = &meshlets[..meshlets.len().min(Self::CHUNK)];
        let tris: usize = chunk.iter().map(|m| m.tris.len()).sum();
        let mut part = Self {
            reordered: Vec::with_capacity(tris * 3),
            local_verts: Vec::with_capacity(tris * 2),
            local_tris: Vec::with_capacity(tris),
            vert_counts: Vec::with_capacity(chunk.len()),
        };
        let mut keys = [u32::MAX; Self::SLOTS];
        let mut locals = [0u16; Self::SLOTS];
        for m in chunk {
            keys.fill(u32::MAX);
            let mut count = 0u16;
            for tri in &m.tris {
                part.reordered.extend_from_slice(tri);
                let local = tri.map(|id| {
                    let mut slot = (id.wrapping_mul(0x9E37_79B9) >> 22) as usize;
                    while keys[slot] != u32::MAX && keys[slot] != id {
                        slot = (slot + 1) & (Self::SLOTS - 1);
                    }
                    if keys[slot] == u32::MAX {
                        keys[slot] = id;
                        locals[slot] = count;
                        part.local_verts.push(id);
                        count += 1;
                    }
                    u32::from(locals[slot])
                });
                part.local_tris
                    .push(local[0] | (local[1] << 9) | (local[2] << 18));
            }
            part.vert_counts.push(u32::from(count));
        }
        part
    }
}

/// Build LOD-0 meshlets in parallel across persistent workers using fixed core-count-independent
/// Morton slices, plus compatible flat [`Clusters`] streams for CPU picking and bounds queries.
pub fn build_lod0_meshlets(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
) -> (Vec<MeshletRaw>, Vec<u32>, Clusters) {
    let triangles = indices.as_chunks::<3>().0;
    let nt = triangles.len();
    let min_b = bounds.center - bounds.half_size;
    let extent = (bounds.half_size * 2.0).max(Vec3::splat(1e-12));
    // Preserve physical aspect ratio: normalizing each axis independently
    // turns a shallow heightfield into a fragmented stack of Morton slabs.
    let inv_extent = Vec3::splat(extent.max_element().recip());

    let mut morton = vec![(0u32, 0u32); nt];
    let workers = if nt >= 16_384 {
        crate::workers::cpu_count()
    } else {
        1
    };
    if workers <= 1 {
        for (i, t) in triangles.iter().enumerate() {
            let c = (Vec3::from(vertices[t[0] as usize].position)
                + Vec3::from(vertices[t[1] as usize].position)
                + Vec3::from(vertices[t[2] as usize].position))
                * (1.0 / 3.0);
            morton[i] = (morton3d_10bit(c, min_b, inv_extent), i as u32);
        }
    } else {
        let chunk = nt.div_ceil(workers);
        let active = nt.div_ceil(chunk).min(workers);
        let mptr = MortonPtr {
            ptr: morton.as_mut_ptr(),
            len: nt,
        };
        crate::workers::parallel_workers(active, |wid| {
            let start = wid * chunk;
            let end = (start + chunk).min(nt);
            if start < end {
                // SAFETY: `[start..end)` ranges are pairwise disjoint across `wid in 0..active`.
                unsafe {
                    mptr.fill_range(vertices, triangles, min_b, inv_extent, start, end);
                }
            }
        });
    }
    sort_morton(&mut morton, workers);

    let max_tris = (cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_verts = (cfg.max_vertices as usize).clamp(3, MAX_CLUSTER_VERTICES);
    // Fixed L2-cache-resident spatial slices (`slice_target = 8192` tris): guarantees bit-identical
    // LOD-0 meshlets and downstream DAG regardless of CPU core count!
    let slice_target = (max_tris * 64).max(4096);
    let num_slices = nt.div_ceil(slice_target);
    let meshlets = if workers <= 1 || num_slices <= 1 {
        let mut scratch = MeshletScratch::default();
        let mut all = Vec::with_capacity(nt.div_ceil(max_tris) + 8);
        for sub in morton.chunks(slice_target) {
            all.extend(spatial_meshlets(
                &mut scratch,
                vertices,
                triangles,
                sub,
                max_tris,
                max_verts,
            ));
        }
        all
    } else {
        let mut slice_outs: Vec<Vec<MeshletRaw>> = (0..num_slices).map(|_| Vec::new()).collect();
        let out_ptr = SliceOutPtr {
            ptr: slice_outs.as_mut_ptr(),
            len: num_slices,
        };
        let cursor = AtomicUsize::new(0);
        let active = workers.min(num_slices);
        crate::workers::parallel_workers(active, |_wid| {
            let mut scratch = MeshletScratch::default();
            loop {
                let si = cursor.fetch_add(1, Ordering::Relaxed);
                if si >= num_slices {
                    break;
                }
                let start = si * slice_target;
                let end = (start + slice_target).min(nt);
                let built = spatial_meshlets(
                    &mut scratch,
                    vertices,
                    triangles,
                    &morton[start..end],
                    max_tris,
                    max_verts,
                );
                // SAFETY: Each `si` is claimed once by `cursor.fetch_add`.
                unsafe {
                    out_ptr.write_slot(si, built);
                }
            }
        });
        let total: usize = slice_outs.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut part in slice_outs {
            all.append(&mut part);
        }
        all
    };

    // Pack LOD-0 reordered indices + flat `Clusters` reusing parallel-computed spheres & cones.
    let parts =
        crate::workers::parallel_map(meshlets.len().div_ceil(Lod0Part::CHUNK), workers, |at| {
            Lod0Part::pack(&meshlets[at * Lod0Part::CHUNK..])
        });
    let concat = |stream: fn(&Lod0Part) -> &[u32]| {
        let slices: Vec<&[u32]> = parts.iter().map(stream).collect();
        crate::workers::parallel_concat(&slices, workers)
    };
    let reordered = concat(|part| &part.reordered);
    let sources: Vec<&[u32]> = meshlets.iter().map(|m| m.source_tris.as_slice()).collect();
    let source_tris = crate::workers::parallel_concat_arc(&sources, workers);
    let mut clusters = Clusters::with_capacities(meshlets.len(), 0);
    clusters.local_verts = concat(|part| &part.local_verts);
    clusters.local_tris = concat(|part| &part.local_tris);
    let (mut first, mut vert_offset, mut tri_offset) = (0u32, 0u32, 0u32);
    for (part, chunk) in parts.iter().zip(meshlets.chunks(Lod0Part::CHUNK)) {
        for (m, &vert_count) in chunk.iter().zip(&part.vert_counts) {
            let tri_count = m.tris.len() as u32;
            let Bounds {
                center,
                half_size: half,
            } = Bounds::from_min_max(m.aabb_min, m.aabb_max);

            clusters.ranges.push([first, tri_count * 3]);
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
                vert_count,
                tri_offset,
                tri_count,
            });
            first += tri_count * 3;
            vert_offset += vert_count;
            tri_offset += tri_count;
        }
    }
    clusters.source_triangles = Some(source_tris);

    (meshlets, reordered, clusters)
}
