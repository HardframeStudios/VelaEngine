//! Parallel L2-cache-resident 64-shard dyadic position welding and open-border edge detection.
//! Eliminates single-threaded multi-hundred-megabyte DRAM hash tables on multi-million-triangle
//! meshes while preserving exact canonical equivalence and zero per-shard heap churn.

use crate::{
    dag::{DyadicLattice, MeshletRaw},
    geometry::Vertex,
    simd::{compute_normal_cone, compute_sphere_epos14},
    workers::parallel_map,
};
use glam::Vec3;

pub const WELD_SHARDS: usize = 64;

/// Sharded quantized vertex buckets produced by one parallel worker (`(vert_idx, q_pos)`).
pub type WeldShardBuckets = Vec<Vec<(u32, [u32; 3])>>;
/// The duplicates of a run of shards: `(vert_idx, first vert_idx at its position)`.
pub type WeldDuplicates = Vec<(u32, u32)>;

/// Open-addressed position weld over snapped `[u32; 3]` dyadic coordinates (`O(V)` linear time),
/// sharded across 64 L2-resident buckets in parallel for large vertex counts (`>= 32,768`).
///
/// Returns the canonical id of every vertex and a bound above all ids. An id
/// is only a label, equal for equal positions and ascending with the first
/// vertex at a position: the sharded path uses the index of that vertex, so
/// the vertices of a cluster have ids as close to each other as their
/// indices, and the per-id tables of a level are read nearly in order.
pub fn weld_positions(vertices: &[Vertex], lattice: &DyadicLattice) -> (Vec<u32>, u32) {
    let nv = vertices.len();
    if nv == 0 {
        return (Vec::new(), 0);
    }
    if nv < 32_768 {
        return weld_positions_small(vertices, lattice);
    }
    let workers = crate::workers::cpu_count();
    if workers <= 1 {
        return weld_positions_small(vertices, lattice);
    }

    // Phase A: quantize and shard `(vert_idx, q)` into 64 hash buckets in parallel.
    let chunk = nv.div_ceil(workers);
    let chunks: Vec<&[Vertex]> = vertices.chunks(chunk).collect();
    let worker_buckets: Vec<WeldShardBuckets> = parallel_map(chunks.len(), workers, |w_idx| {
        let v_slice = chunks[w_idx];
        let base = w_idx * chunk;
        let per = (v_slice.len() / WELD_SHARDS).saturating_add(16);
        let mut buckets: Vec<Vec<(u32, [u32; 3])>> =
            (0..WELD_SHARDS).map(|_| Vec::with_capacity(per)).collect();
        for (j, v) in v_slice.iter().enumerate() {
            let q = lattice.quantize(v.position);
            let h = q[0].wrapping_mul(0x9E37_79B1)
                ^ q[1].wrapping_mul(0x85EB_CA77)
                ^ q[2].wrapping_mul(0xC2B2_AE3D);
            let shard = ((h >> 26) as usize) & (WELD_SHARDS - 1);
            buckets[shard].push(((base + j) as u32, q));
        }
        buckets
    });

    // Phase B: deduplicate each shard in parallel inside a reusable L2-resident open-addressed table.
    // Buckets hold ascending vertex indices and are read in worker order, so
    // the first vertex stored for a position is its lowest.
    let shards_per_worker = WELD_SHARDS.div_ceil(workers);
    let wb_ref = &worker_buckets;

    let duplicates: Vec<WeldDuplicates> = parallel_map(workers, workers, |w_idx| {
        let s_start = w_idx * shards_per_worker;
        let s_end = (s_start + shards_per_worker).min(WELD_SHARDS);
        let mut keys: Vec<[u32; 3]> = Vec::new();
        let mut firsts: Vec<u32> = Vec::new();
        let mut out = Vec::new();
        for sh in s_start..s_end {
            let total: usize = wb_ref.iter().map(|wb| wb[sh].len()).sum();
            if total == 0 {
                continue;
            }
            let cap = (total * 2).next_power_of_two().max(64);
            let mask = cap - 1;
            keys.clear();
            keys.resize(cap, [u32::MAX; 3]);
            firsts.clear();
            firsts.resize(cap, 0);
            for wb in wb_ref {
                for &(vi, q) in &wb[sh] {
                    let mut h = (q[0]
                        .wrapping_mul(0x9E37_79B1)
                        .wrapping_add(q[1].wrapping_mul(0x85EB_CA77))
                        .wrapping_add(q[2].wrapping_mul(0xC2B2_AE3D))
                        as usize)
                        & mask;
                    loop {
                        if keys[h] == q {
                            out.push((vi, firsts[h]));
                            break;
                        }
                        if keys[h][0] == u32::MAX {
                            keys[h] = q;
                            firsts[h] = vi;
                            break;
                        }
                        h = (h + 1) & mask;
                    }
                }
            }
        }
        out
    });

    let mut remap: Vec<u32> = (0..nv as u32).collect();
    for &(vi, first) in duplicates.iter().flatten() {
        remap[vi as usize] = first;
    }
    (remap, nv as u32)
}

pub fn weld_positions_small(vertices: &[Vertex], lattice: &DyadicLattice) -> (Vec<u32>, u32) {
    weld_position_keys(vertices, |v| lattice.quantize(v.position))
}

/// The full-precision stream never snaps LOD 0. Keep distinct input positions
/// distinct so a boundary wedge always matches its exact leaf counterpart.
pub fn weld_positions_exact(vertices: &[Vertex]) -> (Vec<u32>, u32) {
    weld_position_keys(vertices, |v| {
        v.position.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
    })
}

/// Weld by a deterministic finite-position key (`u32::MAX` is reserved).
pub fn weld_position_keys(
    vertices: &[Vertex],
    key: impl Fn(&Vertex) -> [u32; 3],
) -> (Vec<u32>, u32) {
    let nv = vertices.len();
    let cap = (nv * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut keys = vec![[u32::MAX; 3]; cap];
    let mut vals = vec![0u32; cap];
    let mut remap = vec![0u32; nv];
    let mut unique = 0u32;

    for (i, v) in vertices.iter().enumerate() {
        let q = key(v);
        let hash = q[0]
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(q[1].wrapping_mul(0x85EB_CA77))
            .wrapping_add(q[2].wrapping_mul(0xC2B2_AE3D));
        let mut h = (hash ^ (hash >> 16)) as usize & mask;
        loop {
            if keys[h] == q {
                remap[i] = vals[h];
                break;
            }
            if keys[h][0] == u32::MAX {
                keys[h] = q;
                vals[h] = unique;
                remap[i] = unique;
                unique += 1;
                break;
            }
            h = (h + 1) & mask;
        }
    }
    (remap, unique)
}

/// Detect edges with one distinct opposite vertex, including reversed copies of a border face,
/// sharded across 64 L2-resident buckets in parallel for large triangle counts (`>= 16,384`).
///
/// `degrees` counts the clusters at every canonical vertex
/// ([`ClusterCanon::degrees`]). An edge with an end that only one cluster
/// uses exists in that cluster alone, which settles it without the shards:
/// only the edges between two shared vertices, about the outline of each
/// cluster, are compared across clusters.
pub fn detect_open_border_verts(
    clusters: &[MeshletRaw],
    pos_remap: &[u32],
    degrees: &[u32],
) -> Vec<bool> {
    let canon_count = degrees.len();
    let total_tris: usize = clusters.iter().map(|c| c.tris.len()).sum();
    if total_tris == 0 || canon_count == 0 {
        return vec![false; canon_count];
    }
    if total_tris < 16_384 {
        return detect_open_border_small(clusters, pos_remap, canon_count, total_tris);
    }
    let workers = crate::workers::cpu_count();
    if workers <= 1 || clusters.len() < workers {
        return detect_open_border_small(clusters, pos_remap, canon_count, total_tris);
    }

    // Phase A: resolve the edges of each cluster in a table that stays in the
    // first-level cache. A closed edge between shared vertices is passed on
    // with `u32::MAX` for its opposite, which no later copy can reopen.
    let chunk = clusters.len().div_ceil(workers);
    let chunks: Vec<&[MeshletRaw]> = clusters.chunks(chunk).collect();
    let worker_out = parallel_map(chunks.len(), workers, |w_idx| {
        let c_slice = chunks[w_idx];
        let est = (c_slice.len() * 96 / WELD_SHARDS).saturating_add(32);
        let mut buckets: Vec<Vec<[u32; 3]>> =
            (0..WELD_SHARDS).map(|_| Vec::with_capacity(est)).collect();
        let mut open_verts = Vec::with_capacity(c_slice.len() * 2);
        let mut keys: Vec<u64> = Vec::new();
        let mut opposites: Vec<u32> = Vec::new();
        let mut used: Vec<u32> = Vec::with_capacity(3 * 128);
        for c in c_slice {
            let cap = (c.tris.len() * 6).next_power_of_two().max(64);
            if keys.len() < cap {
                keys.resize(cap, u64::MAX);
                opposites.resize(cap, 0);
            }
            let mask = keys.len() - 1;
            for &t in &c.tris {
                let cs = [
                    pos_remap[t[0] as usize],
                    pos_remap[t[1] as usize],
                    pos_remap[t[2] as usize],
                ];
                for e in 0..3 {
                    let (a, b) = (cs[e], cs[(e + 1) % 3]);
                    let opposite = cs[(e + 2) % 3];
                    if a == b || a == opposite || b == opposite {
                        continue;
                    }
                    let k = (u64::from(a.min(b)) << 32) | u64::from(a.max(b));
                    let mut h = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & mask;
                    loop {
                        let cur = keys[h];
                        if cur == k {
                            if opposites[h] != opposite {
                                opposites[h] = u32::MAX;
                            }
                            break;
                        }
                        if cur == u64::MAX {
                            keys[h] = k;
                            opposites[h] = opposite;
                            used.push(h as u32);
                            break;
                        }
                        h = (h + 1) & mask;
                    }
                }
            }
            for h in used.drain(..) {
                let (k, opposite) = (keys[h as usize], opposites[h as usize]);
                keys[h as usize] = u64::MAX;
                let (a, b) = ((k >> 32) as u32, k as u32);
                if degrees[a as usize] >= 2 && degrees[b as usize] >= 2 {
                    let sh = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize)
                        & (WELD_SHARDS - 1);
                    buckets[sh].push([a, b, opposite]);
                } else if opposite != u32::MAX {
                    open_verts.extend([a, b]);
                }
            }
        }
        (buckets, open_verts)
    });
    let worker_buckets: Vec<&Vec<Vec<[u32; 3]>>> =
        worker_out.iter().map(|(buckets, _)| buckets).collect();

    // Phase B: track distinct opposite vertices per shard in reusable L2-resident tables.
    let shards_per_worker = WELD_SHARDS.div_ceil(workers);
    let wb_ref = &worker_buckets;
    let open_lists: Vec<Vec<u32>> = parallel_map(workers, workers, |w_idx| {
        let s_start = w_idx * shards_per_worker;
        let s_end = (s_start + shards_per_worker).min(WELD_SHARDS);
        let mut edge_key: Vec<u64> = Vec::new();
        let mut edge_opp: Vec<u32> = Vec::new();
        let mut open_verts = Vec::with_capacity(1024);
        for sh in s_start..s_end {
            let total: usize = wb_ref.iter().map(|wb| wb[sh].len()).sum();
            if total == 0 {
                continue;
            }
            // Each interior edge appears twice; cap >= ~1.5x unique edges stays < 2 MB in L2!
            let cap = (total.div_ceil(2) * 3).next_power_of_two().max(64);
            let mask = cap - 1;
            edge_key.clear();
            edge_key.resize(cap, u64::MAX);
            edge_opp.clear();
            edge_opp.resize(cap, u32::MAX);
            for wb in wb_ref {
                for &[a, b, opposite] in &wb[sh] {
                    let k = (u64::from(a) << 32) | u64::from(b);
                    let mut h = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & mask;
                    loop {
                        let cur = edge_key[h];
                        if cur == k {
                            if edge_opp[h] != opposite {
                                edge_opp[h] = u32::MAX;
                            }
                            break;
                        }
                        if cur == u64::MAX {
                            edge_key[h] = k;
                            edge_opp[h] = opposite;
                            break;
                        }
                        h = (h + 1) & mask;
                    }
                }
            }
            for (idx, &k) in edge_key.iter().enumerate() {
                if k != u64::MAX && edge_opp[idx] != u32::MAX {
                    open_verts.push((k >> 32) as u32);
                    open_verts.push((k & 0xFFFF_FFFF) as u32);
                }
            }
        }
        open_verts
    });

    let mut is_open = vec![false; canon_count];
    let local = worker_out.iter().map(|(_, open_verts)| open_verts);
    for &v in open_lists.iter().chain(local).flatten() {
        if (v as usize) < canon_count {
            is_open[v as usize] = true;
        }
    }
    is_open
}

pub fn detect_open_border_small(
    clusters: &[MeshletRaw],
    pos_remap: &[u32],
    canon_count: usize,
    total_tris: usize,
) -> Vec<bool> {
    let cap = (total_tris * 6).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut edge_key = vec![u64::MAX; cap];
    let mut edge_opp = vec![u32::MAX; cap];

    for c in clusters {
        for &t in &c.tris {
            let cs = [
                pos_remap[t[0] as usize],
                pos_remap[t[1] as usize],
                pos_remap[t[2] as usize],
            ];
            for e in 0..3 {
                let (a, b) = (cs[e], cs[(e + 1) % 3]);
                let opposite = cs[(e + 2) % 3];
                if a == b || a == opposite || b == opposite {
                    continue;
                }
                let k = (u64::from(a.min(b)) << 32) | u64::from(a.max(b));
                let mut h = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
                loop {
                    if edge_key[h] == k {
                        if edge_opp[h] != opposite {
                            edge_opp[h] = u32::MAX;
                        }
                        break;
                    }
                    if edge_key[h] == u64::MAX {
                        edge_key[h] = k;
                        edge_opp[h] = opposite;
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

    let mut is_open = vec![false; canon_count];
    for (idx, &k) in edge_key.iter().enumerate() {
        if k != u64::MAX && edge_opp[idx] != u32::MAX {
            let a = (k >> 32) as usize;
            let b = (k & 0xFFFF_FFFF) as usize;
            if a < canon_count {
                is_open[a] = true;
            }
            if b < canon_count {
                is_open[b] = true;
            }
        }
    }
    is_open
}

/// Merge small trailing/pocket fragment meshlets (`tris <= max_tris / 2`) into spatially closest
/// sibling meshlets when both `max_tris` and `max_verts` budgets allow, eliminating 20-tri slivers
/// so each `G = 8` group reduces cleanly into `3..=4` dense coarse clusters.
pub fn merge_small_meshlets(
    vertices: &[Vertex],
    out: &mut Vec<MeshletRaw>,
    max_tris: usize,
    max_verts: usize,
) {
    if out.len() <= 1 {
        return;
    }
    let mut i = out.len();
    while i > 1 {
        i -= 1;
        let src_len = out[i].tris.len();
        if src_len == 0 || src_len > max_tris / 2 {
            continue;
        }
        let src_center = out[i].center;
        let mut best_dst = None;
        let mut best_d2 = f32::INFINITY;
        for (j, dst) in out.iter().enumerate().take(i) {
            if dst.tris.len() + src_len > max_tris {
                continue;
            }
            if (dst.tris.len() + src_len) * 3 > max_verts {
                // Quick exact unique-vertex check when worst-case 3*tris exceeds max_verts.
                let mut seen = Vec::with_capacity(max_verts + 1);
                for &t in dst.tris.iter().chain(out[i].tris.iter()) {
                    for &v in &t {
                        if !seen.contains(&v) {
                            seen.push(v);
                        }
                    }
                }
                if seen.len() > max_verts {
                    continue;
                }
            }
            let d2 = dst.center.distance_squared(src_center);
            if d2 < best_d2 {
                best_d2 = d2;
                best_dst = Some(j);
            }
        }
        if let Some(j) = best_dst {
            let src = out.remove(i);
            let dst = &mut out[j];
            dst.tris.extend_from_slice(&src.tris);
            dst.source_tris.extend_from_slice(&src.source_tris);
            let mut min_p = Vec3::INFINITY;
            let mut max_p = Vec3::NEG_INFINITY;
            let mut pts = Vec::with_capacity(dst.tris.len() * 3);
            let mut tpos = Vec::with_capacity(dst.tris.len());
            let mut tnrm = Vec::with_capacity(dst.tris.len());
            for &t in &dst.tris {
                let mut tp = [[0.0_f32; 3]; 3];
                let mut tn = [[0.0_f32; 3]; 3];
                for k in 0..3 {
                    let v = vertices[t[k] as usize];
                    let p = Vec3::from(v.position);
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                    pts.push(v.position);
                    tp[k] = v.position;
                    tn[k] = v.normal;
                }
                tpos.push(tp);
                tnrm.push(tn);
            }
            let center = (min_p + max_p) * 0.5;
            let mut r2 = 0.0_f32;
            for &p in &pts {
                r2 = r2.max((Vec3::from(p) - center).length_squared());
            }
            dst.aabb_min = min_p;
            dst.aabb_max = max_p;
            dst.center = center;
            dst.box_radius = r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
            dst.sphere = compute_sphere_epos14(&pts);
            dst.cone = compute_normal_cone(&tpos, Some(&tnrm)).pack_snorm8x4();
        }
    }
}
