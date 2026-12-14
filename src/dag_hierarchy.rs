//! Single-group parallel QEM simplification driver, monotone 4-ULP sphere/error
//! bottom-up DAG construction, strict `<= 8` cluster grouping, and coarse-to-fine
//! reversal with guaranteed 1-cluster root (`groups[0]`).

#[path = "dag_weld.rs"]
pub mod weld;
pub use weld::*;

use super::{
    Quadric, SimplifyWorkspace, can_collapse_topological, eval_collapse_cost, group_level_clusters,
    lock_group_boundaries, refit_normals_fem,
};
use crate::{
    clusters::MAX_GPU_CLUSTER_TRIANGLES,
    dag::{
        ClusterDag, DAG_GROUP_SIZE, DagBuildConfig, DagCluster, DagGroup, DyadicLattice,
        INVALID_GROUP, MAX_CLUSTER_VERTICES, MeshletRaw, build_dag_tiles, build_lod0_meshlets,
        morton_coarse_to_fine_order, morton3d_10bit, pack_dag_cluster_from_meshlet,
        radix_sort_morton,
    },
    geometry::{Bounds, Vertex},
    simd::{self, BoundingSphere, merge_spheres},
};
use glam::Vec3;
use std::{cmp::Reverse, thread};

/// One simplified group's output vertices, coarse clusters, and local simplification error.
pub struct GroupSimplifyOut {
    pub vertices: Vec<Vertex>,
    pub clusters: Vec<MeshletRaw>,
    pub local_error: f32,
}

/// Bundled context for simplifying one cluster group inside a worker thread.
pub struct GroupSimplifyCtx<'a> {
    pub vertices: &'a [Vertex],
    pub pos_remap: &'a [u32],
    pub locked_canon: &'a [bool],
    pub open_canon: &'a [bool],
    pub lattice: &'a DyadicLattice,
    pub cfg: DagBuildConfig,
    pub unlock_all: bool,
    pub target_tris: usize,
}

/// Count distinct live vertex indices referenced by surviving triangles.
#[inline]
pub fn count_live_vertices(ws: &SimplifyWorkspace) -> usize {
    let mut seen = vec![false; ws.local_pos.len()];
    let mut count = 0usize;
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        for &v in &ws.tris[ti] {
            let vu = v as usize;
            if !seen[vu] {
                seen[vu] = true;
                count += 1;
            }
        }
    }
    count
}

/// Simplify one group of clusters (`<= 8` clusters, `<= 1024` tris) using Probabilistic QEM
/// + Hammer-Stroud FEM $L^2$ normal refitting and re-partition into coarse clusters.
pub fn simplify_one_group(
    ws: &mut SimplifyWorkspace,
    group_clusters: &[&MeshletRaw],
    ctx: &GroupSimplifyCtx<'_>,
) -> GroupSimplifyOut {
    let in_tris: usize = group_clusters.iter().map(|c| c.tris.len()).sum();
    let cap = (in_tris * 4).next_power_of_two().max(64);
    let mask = cap - 1;
    ws.g_to_l_keys.clear();
    ws.g_to_l_keys.resize(cap, u32::MAX);
    ws.g_to_l_vals.clear();
    ws.g_to_l_vals.resize(cap, 0);
    ws.local_pos.clear();
    ws.local_nrm.clear();
    ws.local_locked.clear();
    ws.local_open.clear();
    ws.local_rep.clear();
    ws.local_quadrics.clear();
    ws.tris.clear();
    ws.tri_alive.clear();
    ws.tri_fn.clear();
    ws.orig_tris.clear();

    // Map unique group vertices (welded when canonical pos matches & normals agree > 0.95).
    for c in group_clusters {
        for &t in &c.tris {
            let mut lt = [0u32; 3];
            for k in 0..3 {
                let gi = t[k];
                let cv = ctx.pos_remap[gi as usize];
                let v = ctx.vertices[gi as usize];
                let mut h = (cv.wrapping_mul(0x9E37_79B9) as usize) & mask;
                let lv = loop {
                    let k_cur = ws.g_to_l_keys[h];
                    if k_cur == cv {
                        let cand = ws.g_to_l_vals[h];
                        if Vec3::from(v.normal).dot(ws.local_nrm[cand as usize]) > 0.95
                            || ctx.unlock_all
                        {
                            break cand;
                        }
                    } else if k_cur == u32::MAX {
                        let next_idx = ws.local_pos.len();
                        let next = next_idx as u32;
                        ws.g_to_l_keys[h] = cv;
                        ws.g_to_l_vals[h] = next;
                        ws.local_pos.push(Vec3::from(ctx.lattice.snap(v.position)));
                        ws.local_nrm
                            .push(Vec3::from(v.normal).normalize_or(Vec3::Y));
                        ws.local_locked
                            .push(!ctx.unlock_all && ctx.locked_canon[cv as usize]);
                        ws.local_open
                            .push(!ctx.unlock_all && ctx.open_canon[cv as usize]);
                        ws.local_rep.push(next);
                        ws.local_quadrics.push(Quadric::default());
                        if next_idx < ws.local_vtris.len() {
                            ws.local_vtris[next_idx].clear();
                        } else {
                            ws.local_vtris.push(Vec::with_capacity(12));
                        }
                        if next_idx < ws.local_vedges.len() {
                            ws.local_vedges[next_idx].clear();
                        } else {
                            ws.local_vedges.push(Vec::with_capacity(12));
                        }
                        break next;
                    }
                    h = (h + 1) & mask;
                };
                lt[k] = lv;
            }
            if lt[0] == lt[1] || lt[1] == lt[2] || lt[2] == lt[0] {
                continue;
            }
            let ti = ws.tris.len() as u32;
            ws.tris.push(lt);
            ws.orig_tris.push(lt);
            ws.tri_alive.push(true);
            let p0 = ws.local_pos[lt[0] as usize];
            let p1 = ws.local_pos[lt[1] as usize];
            let p2 = ws.local_pos[lt[2] as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            let area2 = cross.length();
            let fnrm = if area2 > 1e-12 {
                cross / area2
            } else {
                Vec3::Y
            };
            ws.tri_fn.push(fnrm);
            let area = f64::from(area2 * 0.5).max(1e-7);
            let q = Quadric::from_plane(fnrm, p0, area, 1e-6);
            for &lv in &lt {
                let lvu = lv as usize;
                ws.local_quadrics[lvu].add_assign(&q);
                ws.local_vtris[lvu].push(ti);
            }
        }
    }

    // Add Garland-Heckbert border penalty planes on open outer perimeter edges.
    for (ti, &t) in ws.tris.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e] as usize, t[(e + 1) % 3] as usize);
            if !ws.local_open[a] || !ws.local_open[b] {
                continue;
            }
            let shared = ws.local_vtris[a]
                .iter()
                .filter(|&&ti2| ws.tris[ti2 as usize].contains(&(b as u32)))
                .count();
            if shared == 1 {
                let pa = ws.local_pos[a];
                let pb = ws.local_pos[b];
                let dir = pb - pa;
                let elen = dir.length();
                if elen > 1e-6 {
                    let perp = dir.cross(ws.tri_fn[ti]).normalize_or_zero();
                    if perp.length_squared() > 0.5 {
                        let bw = f64::from(elen * elen) * 6.0 + 1e-6;
                        let bq = Quadric::from_plane(perp, pa, bw, 0.0);
                        ws.local_quadrics[a].add_assign(&bq);
                        ws.local_quadrics[b].add_assign(&bq);
                    }
                }
            }
        }
    }

    ws.orig_pos.clear();
    ws.orig_pos.extend_from_slice(&ws.local_pos);
    ws.orig_nrm.clear();
    ws.orig_nrm.extend_from_slice(&ws.local_nrm);

    // Collect unique undirected edges, orienting each into 1 canonical collapse direction
    // (halving `ws.edges`, `ws.heap`, and `eval_collapse` calls on symmetric interior edges!).
    ws.edges.clear();
    ws.edge_cost.clear();
    ws.edge_opt.clear();
    ws.edge_err.clear();
    ws.heap.clear();
    for &t in &ws.tris {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            ws.edges.push((a.min(b), a.max(b)));
        }
    }
    ws.edges.sort_unstable();
    ws.edges.dedup();
    let mut e_write = 0usize;
    for read in 0..ws.edges.len() {
        let (lo, hi) = ws.edges[read];
        let (lou, hiu) = (lo as usize, hi as usize);
        if ws.local_locked[lou] && ws.local_locked[hiu] {
            continue;
        }
        let oriented = if ws.local_locked[lou] || (ws.local_open[lou] && !ws.local_open[hiu]) {
            (hi, lo)
        } else {
            (lo, hi)
        };
        ws.edges[e_write] = oriented;
        e_write += 1;
    }
    ws.edges.truncate(e_write);
    ws.edge_cost.resize(ws.edges.len(), f32::INFINITY);
    ws.edge_opt.resize(ws.edges.len(), Vec3::ZERO);
    ws.edge_err.resize(ws.edges.len(), 0.0);

    for (ei, &(u, v)) in ws.edges.iter().enumerate() {
        let ei_u = ei as u32;
        ws.local_vedges[u as usize].push(ei_u);
        ws.local_vedges[v as usize].push(ei_u);
        if let Some((c, p, err)) = eval_collapse_cost(ws, u as usize, v as usize, ctx.lattice) {
            let c_pos = c.max(0.0);
            ws.edge_cost[ei] = c_pos;
            ws.edge_opt[ei] = p;
            ws.edge_err[ei] = err;
            ws.heap.push(Reverse((c_pos.to_bits(), ei_u)));
        }
    }

    let max_t = (ctx.cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_v = (ctx.cfg.max_vertices as usize).clamp(3, MAX_CLUSTER_VERTICES);
    let mut alive_count = ws.tris.len();
    let mut max_err = 0.0_f32;
    let mut dirty_edges: Vec<u32> = Vec::with_capacity(64);

    while alive_count > ctx.target_tris {
        let Some(Reverse((cost_bits, best_ei_u))) = ws.heap.pop() else {
            break;
        };
        let best_ei = best_ei_u as usize;
        if ws.edge_cost[best_ei].to_bits() != cost_bits {
            continue;
        }
        let (u_u, v_u) = ws.edges[best_ei];
        let (u, v) = (u_u as usize, v_u as usize);
        ws.edge_cost[best_ei] = f32::INFINITY;
        if u == v {
            continue;
        }

        // Lazy pop-time exact Link Condition, locked-boundary, and sqrt-free flip validation.
        let p_opt = ws.edge_opt[best_ei];
        let err = ws.edge_err[best_ei];
        if !can_collapse_topological(ws, u, v, p_opt) {
            continue;
        }

        // Execute collapse u -> v!
        max_err = max_err.max(err);
        ws.local_pos[v] = p_opt;
        if !ws.local_locked[v] {
            ws.local_nrm[v] = (ws.local_nrm[v] + ws.local_nrm[u]).normalize_or(ws.local_nrm[v]);
        }
        let qu = ws.local_quadrics[u];
        ws.local_quadrics[v].add_assign(&qu);
        ws.local_rep[u] = v_u;

        // Retarget triangles of u to v; kill degenerate triangles and prune dead entries in `local_vtris[v]`.
        let u_tris = std::mem::take(&mut ws.local_vtris[u]);
        for &ti_u in &u_tris {
            let ti = ti_u as usize;
            if !ws.tri_alive[ti] {
                continue;
            }
            let t = &mut ws.tris[ti];
            for vert in t.iter_mut() {
                if *vert == u_u {
                    *vert = v_u;
                }
            }
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                ws.tri_alive[ti] = false;
                alive_count = alive_count.saturating_sub(1);
            } else {
                let p0 = ws.local_pos[t[0] as usize];
                let p1 = ws.local_pos[t[1] as usize];
                let p2 = ws.local_pos[t[2] as usize];
                ws.tri_fn[ti] = (p1 - p0).cross(p2 - p0).normalize_or(ws.tri_fn[ti]);
            }
        }
        ws.local_vtris[v].retain(|&ti| ws.tri_alive[ti as usize]);
        for &ti_u in &u_tris {
            if ws.tri_alive[ti_u as usize] && !ws.local_vtris[v].contains(&ti_u) {
                ws.local_vtris[v].push(ti_u);
            }
        }
        ws.local_vtris[u] = u_tris;
        ws.local_vtris[u].clear();

        // Retarget incident edges of u -> v, keeping valid orientation toward locked/open endpoints.
        dirty_edges.clear();
        let u_edges = std::mem::take(&mut ws.local_vedges[u]);
        for &ei_u in &u_edges {
            let ei = ei_u as usize;
            let (mut a, mut b) = ws.edges[ei];
            if a == u_u {
                a = v_u;
            }
            if b == u_u {
                b = v_u;
            }
            if a == b {
                ws.edges[ei] = (a, b);
                ws.edge_cost[ei] = f32::INFINITY;
                continue;
            }
            let (au, bu) = (a as usize, b as usize);
            if ws.local_locked[au] || (ws.local_open[au] && !ws.local_open[bu]) {
                std::mem::swap(&mut a, &mut b);
            }
            ws.edges[ei] = (a, b);
            ws.local_vedges[v].push(ei_u);
        }
        ws.local_vedges[u] = u_edges;
        ws.local_vedges[u].clear();

        // Compact `local_vedges[v]` (drop dead self-loops and duplicate undirected edges).
        let mut write = 0usize;
        let vlen = ws.local_vedges[v].len();
        for read in 0..vlen {
            let ei_u = ws.local_vedges[v][read];
            let pair = ws.edges[ei_u as usize];
            if pair.0 == pair.1 {
                ws.edge_cost[ei_u as usize] = f32::INFINITY;
                continue;
            }
            let norm = (pair.0.min(pair.1), pair.0.max(pair.1));
            let mut dup = false;
            for k in 0..write {
                let prev = ws.edges[ws.local_vedges[v][k] as usize];
                if (prev.0.min(prev.1), prev.0.max(prev.1)) == norm {
                    dup = true;
                    break;
                }
            }
            if dup {
                ws.edge_cost[ei_u as usize] = f32::INFINITY;
                ws.edges[ei_u as usize] = (0, 0);
            } else {
                ws.local_vedges[v][write] = ei_u;
                write += 1;
                dirty_edges.push(ei_u);
            }
        }
        ws.local_vedges[v].truncate(write);

        for &ei_u in &dirty_edges {
            let ei = ei_u as usize;
            let (a, b) = ws.edges[ei];
            if a == b {
                ws.edge_cost[ei] = f32::INFINITY;
                continue;
            }
            if let Some((c, p, e)) = eval_collapse_cost(ws, a as usize, b as usize, ctx.lattice) {
                let c_pos = c.max(0.0);
                ws.edge_cost[ei] = c_pos;
                ws.edge_opt[ei] = p;
                ws.edge_err[ei] = e;
                ws.heap.push(Reverse((c_pos.to_bits(), ei_u)));
            } else {
                ws.edge_cost[ei] = f32::INFINITY;
            }
        }
    }

    // Guaranteed single-cluster fit on unconstrained final root merge (`alive <= max_t` AND `verts <= max_v`).
    if ctx.unlock_all && (alive_count > ctx.target_tris || count_live_vertices(ws) > max_v) {
        let mut ranked: Vec<(f32, usize)> = ws
            .tri_alive
            .iter()
            .enumerate()
            .filter_map(|(ti, &a)| {
                if !a {
                    return None;
                }
                let t = ws.tris[ti];
                let p0 = ws.local_pos[t[0] as usize];
                let p1 = ws.local_pos[t[1] as usize];
                let p2 = ws.local_pos[t[2] as usize];
                Some(((p1 - p0).cross(p2 - p0).length() * 0.5, ti))
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cursor = 0usize;
        while cursor < ranked.len()
            && alive_count > 1
            && (alive_count > ctx.target_tris || count_live_vertices(ws) > max_v)
        {
            let ti = ranked[cursor].1;
            cursor += 1;
            ws.tri_alive[ti] = false;
            alive_count = alive_count.saturating_sub(1);
            let t = ws.tris[ti];
            let p0 = ws.local_pos[t[0] as usize];
            let p1 = ws.local_pos[t[1] as usize];
            let p2 = ws.local_pos[t[2] as usize];
            let diam = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
            max_err = max_err.max(diam * 0.6);
        }
    }

    // Zero-allocation Hammer-Stroud FEM L2 normal refitting on surviving unlocked vertices.
    if ctx.cfg.fem_normals {
        refit_normals_fem(ws, max_err);
    }

    // Compact surviving vertices & triangles into output meshlets (`<= max_triangles`, `<= max_vertices`).
    let mut compact_map = vec![u32::MAX; ws.local_pos.len()];
    let mut out_verts = Vec::with_capacity(ws.local_pos.len());
    let mut out_tris = Vec::with_capacity(alive_count);
    let mut min_b = Vec3::INFINITY;
    let mut max_b = Vec3::NEG_INFINITY;
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let t = ws.tris[ti];
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let lv = t[k] as usize;
            let ci = if compact_map[lv] != u32::MAX {
                compact_map[lv]
            } else {
                let id = out_verts.len() as u32;
                compact_map[lv] = id;
                let p = ws.local_pos[lv];
                min_b = min_b.min(p);
                max_b = max_b.max(p);
                out_verts.push(Vertex::new(p, ws.local_nrm[lv].normalize_or(Vec3::Y)));
                id
            };
            nt[k] = ci;
        }
        out_tris.push(nt);
    }

    let inv_ext = Vec3::ONE / (max_b - min_b).max(Vec3::splat(1e-5));
    let mut morton: Vec<(u32, u32)> = out_tris
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let c = (Vec3::from(out_verts[t[0] as usize].position)
                + Vec3::from(out_verts[t[1] as usize].position)
                + Vec3::from(out_verts[t[2] as usize].position))
                * (1.0 / 3.0);
            (morton3d_10bit(c, min_b, inv_ext), i as u32)
        })
        .collect();
    radix_sort_morton(&mut morton);
    let mut out_clusters =
        crate::dag::build_meshlets_slice(&out_verts, &out_tris, &morton, max_t, max_v);
    merge_small_meshlets(&out_verts, &mut out_clusters, max_t, max_v);

    GroupSimplifyOut {
        vertices: out_verts,
        clusters: out_clusters,
        local_error: max_err,
    }
}

/// Bundled level-wide simplification inputs shared across worker threads.
pub struct LevelSimplifyInputs<'a> {
    pub cur_clusters: &'a [MeshletRaw],
    pub level_verts: &'a [Vertex],
    pub pos_remap: &'a [u32],
    pub locked_canon: &'a [bool],
    pub open_canon: &'a [bool],
    pub lattice: &'a DyadicLattice,
    pub cfg: DagBuildConfig,
    pub workers: usize,
    pub max_t: usize,
}

/// Run [`simplify_one_group`] over every group in `groups_idx` across scoped threads.
pub fn simplify_level_groups(
    groups_idx: &[Vec<usize>],
    inp: &LevelSimplifyInputs<'_>,
    unlock_all: bool,
    force_target: Option<usize>,
) -> Vec<GroupSimplifyOut> {
    let mut results: Vec<GroupSimplifyOut> = Vec::with_capacity(groups_idx.len());
    if inp.workers == 1 || groups_idx.len() < 4 {
        let mut ws = SimplifyWorkspace::default();
        for g in groups_idx {
            let refs: Vec<&MeshletRaw> = g.iter().map(|&ci| &inp.cur_clusters[ci]).collect();
            let in_tris: usize = refs.iter().map(|c| c.tris.len()).sum();
            let target_tris = force_target.unwrap_or_else(|| {
                if unlock_all {
                    inp.max_t
                } else {
                    ((in_tris * 38) / 100).max(16)
                }
            });
            let ctx = GroupSimplifyCtx {
                vertices: inp.level_verts,
                pos_remap: inp.pos_remap,
                locked_canon: inp.locked_canon,
                open_canon: inp.open_canon,
                lattice: inp.lattice,
                cfg: inp.cfg,
                unlock_all,
                target_tris,
            };
            results.push(simplify_one_group(&mut ws, &refs, &ctx));
        }
        return results;
    }

    let chunk = groups_idx.len().div_ceil(inp.workers);
    let mut chunk_outs: Vec<Vec<GroupSimplifyOut>> = Vec::with_capacity(inp.workers);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(inp.workers);
        for g_chunk in groups_idx.chunks(chunk) {
            handles.push(s.spawn(move || {
                let mut ws = SimplifyWorkspace::default();
                let mut part = Vec::with_capacity(g_chunk.len());
                for g in g_chunk {
                    let refs: Vec<&MeshletRaw> =
                        g.iter().map(|&ci| &inp.cur_clusters[ci]).collect();
                    let in_tris: usize = refs.iter().map(|c| c.tris.len()).sum();
                    let target_tris = force_target.unwrap_or_else(|| {
                        if unlock_all {
                            inp.max_t
                        } else {
                            ((in_tris * 38) / 100).max(16)
                        }
                    });
                    let ctx = GroupSimplifyCtx {
                        vertices: inp.level_verts,
                        pos_remap: inp.pos_remap,
                        locked_canon: inp.locked_canon,
                        open_canon: inp.open_canon,
                        lattice: inp.lattice,
                        cfg: inp.cfg,
                        unlock_all,
                        target_tris,
                    };
                    part.push(simplify_one_group(&mut ws, &refs, &ctx));
                }
                part
            }));
        }
        for h in handles {
            if let Ok(p) = h.join() {
                chunk_outs.push(p);
            }
        }
    });
    for mut p in chunk_outs {
        results.append(&mut p);
    }
    results
}

/// Intermediate bottom-up group record prior to coarse-to-fine reversal.
pub struct BottomUpGroup {
    pub sphere: BoundingSphere,
    pub error: f32,
    pub lod_level: u16,
    pub clusters: Vec<DagCluster>,
    pub vert_words: Vec<u32>,
    pub local_tris: Vec<u32>,
    pub is_root: bool,
}

/// Build a full watertight multi-level [`ClusterDag`] alongside LOD-0 reordered indices and
/// flat [`crate::clusters::Clusters`] metadata.
pub fn build_cluster_dag(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
) -> (Vec<u32>, crate::clusters::Clusters, ClusterDag) {
    let lattice = DyadicLattice::from_bounds(bounds);
    let (mut cur_clusters, reordered, flat_clusters) =
        build_lod0_meshlets(vertices, indices, bounds, cfg);

    let leaf_clusters = cur_clusters.len() as u32;
    let leaf_triangles = (indices.len() / 3) as u32;
    let mut level_verts: Vec<Vertex> = vertices.to_vec();
    let mut bu_groups: Vec<BottomUpGroup> = Vec::with_capacity(cur_clusters.len() / 4 + 4);
    let mut lod_level = 0u16;
    let max_t = (cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let target_g = (cfg.group_size as usize).clamp(2, DAG_GROUP_SIZE);

    let workers = thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);

    while cur_clusters.len() > 1 {
        let (pos_remap, canon_count) = weld_positions(&level_verts, &lattice);
        let open_canon = detect_open_border_verts(&cur_clusters, &pos_remap, canon_count as usize);
        let groups_idx = group_level_clusters(
            &cur_clusters,
            &pos_remap,
            canon_count as usize,
            bounds,
            target_g,
        );
        let locked_canon =
            lock_group_boundaries(&groups_idx, &cur_clusters, &pos_remap, canon_count as usize);

        // Strict `<= target_g` ensures every `DagGroup` has `cluster_count <= DAG_GROUP_SIZE` (8).
        let is_final_merge = groups_idx.len() == 1 && cur_clusters.len() <= target_g;
        let inp = LevelSimplifyInputs {
            cur_clusters: &cur_clusters,
            level_verts: &level_verts,
            pos_remap: &pos_remap,
            locked_canon: &locked_canon,
            open_canon: &open_canon,
            lattice: &lattice,
            cfg,
            workers,
            max_t,
        };
        let mut results = simplify_level_groups(&groups_idx, &inp, is_final_merge, None);

        // Guarantee monotonic cluster reduction per level while preserving `<= 8` clusters/group!
        let mut next_total_clusters: usize = results.iter().map(|r| r.clusters.len()).sum();
        if !is_final_merge && next_total_clusters >= cur_clusters.len() {
            let agg_target = (max_t / 2).max(8);
            results = simplify_level_groups(&groups_idx, &inp, false, Some(agg_target));
            next_total_clusters = results.iter().map(|r| r.clusters.len()).sum();
            if next_total_clusters >= cur_clusters.len() {
                // Pathological boundary-locked or disconnected case: force each `<= 8`-cluster group
                // down to 1 single coarse cluster (`<= agg_target` tris).
                results = simplify_level_groups(&groups_idx, &inp, true, Some(agg_target));
                next_total_clusters = results.iter().map(|r| r.clusters.len()).sum();
            }
        }

        // Pack member clusters into bottom-up groups (in parallel across workers for large levels)
        // and assemble the next level's vertex/cluster arrays in deterministic group order.
        let prev_bu_len = bu_groups.len();
        let pack_one = |g_idx: &[usize], res: &GroupSimplifyOut| -> BottomUpGroup {
            let mut g_sphere = cur_clusters[g_idx[0]].sphere;
            let mut max_child_err = 0.0_f32;
            let mut vw = Vec::with_capacity(g_idx.len() * 256);
            let mut lt = Vec::with_capacity(g_idx.len() * max_t);
            let mut packed = Vec::with_capacity(g_idx.len());
            for &ci in g_idx {
                let c = &cur_clusters[ci];
                g_sphere = merge_spheres(g_sphere, c.sphere);
                if c.generating_group != INVALID_GROUP {
                    let cg = &bu_groups[c.generating_group as usize];
                    g_sphere = merge_spheres(g_sphere, cg.sphere);
                    max_child_err = max_child_err.max(cg.error);
                }
                let mut dc = pack_dag_cluster_from_meshlet(
                    &level_verts,
                    c,
                    &lattice,
                    cfg.quantize_vertices,
                    &mut vw,
                    &mut lt,
                );
                dc.generating_group = c.generating_group;
                dc.lod_level = lod_level;
                packed.push(dc);
            }
            for oc in &res.clusters {
                g_sphere = merge_spheres(g_sphere, oc.sphere);
            }
            let g_err = (max_child_err * 1.02 + res.local_error + 1e-5).max(max_child_err + 1e-5);
            BottomUpGroup {
                sphere: g_sphere,
                error: g_err,
                lod_level,
                clusters: packed,
                vert_words: vw,
                local_tris: lt,
                is_root: false,
            }
        };

        let mut packed_level: Vec<BottomUpGroup> = Vec::with_capacity(groups_idx.len());
        if workers <= 1 || groups_idx.len() < 16 {
            for (g_idx, res) in groups_idx.iter().zip(&results) {
                packed_level.push(pack_one(g_idx, res));
            }
        } else {
            let chunk = groups_idx.len().div_ceil(workers);
            let mut parts: Vec<Vec<BottomUpGroup>> = Vec::with_capacity(workers);
            let pack_ref = &pack_one;
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for (g_chunk, r_chunk) in groups_idx.chunks(chunk).zip(results.chunks(chunk)) {
                    handles.push(s.spawn(move || {
                        let mut part = Vec::with_capacity(g_chunk.len());
                        for (g_idx, res) in g_chunk.iter().zip(r_chunk) {
                            part.push(pack_ref(g_idx, res));
                        }
                        part
                    }));
                }
                for h in handles {
                    if let Ok(p) = h.join() {
                        parts.push(p);
                    }
                }
            });
            for mut p in parts {
                packed_level.append(&mut p);
            }
        }
        bu_groups.append(&mut packed_level);

        let mut next_verts = Vec::with_capacity(results.iter().map(|r| r.vertices.len()).sum());
        let mut next_clusters = Vec::with_capacity(next_total_clusters);
        for (idx, res) in results.into_iter().enumerate() {
            let bu_gid = (prev_bu_len + idx) as u32;
            let v_base = next_verts.len() as u32;
            next_verts.extend_from_slice(&res.vertices);
            for mut oc in res.clusters {
                for t in &mut oc.tris {
                    t[0] += v_base;
                    t[1] += v_base;
                    t[2] += v_base;
                }
                oc.generating_group = bu_gid;
                next_clusters.push(oc);
            }
        }

        level_verts = next_verts;
        cur_clusters = next_clusters;
        lod_level += 1;
        if lod_level >= 24 {
            break;
        }
    }

    // Emit the pinned 1-cluster root group (`is_root = true`, `error = f32::MAX`).
    {
        let mut vw = Vec::new();
        let mut lt = Vec::new();
        let mut packed = Vec::with_capacity(cur_clusters.len());
        let mut r_sphere = cur_clusters.first().map_or(
            BoundingSphere::new(bounds.center, bounds.half_size.length()),
            |c| c.sphere,
        );
        for c in &cur_clusters {
            r_sphere = merge_spheres(r_sphere, c.sphere);
            if c.generating_group != INVALID_GROUP {
                r_sphere = merge_spheres(r_sphere, bu_groups[c.generating_group as usize].sphere);
            }
            let mut dc = pack_dag_cluster_from_meshlet(
                &level_verts,
                c,
                &lattice,
                cfg.quantize_vertices,
                &mut vw,
                &mut lt,
            );
            dc.generating_group = c.generating_group;
            dc.lod_level = lod_level;
            packed.push(dc);
        }
        bu_groups.push(BottomUpGroup {
            sphere: r_sphere,
            error: f32::MAX,
            lod_level,
            clusters: packed,
            vert_words: vw,
            local_tris: lt,
            is_root: true,
        });
    }

    // Order coarse-to-fine with intra-level 30-bit 3D Morton sorting so `groups[0]` is ALWAYS the
    // pinned 1-cluster root, `parent_gid < child_gid`, and 32-group tiles have tight 3D bounds.
    let ng = bu_groups.len();
    let bu_spheres: Vec<BoundingSphere> = bu_groups.iter().map(|g| g.sphere).collect();
    let bu_levels: Vec<u16> = bu_groups.iter().map(|g| g.lod_level).collect();
    let (order, old_to_new) = morton_coarse_to_fine_order(&bu_spheres, &bu_levels, bounds);
    let remap_gid = |old: u32| -> u32 {
        if old == INVALID_GROUP {
            INVALID_GROUP
        } else {
            old_to_new[old as usize]
        }
    };

    let total_clusters: usize = bu_groups.iter().map(|g| g.clusters.len()).sum();
    let total_vw: usize = bu_groups.iter().map(|g| g.vert_words.len()).sum();
    let total_lt: usize = bu_groups.iter().map(|g| g.local_tris.len()).sum();
    let mut final_groups = Vec::with_capacity(ng);
    let mut final_clusters = Vec::with_capacity(total_clusters);
    let mut final_vw = Vec::with_capacity(total_vw);
    let mut final_lt = Vec::with_capacity(total_lt);
    let mut max_child_error = 0.0_f32;
    let mut bu_slots: Vec<Option<BottomUpGroup>> = bu_groups.into_iter().map(Some).collect();

    for (new_gid, &old_idx) in order.iter().enumerate() {
        let Some(bu) = bu_slots[old_idx].take() else {
            continue;
        };
        let first_cluster = final_clusters.len() as u32;
        let vw_base = final_vw.len() as u32;
        let lt_base = final_lt.len() as u32;
        final_vw.extend_from_slice(&bu.vert_words);
        final_lt.extend_from_slice(&bu.local_tris);

        for mut c in bu.clusters {
            c.storage_group = new_gid as u32;
            c.generating_group = remap_gid(c.generating_group);
            c.vert_word_offset += vw_base;
            c.tri_offset += lt_base;
            final_clusters.push(c);
        }
        if !bu.is_root && bu.error < 1e29 {
            max_child_error = max_child_error.max(bu.error);
        }
        final_groups.push(DagGroup {
            sphere: bu.sphere,
            error: bu.error,
            lod_level: bu.lod_level,
            cluster_count: (final_clusters.len() as u32 - first_cluster) as u16,
            first_cluster,
            vert_word_offset: vw_base,
            vert_word_count: bu.vert_words.len() as u32,
            tri_offset: lt_base,
            tri_count: bu.local_tris.len() as u32,
            parents: [INVALID_GROUP; 4],
            parent_count: 0,
        });
    }

    // Populate `parents: [u32; 4]` on every child group from all coarser clusters referencing it.
    for c in &final_clusters {
        let child = c.generating_group;
        let parent = c.storage_group;
        if child != INVALID_GROUP && (child as usize) < final_groups.len() {
            let cg = &mut final_groups[child as usize];
            let pc = cg.parent_count as usize;
            if !cg.parents[..pc].contains(&parent) && pc < 4 {
                cg.parents[pc] = parent;
                cg.parent_count = (pc + 1) as u8;
            }
        }
    }

    let tiles = build_dag_tiles(&final_groups, &final_clusters);
    let dag = ClusterDag {
        lattice,
        clusters: final_clusters,
        groups: final_groups,
        tiles,
        vert_words: final_vw,
        local_tris: final_lt,
        max_child_error,
        max_lod: lod_level,
        leaf_clusters,
        leaf_triangles,
    };
    let _ = simd::level();
    (reordered, flat_clusters, dag)
}
