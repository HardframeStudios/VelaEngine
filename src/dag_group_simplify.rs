//! Single-group coupled seam-wedge QEM simplification, disconnected foliage component pruning,
//! zero-churn compaction, and coarse meshlet emission.

use super::super::{
    Quadric, SheetTally, SimplifyWorkspace, can_collapse_topological_scaled, collect_edges,
    collect_wedge_ring, find_rep, queue_collapse, refit_normals_fem,
};
use crate::{
    clusters::MAX_GPU_CLUSTER_TRIANGLES,
    dag::{DagBuildConfig, DyadicLattice, MAX_CLUSTER_VERTICES, MeshletRaw, spatial_meshlets},
    geometry::Vertex,
};
use glam::Vec3;

/// One simplified group's output vertices, coarse clusters, and local simplification error.
pub struct GroupSimplifyOut {
    #[cfg(feature = "textured-geometry")]
    pub uvs: Vec<[f32; 2]>,
    pub vertices: Vec<Vertex>,
    pub clusters: Vec<MeshletRaw>,
    pub local_error: f32,
}

/// Bundled context for simplifying one cluster group inside a worker thread.
pub struct GroupSimplifyCtx<'a> {
    #[cfg(feature = "textured-geometry")]
    pub uvs: Option<&'a [[f32; 2]]>,
    pub vertices: &'a [Vertex],
    pub pos_remap: &'a [u32],
    pub locked_canon: &'a [bool],
    pub open_canon: &'a [bool],
    pub lattice: &'a DyadicLattice,
    pub cfg: DagBuildConfig,
    pub unlock_all: bool,
    pub target_tris: usize,
    /// The axis along which the whole mesh is a sheet, if it is one.
    pub sheet: Option<usize>,
}

/// Count distinct live vertex indices referenced by surviving triangles (allocating fallback API).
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

/// Zero-allocation live vertex counter reusing `ws.live_vert_seen` + epoch stamp.
#[inline]
pub fn count_live_vertices_ws(ws: &mut SimplifyWorkspace) -> usize {
    let nv = ws.local_pos.len();
    if ws.live_vert_seen.len() < nv {
        ws.live_vert_seen.resize(nv, 0);
    }
    ws.live_vert_epoch = ws.live_vert_epoch.wrapping_add(1);
    if ws.live_vert_epoch == 0 {
        ws.live_vert_seen.fill(0);
        ws.live_vert_epoch = 1;
    }
    let epoch = ws.live_vert_epoch;
    let mut count = 0usize;
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        for &v in &ws.tris[ti] {
            let vu = v as usize;
            if ws.live_vert_seen[vu] != epoch {
                ws.live_vert_seen[vu] = epoch;
                count += 1;
            }
        }
    }
    count
}

/// Prune smallest unlocked disconnected components (e.g. individual foliage leaf cards) when
/// manifold edge collapses alone cannot reach `target_tris`, pricing each pruned component with
/// a feature-size floor; bidirectional sampling then charges the distance to surviving geometry.
pub fn prune_disconnected_components(
    ws: &mut SimplifyWorkspace,
    target_tris: usize,
    alive_count: &mut usize,
    max_err: &mut f32,
) {
    let n_canon = ws.canon_head.len();
    if n_canon == 0 || *alive_count <= target_tris {
        return;
    }
    ws.comp_parent.clear();
    ws.comp_parent.reserve(n_canon);
    for c in 0..n_canon {
        ws.comp_parent.push(c as u32);
    }
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let t = ws.tris[ti];
        let c0 = ws.local_canon[t[0] as usize];
        let c1 = ws.local_canon[t[1] as usize];
        let c2 = ws.local_canon[t[2] as usize];
        let r0 = find_rep(&mut ws.comp_parent, c0);
        let r1 = find_rep(&mut ws.comp_parent, c1);
        if r0 != r1 {
            ws.comp_parent[r1 as usize] = r0;
        }
        let r2 = find_rep(&mut ws.comp_parent, c2);
        if r0 != r2 {
            ws.comp_parent[r2 as usize] = r0;
        }
    }

    ws.comp_id.clear();
    ws.comp_id.resize(n_canon, u32::MAX);
    ws.comp_tri_count.clear();
    ws.comp_area.clear();
    ws.comp_locked.clear();
    ws.comp_min.clear();
    ws.comp_max.clear();

    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let t = ws.tris[ti];
        let root = find_rep(&mut ws.comp_parent, ws.local_canon[t[0] as usize]) as usize;
        let cid = if ws.comp_id[root] != u32::MAX {
            ws.comp_id[root] as usize
        } else {
            let id = ws.comp_tri_count.len();
            ws.comp_id[root] = id as u32;
            ws.comp_tri_count.push(0);
            ws.comp_area.push(0.0);
            ws.comp_locked.push(false);
            ws.comp_min.push(Vec3::INFINITY);
            ws.comp_max.push(Vec3::NEG_INFINITY);
            id
        };
        let p0 = ws.local_pos[t[0] as usize];
        let p1 = ws.local_pos[t[1] as usize];
        let p2 = ws.local_pos[t[2] as usize];
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        ws.comp_tri_count[cid] = ws.comp_tri_count[cid].saturating_add(1);
        ws.comp_area[cid] += area;
        ws.comp_min[cid] = ws.comp_min[cid].min(p0).min(p1).min(p2);
        ws.comp_max[cid] = ws.comp_max[cid].max(p0).max(p1).max(p2);
        if ws.local_locked[t[0] as usize]
            || ws.local_locked[t[1] as usize]
            || ws.local_locked[t[2] as usize]
        {
            ws.comp_locked[cid] = true;
        }
    }

    let num_comps = ws.comp_tri_count.len();
    if num_comps < 2 {
        return;
    }

    ws.comp_cent.clear();
    ws.comp_rad.clear();
    ws.comp_pinned.clear();
    ws.comp_ranked.clear();
    ws.comp_cent.reserve(num_comps);
    ws.comp_rad.reserve(num_comps);
    ws.comp_pinned.reserve(num_comps);
    ws.comp_ranked.reserve(num_comps);

    let mut largest_cid = 0usize;
    let mut largest_area = -1.0_f32;
    let mut largest_tris = 0u32;
    for c in 0..num_comps {
        let cent = (ws.comp_min[c] + ws.comp_max[c]) * 0.5;
        let rad = (ws.comp_max[c] - ws.comp_min[c]).length() * 0.5;
        ws.comp_cent.push(cent);
        ws.comp_rad.push(rad);
        let a = ws.comp_area[c];
        let tc = ws.comp_tri_count[c];
        if a > largest_area || (a == largest_area && tc > largest_tris) {
            largest_area = a;
            largest_tris = tc;
            largest_cid = c;
        }
    }

    for c in 0..num_comps {
        let pinned = ws.comp_locked[c] || c == largest_cid;
        ws.comp_pinned.push(pinned);
        if !pinned {
            ws.comp_ranked.push((ws.comp_area[c], c as u32));
        }
    }
    if ws.comp_ranked.is_empty() {
        return;
    }
    ws.comp_ranked
        .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // Reuse `comp_locked` as `killed` flag (all unlocked ranked components start `false`).
    for &(_, cid_u) in &ws.comp_ranked {
        ws.comp_locked[cid_u as usize] = false;
    }
    for c in 0..num_comps {
        if ws.comp_pinned[c] {
            ws.comp_locked[c] = false;
        }
    }
    let mut any_killed = false;
    for i in 0..ws.comp_ranked.len() {
        if *alive_count <= target_tris {
            break;
        }
        let cid = ws.comp_ranked[i].1 as usize;
        let tc = ws.comp_tri_count[cid] as usize;
        if *alive_count <= tc {
            break;
        }
        ws.comp_locked[cid] = true;
        *alive_count = alive_count.saturating_sub(tc);
        any_killed = true;
    }
    if !any_killed {
        return;
    }

    // Price each pruned disconnected component by its scale-invariant surface feature radius
    // (`0.5 * sqrt(area)` capped by `comp_rad`), naturally ordering needles < blades < twigs < branches.
    for c in 0..num_comps {
        if !ws.comp_locked[c] {
            continue;
        }
        let feature_err = (ws.comp_area[c].max(0.0).sqrt() * 0.5).min(ws.comp_rad[c]);
        *max_err = max_err.max(feature_err);
    }

    for ti in 0..ws.tri_alive.len() {
        if !ws.tri_alive[ti] {
            continue;
        }
        let root = find_rep(&mut ws.comp_parent, ws.local_canon[ws.tris[ti][0] as usize]) as usize;
        let cid = ws.comp_id[root] as usize;
        if ws.comp_locked[cid] {
            ws.tri_alive[ti] = false;
        }
    }
}

/// Update `ws.tri_fn[ti]` from the current vertex positions when the triangle remains non-degenerate.
#[inline]
pub fn refresh_tri_normal(ws: &mut SimplifyWorkspace, ti: usize, min_area: f32) {
    let t = ws.tris[ti];
    let p0 = ws.local_pos[t[0] as usize];
    let p1 = ws.local_pos[t[1] as usize];
    let p2 = ws.local_pos[t[2] as usize];
    let cross = (p1 - p0).cross(p2 - p0);
    let len = cross.length();
    if len > min_area {
        ws.tri_fn[ti] = cross / len;
    }
}

/// Execute a coupled canonical collapse `u -> v` (keeping `v`'s canonical position & ring).
pub fn execute_collapse(
    ws: &mut SimplifyWorkspace,
    u_u: u32,
    v_u: u32,
    p_opt: Vec3,
    min_area: f32,
    _unlock_all: bool,
    alive_count: &mut usize,
) {
    let (u, v) = (u_u as usize, v_u as usize);
    let lc_v = ws.local_canon[v];
    let single_wedge = ws.wedge_next[u] as usize == u && ws.wedge_next[v] as usize == v;

    if single_wedge {
        ws.local_pos[v] = p_opt;
        if !ws.local_locked[v] {
            ws.local_nrm[v] = (ws.local_nrm[v] + ws.local_nrm[u]).normalize_or(ws.local_nrm[v]);
        }
        let qu = ws.local_quadrics[u];
        ws.local_quadrics[v].add_assign(&qu);
        ws.local_rep[u] = v_u;
        ws.local_canon[u] = lc_v;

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
                *alive_count = alive_count.saturating_sub(1);
            } else {
                refresh_tri_normal(ws, ti, min_area);
            }
        }
        let mut write = 0usize;
        let vlen = ws.local_vtris[v].len();
        for read in 0..vlen {
            let ti_u = ws.local_vtris[v][read];
            let ti = ti_u as usize;
            if ws.tri_alive[ti] {
                refresh_tri_normal(ws, ti, min_area);
                ws.local_vtris[v][write] = ti_u;
                write += 1;
            }
        }
        ws.local_vtris[v].truncate(write);
        for &ti_u in &u_tris {
            if ws.tri_alive[ti_u as usize] && !ws.local_vtris[v].contains(&ti_u) {
                ws.local_vtris[v].push(ti_u);
            }
        }
        ws.local_vtris[u] = u_tris;
        ws.local_vtris[u].clear();
        return;
    }

    // Coupled multi-wedge collapse: move every wedge in `ring(u)` and `ring(v)` in lockstep,
    // merging compatible normals and splicing sharp crease wedges into `ring(v)`.
    let mut ru = [0u32; 32];
    let mut rv = [0u32; 32];
    let nu = collect_wedge_ring(&ws.wedge_next, u, &mut ru);
    let nv = collect_wedge_ring(&ws.wedge_next, v, &mut rv);
    ws.u_wedges.clear();
    ws.u_wedges.extend_from_slice(&ru[..nu]);
    ws.v_wedges.clear();
    ws.v_wedges.extend_from_slice(&rv[..nv]);

    for i in 0..ws.u_wedges.len() {
        let w = ws.u_wedges[i] as usize;
        ws.local_pos[w] = p_opt;
    }
    for i in 0..ws.v_wedges.len() {
        let w = ws.v_wedges[i] as usize;
        ws.local_pos[w] = p_opt;
    }

    let v_locked = ws.local_locked[v];
    let v_open = ws.local_open[v];

    for ui in 0..ws.u_wedges.len() {
        let uw_u = ws.u_wedges[ui];
        let uw = uw_u as usize;
        let n_u = ws.local_nrm[uw];

        let mut best_vw = None;
        let mut best_dot = 0.95_f32;
        let force_merge = ws.v_wedges.len() >= 24;
        if force_merge {
            best_dot = f32::NEG_INFINITY;
        }
        for vi in 0..ws.v_wedges.len() {
            let vw_u = ws.v_wedges[vi];
            let d = n_u.dot(ws.local_nrm[vw_u as usize]);
            if d > best_dot {
                best_dot = d;
                best_vw = Some(vw_u);
            }
        }

        #[cfg(feature = "textured-geometry")]
        let best_vw = ws.uv_targets.map(|pair| pair[ui]).or(best_vw);
        if let Some(vw_u) = best_vw {
            let vw = vw_u as usize;
            if !ws.local_locked[vw] {
                ws.local_nrm[vw] = (ws.local_nrm[vw] + n_u).normalize_or(ws.local_nrm[vw]);
            }
            let qu = ws.local_quadrics[uw];
            ws.local_quadrics[vw].add_assign(&qu);
            ws.local_rep[uw] = vw_u;
            ws.local_canon[uw] = lc_v;
            ws.wedge_next[uw] = uw_u;

            let u_tris = std::mem::take(&mut ws.local_vtris[uw]);
            for &ti_u in &u_tris {
                let ti = ti_u as usize;
                if !ws.tri_alive[ti] {
                    continue;
                }
                let t = &mut ws.tris[ti];
                for vert in t.iter_mut() {
                    if *vert == uw_u {
                        *vert = vw_u;
                    }
                }
                let c0 = ws.local_canon[t[0] as usize];
                let c1 = ws.local_canon[t[1] as usize];
                let c2 = ws.local_canon[t[2] as usize];
                if c0 == c1 || c1 == c2 || c2 == c0 {
                    ws.tri_alive[ti] = false;
                    *alive_count = alive_count.saturating_sub(1);
                } else {
                    refresh_tri_normal(ws, ti, min_area);
                    if !ws.local_vtris[vw].contains(&ti_u) {
                        ws.local_vtris[vw].push(ti_u);
                    }
                }
            }
            ws.local_vtris[uw] = u_tris;
            ws.local_vtris[uw].clear();
        } else {
            // Preserve sharp crease wedge `uw` as a co-located member of `v`'s seam ring.
            ws.local_canon[uw] = lc_v;
            ws.local_locked[uw] = v_locked;
            ws.local_open[uw] = v_open;
            let old_next = ws.wedge_next[v];
            ws.wedge_next[v] = uw_u;
            ws.wedge_next[uw] = old_next;
            ws.v_wedges.push(uw_u);

            let mut write = 0usize;
            let ulen = ws.local_vtris[uw].len();
            for read in 0..ulen {
                let ti_u = ws.local_vtris[uw][read];
                let ti = ti_u as usize;
                if !ws.tri_alive[ti] {
                    continue;
                }
                let t = ws.tris[ti];
                let c0 = ws.local_canon[t[0] as usize];
                let c1 = ws.local_canon[t[1] as usize];
                let c2 = ws.local_canon[t[2] as usize];
                if c0 == c1 || c1 == c2 || c2 == c0 {
                    ws.tri_alive[ti] = false;
                    *alive_count = alive_count.saturating_sub(1);
                } else {
                    refresh_tri_normal(ws, ti, min_area);
                    ws.local_vtris[uw][write] = ti_u;
                    write += 1;
                }
            }
            ws.local_vtris[uw].truncate(write);
        }
    }

    // Prune dead triangles and refresh face normals on original `v` wedges moved to `p_opt`.
    for vi in 0..nv {
        let vw = ws.v_wedges[vi] as usize;
        let mut write = 0usize;
        let len = ws.local_vtris[vw].len();
        for read in 0..len {
            let ti_u = ws.local_vtris[vw][read];
            let ti = ti_u as usize;
            if ws.tri_alive[ti] {
                refresh_tri_normal(ws, ti, min_area);
                ws.local_vtris[vw][write] = ti_u;
                write += 1;
            }
        }
        ws.local_vtris[vw].truncate(write);
    }
}

/// Simplify one group of clusters (`<= 16` clusters, `<= 2048` tris) using coupled seam-wedge
/// Probabilistic QEM, disconnected component pruning, and Hammer-Stroud FEM $L^2$ normal refitting.
pub fn simplify_one_group(
    ws: &mut SimplifyWorkspace,
    group_clusters: &[&MeshletRaw],
    ctx: &GroupSimplifyCtx<'_>,
) -> GroupSimplifyOut {
    let in_tris: usize = group_clusters.iter().map(|c| c.tris.len()).sum();
    #[cfg(feature = "textured-geometry")]
    let mut local_uvs = ctx.uvs.map(|_| {
        let mut local = std::mem::take(&mut ws.local_uvs);
        local.clear();
        local.reserve(in_tris * 3);
        local
    });
    #[cfg(feature = "textured-geometry")]
    {
        ws.uv_targets = None;
    }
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
    ws.local_canon.clear();
    ws.canon_head.clear();
    ws.wedge_next.clear();
    ws.local_quadrics.clear();
    ws.tris.clear();
    ws.tri_alive.clear();
    ws.tri_fn.clear();
    ws.tri_orig_fn.clear();
    ws.orig_tris.clear();

    let q = ctx.lattice.quantum;
    let min_area = (q * q * 1e-4).max(1e-24);
    let area_floor = (f64::from(q) * f64::from(q) * 1e-2).max(1e-24);
    let min_area2 = min_area * min_area;

    let mut sheet = SheetTally::default();
    // Map unique group vertices into coupled canonical seam-wedge rings (split when normal dot <= 0.95).
    for c in group_clusters {
        for &t in &c.tris {
            let mut lt = [0u32; 3];
            for k in 0..3 {
                let gi = t[k];
                let cv = ctx.pos_remap[gi as usize];
                let v = ctx.vertices[gi as usize];
                let nrm = Vec3::from(v.normal).normalize_or(Vec3::Y);
                let mut h = (cv.wrapping_mul(0x9E37_79B9) as usize) & mask;
                let lv = loop {
                    let k_cur = ws.g_to_l_keys[h];
                    if k_cur == cv {
                        let lc = ws.g_to_l_vals[h];
                        let head = ws.canon_head[lc as usize] as usize;
                        let mut found = None;
                        let mut cur = head;
                        let mut ring_count = 0usize;
                        loop {
                            let same = nrm.dot(ws.local_nrm[cur]) > 0.95;
                            #[cfg(feature = "textured-geometry")]
                            let same = same
                                && ctx
                                    .uvs
                                    .zip(local_uvs.as_ref())
                                    .is_none_or(|(src, local)| src[gi as usize] == local[cur]);
                            if same {
                                found = Some(cur as u32);
                                break;
                            }
                            ring_count += 1;
                            let next = ws.wedge_next[cur] as usize;
                            if next == head || ring_count >= 24 {
                                break;
                            }
                            cur = next;
                        }
                        if let Some(existing) = found {
                            break existing;
                        }
                        let next_idx = ws.local_pos.len();
                        let next = next_idx as u32;
                        ws.local_pos.push(ws.local_pos[head]);
                        ws.local_nrm.push(nrm);
                        #[cfg(feature = "textured-geometry")]
                        if let Some((src, local)) = ctx.uvs.zip(local_uvs.as_mut()) {
                            local.push(src[gi as usize]);
                        }
                        ws.local_locked.push(ws.local_locked[head]);
                        ws.local_open.push(ws.local_open[head]);
                        ws.local_rep.push(next);
                        ws.local_canon.push(lc);
                        let old_next = ws.wedge_next[head];
                        ws.wedge_next[head] = next;
                        ws.wedge_next.push(old_next);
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
                    } else if k_cur == u32::MAX {
                        let lc = ws.canon_head.len() as u32;
                        let next_idx = ws.local_pos.len();
                        let next = next_idx as u32;
                        ws.g_to_l_keys[h] = cv;
                        ws.g_to_l_vals[h] = lc;
                        ws.canon_head.push(next);
                        ws.local_pos.push(Vec3::from(if ctx.cfg.quantize_vertices {
                            ctx.lattice.snap(v.position)
                        } else {
                            v.position
                        }));
                        ws.local_nrm.push(nrm);
                        #[cfg(feature = "textured-geometry")]
                        if let Some((src, local)) = ctx.uvs.zip(local_uvs.as_mut()) {
                            local.push(src[gi as usize]);
                        }
                        // Even a forced target cannot override a cross-group constraint.
                        ws.local_locked.push(ctx.locked_canon[cv as usize]);
                        ws.local_open.push(ctx.open_canon[cv as usize]);
                        ws.local_rep.push(next);
                        ws.local_canon.push(lc);
                        ws.wedge_next.push(next);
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
            let c0 = ws.local_canon[lt[0] as usize];
            let c1 = ws.local_canon[lt[1] as usize];
            let c2 = ws.local_canon[lt[2] as usize];
            if c0 == c1 || c1 == c2 || c2 == c0 || ws.has_face(lt) {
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
            let (fnrm, orig_fnrm) = if area2 > min_area {
                let n = cross / area2;
                (n, n)
            } else {
                (Vec3::Y, Vec3::ZERO)
            };
            ws.tri_fn.push(fnrm);
            ws.tri_orig_fn.push(orig_fnrm);
            sheet.add(cross, orig_fnrm);
            let area = (f64::from(area2) * 0.5).max(area_floor);
            if orig_fnrm.length_squared() > 0.5 {
                let q_plane = Quadric::from_plane(orig_fnrm, p0, area, 1e-6);
                for &lv in &lt {
                    ws.local_quadrics[lv as usize].add_assign(&q_plane);
                }
            }
            for &lv in &lt {
                ws.local_vtris[lv as usize].push(ti);
            }
        }
    }

    // Preserve a common non-grazing projection when one exists.
    ws.projection_axis = ctx.sheet.or_else(|| sheet.axis());

    // Add Garland-Heckbert border penalty planes on open outer perimeter edges (canonical-aware).
    let edge_min_len = (q * 0.25).max(1e-12);
    let mut ring_a = [0u32; 32];
    for (ti, &t) in ws.tris.iter().enumerate() {
        let orig_n = ws.tri_orig_fn[ti];
        if orig_n.length_squared() <= 0.5 {
            continue;
        }
        for e in 0..3 {
            let (a, b) = (t[e] as usize, t[(e + 1) % 3] as usize);
            if !ws.local_open[a] || !ws.local_open[b] {
                continue;
            }
            let lc_b = ws.local_canon[b];
            let head_a = ws.canon_head[ws.local_canon[a] as usize] as usize;
            let na = collect_wedge_ring(&ws.wedge_next, head_a, &mut ring_a);
            let mut opposite = None;
            for &wa in &ring_a[..na] {
                for &ti2 in &ws.local_vtris[wa as usize] {
                    let t2 = ws.tris[ti2 as usize];
                    if ws.local_canon[t2[0] as usize] == lc_b
                        || ws.local_canon[t2[1] as usize] == lc_b
                        || ws.local_canon[t2[2] as usize] == lc_b
                    {
                        for v in t2 {
                            let cv = ws.local_canon[v as usize];
                            if cv != lc_b && cv != ws.local_canon[a] {
                                if opposite.is_some_and(|prev| prev != cv) {
                                    opposite = Some(u32::MAX);
                                } else {
                                    opposite = Some(cv);
                                }
                            }
                        }
                    }
                }
            }
            if opposite != Some(u32::MAX) {
                let pa = ws.local_pos[a];
                let pb = ws.local_pos[b];
                let dir = pb - pa;
                let elen = dir.length();
                if elen > edge_min_len {
                    let perp = dir.cross(orig_n).normalize_or_zero();
                    if perp.length_squared() > 0.5 {
                        // Constrain the full border line, including out-of-plane
                        // movement of a heightfield silhouette.
                        let bw = f64::from(elen * elen) * 32.0 + f64::from(q * q);
                        let bq = Quadric::from_plane(perp, pa, bw, 0.0)
                            .sum(&Quadric::from_plane(orig_n, pa, bw, 0.0));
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

    collect_edges(ws);
    ws.edge_cost.clear();
    ws.edge_opt.clear();
    ws.edge_err.clear();
    ws.heap.reset(ws.edges.len());
    ws.edge_cost.resize(ws.edges.len(), f32::INFINITY);
    ws.edge_opt.resize(ws.edges.len(), Vec3::ZERO);
    ws.edge_err.resize(ws.edges.len(), 0.0);

    for ei in 0..ws.edges.len() {
        let (u, v) = ws.edges[ei];
        let ei_u = ei as u32;
        ws.local_vedges[u as usize].push(ei_u);
        ws.local_vedges[v as usize].push(ei_u);
        queue_collapse(ws, ei, ctx.lattice, None);
    }

    let max_t = (ctx.cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let max_v = (ctx.cfg.max_vertices as usize).clamp(3, MAX_CLUSTER_VERTICES);
    let mut alive_count = ws.tris.len();
    let mut max_err = 0.0_f32;

    let mut retried = false;
    while alive_count > ctx.target_tris {
        let Some((best_ei_u, cost_bits)) = ws.heap.pop() else {
            if retried {
                break;
            }
            retried = true;
            for ei in 0..ws.edges.len() {
                queue_collapse(ws, ei, ctx.lattice, Some(min_area2));
            }
            continue;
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

        let p_opt = ws.edge_opt[best_ei];
        let err = ws.edge_err[best_ei];
        if !can_collapse_topological_scaled(ws, u, v, p_opt, min_area2) {
            continue;
        }

        #[cfg(feature = "textured-geometry")]
        if let Some(uvs) = &mut local_uvs
            && !super::collapse_uv(ws, uvs, u, v, p_opt)
        {
            continue;
        }
        max_err = max_err.max(err);
        execute_collapse(
            ws,
            u_u,
            v_u,
            p_opt,
            min_area,
            ctx.unlock_all,
            &mut alive_count,
        );

        // Retarget incident canonical edges `u -> v`, preserving locked/open orientation.
        ws.dirty_edges.clear();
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
                ws.heap.remove(ei_u);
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

        let mut write = 0usize;
        let vlen = ws.local_vedges[v].len();
        for read in 0..vlen {
            let ei_u = ws.local_vedges[v][read];
            let pair = ws.edges[ei_u as usize];
            if pair.0 == pair.1 {
                ws.edge_cost[ei_u as usize] = f32::INFINITY;
                ws.heap.remove(ei_u);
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
                ws.heap.remove(ei_u);
            } else {
                ws.local_vedges[v][write] = ei_u;
                write += 1;
                ws.dirty_edges.push(ei_u);
            }
        }
        ws.local_vedges[v].truncate(write);

        for di in 0..ws.dirty_edges.len() {
            let ei_u = ws.dirty_edges[di];
            let ei = ei_u as usize;
            queue_collapse(ws, ei, ctx.lattice, retried.then_some(min_area2));
        }
    }

    // Prune smallest disconnected foliage/card components when edge collapses alone stall.
    if alive_count > ctx.target_tris {
        prune_disconnected_components(ws, ctx.target_tris, &mut alive_count, &mut max_err);
    }

    // Never delete arbitrary triangles to fit one root meshlet. A stalled
    // simplification remains renderable as a bounded terminal cut.
    // Zero-allocation Hammer-Stroud FEM L2 normal refitting on surviving unlocked smooth vertices.
    ws.centroid_d2.clear();
    if ctx.cfg.fem_normals {
        refit_normals_fem(ws, max_err);
    }

    // Charge actual surface deviation in both directions, including pruned
    // components and border slides. This is sampled, not a continuous bound.
    if ctx.cfg.surface_error && alive_count < ws.tris.len() {
        // Collapses keep a group that projects along one axis without
        // folding that way, so both surfaces are sheets when the fine one is.
        let sheet = ws.projection_axis;
        let fine = (ws.orig_tris.as_slice(), ws.orig_pos.as_slice());
        let coarse = (ws.tris.as_slice(), ws.local_pos.as_slice());
        let alive = ws.tri_alive.as_slice();
        let known = ws.centroid_d2.as_slice();
        let err2 = ws.surface.measure(
            fine,
            coarse,
            (alive, true),
            (sheet, known),
            max_err * max_err,
        );
        max_err = ws
            .surface
            .measure(coarse, fine, (alive, false), (sheet, &[]), err2)
            .sqrt();
    }

    // Zero-churn compaction into reusable workspace buffers + coarse meshlet emission.
    let nv = ws.local_pos.len();
    ws.compact_map.clear();
    ws.compact_map.resize(nv, u32::MAX);
    #[cfg(feature = "textured-geometry")]
    let mut uvs = Vec::with_capacity(local_uvs.as_ref().map_or(0, Vec::len));
    ws.out_verts.clear();
    ws.out_tris.clear();
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let t = ws.tris[ti];
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let lv = t[k] as usize;
            let ci = if ws.compact_map[lv] != u32::MAX {
                ws.compact_map[lv]
            } else {
                let id = ws.out_verts.len() as u32;
                ws.compact_map[lv] = id;
                #[cfg(feature = "textured-geometry")]
                if let Some(local) = &local_uvs {
                    uvs.push(local[lv]);
                }
                let p = ws.local_pos[lv];
                ws.out_verts
                    .push(Vertex::new(p, ws.local_nrm[lv].normalize_or(Vec3::Y)));
                id
            };
            nt[k] = ci;
        }
        ws.out_tris.push(nt);
    }

    // A group is already one spatial slice. Balance its leaves to avoid a
    // tiny, long border strip that would lock most vertices in the next cut.
    let count = ws.out_tris.len();
    let budget = count.div_ceil(count.div_ceil(max_t).max(1));
    ws.morton.clear();
    ws.morton.extend((0..count as u32).map(|i| (0, i)));
    let mut out_clusters = spatial_meshlets(
        &mut ws.meshlet_scratch,
        &ws.out_verts,
        &ws.out_tris,
        &ws.morton,
        budget,
        max_v,
    );

    // A group containing only one repeated face has no reducible topology.
    let terminal = in_tris > 1 && ws.orig_tris.len() == 1;
    if terminal || out_clusters.is_empty() || out_clusters.len() > group_clusters.len() {
        // Tight vertex budgets can make a new packing worse than the input.
        // Keep this group unchanged without blocking unrelated groups or
        // increasing the number of parents that a child must record.
        out_clusters.clear();
        #[cfg(feature = "textured-geometry")]
        uvs.clear();
        ws.out_verts.clear();
        ws.g_to_l_keys.fill(u32::MAX);
        for &c in group_clusters {
            let mut copy = c.clone();
            for index in copy.tris.iter_mut().flatten() {
                let mut h = index.wrapping_mul(0x9E37_79B9) as usize & mask;
                while ws.g_to_l_keys[h] != u32::MAX && ws.g_to_l_keys[h] != *index {
                    h = (h + 1) & mask;
                }
                if ws.g_to_l_keys[h] == u32::MAX {
                    ws.g_to_l_keys[h] = *index;
                    ws.g_to_l_vals[h] = ws.out_verts.len() as u32;
                    #[cfg(feature = "textured-geometry")]
                    if let Some(src) = ctx.uvs {
                        uvs.push(src[*index as usize]);
                    }
                    ws.out_verts.push(ctx.vertices[*index as usize]);
                }
                *index = ws.g_to_l_vals[h];
            }
            out_clusters.push(copy);
        }
        max_err = 0.0;
    }
    #[cfg(feature = "textured-geometry")]
    if let Some(local) = local_uvs {
        ws.local_uvs = local;
    }
    let mut vertices = Vec::with_capacity(ws.out_verts.len());
    vertices.extend_from_slice(&ws.out_verts);
    GroupSimplifyOut {
        #[cfg(feature = "textured-geometry")]
        uvs,
        vertices,
        clusters: out_clusters,
        local_error: max_err,
    }
}
