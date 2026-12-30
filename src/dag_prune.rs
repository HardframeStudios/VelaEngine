//! Dropping small loose parts of a group once edge collapses alone cannot reach its target,
//! and per-component surface-area tracking for multi-part groups.
use super::super::{SimplifyWorkspace, find_rep};
use crate::dag::DyadicLattice;
use glam::Vec3;

/// Minimum fraction of each part's initial surface area preserved during the first collapse pass
/// on multi-part groups so larger surfaces simplify before thin slats lose silhouette area.
pub const PART_AREA_GUARD_MIN_FRAC: f32 = 0.95;

/// Fractional per-part area loss tolerated before charging silhouette error to the group.
pub const PART_AREA_LOSS_TOL_FRAC: f32 = 0.05;

/// Upper bound on linear centroid scaling applied to surviving unlocked parts after pruning.
pub const PRUNE_INFLATE_MAX_SCALE: f32 = 1.45;

/// Minimum triangle count of the largest component required to enable the first-pass area guard.
/// Homogeneous small-part groups (boards, leaves, needles) skip pass-1 guarding because every
/// piece has the same scale and pass 2 would have to run anyway.
pub const AREA_GUARD_LARGE_PART_TRIS: u32 = 24;

/// Minimum area ratio (`max_comp_area / min_comp_area`) required to treat a multi-part group as
/// mixed-scale (e.g. a hull or trunk alongside thin slats/leaves) and guard small parts first.
pub const AREA_GUARD_SCALE_RATIO: f32 = 3.0;

/// Record initial connected-component surface area and bounding radius before group simplification.
/// Returns `(num_comps, use_area_guard)`. Single-part groups exit after the integer union-find
/// pass with zero floating-point work; homogeneous multi-part groups skip `orig_comp_of_canon`
/// and pass-1 area guarding so large foliage bakes avoid duplicate heap work.
pub fn init_component_areas(ws: &mut SimplifyWorkspace) -> (usize, bool) {
    let n_canon = ws.canon_head.len();
    ws.orig_comp_of_tri.clear();
    ws.orig_comp_of_canon.clear();
    ws.orig_comp_area.clear();
    ws.orig_comp_rad.clear();
    ws.surv_comp_area.clear();
    if n_canon == 0 || ws.tris.is_empty() {
        return (0, false);
    }

    ws.comp_parent.clear();
    ws.comp_parent.extend(0..n_canon as u32);
    for &t in &ws.tris {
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

    let first_root = find_rep(&mut ws.comp_parent, ws.local_canon[ws.tris[0][0] as usize]);
    let mut multi = false;
    for &t in &ws.tris[1..] {
        if find_rep(&mut ws.comp_parent, ws.local_canon[t[0] as usize]) != first_root {
            multi = true;
            break;
        }
    }
    if !multi {
        return (1, false);
    }

    ws.comp_id.clear();
    ws.comp_id.resize(n_canon, u32::MAX);
    ws.comp_tri_count.clear();
    ws.comp_min.clear();
    ws.comp_max.clear();
    ws.orig_comp_of_tri.reserve(ws.tris.len());
    for &t in &ws.tris {
        let root = find_rep(&mut ws.comp_parent, ws.local_canon[t[0] as usize]) as usize;
        let cid = if ws.comp_id[root] != u32::MAX {
            ws.comp_id[root] as usize
        } else {
            let id = ws.orig_comp_area.len();
            ws.comp_id[root] = id as u32;
            ws.orig_comp_area.push(0.0);
            ws.comp_tri_count.push(0);
            ws.comp_min.push(Vec3::INFINITY);
            ws.comp_max.push(Vec3::NEG_INFINITY);
            id
        };
        ws.orig_comp_of_tri.push(cid as u32);
        ws.comp_tri_count[cid] = ws.comp_tri_count[cid].saturating_add(1);
        let p0 = ws.local_pos[t[0] as usize];
        let p1 = ws.local_pos[t[1] as usize];
        let p2 = ws.local_pos[t[2] as usize];
        ws.orig_comp_area[cid] += (p1 - p0).cross(p2 - p0).length();
        ws.comp_min[cid] = ws.comp_min[cid].min(p0).min(p1).min(p2);
        ws.comp_max[cid] = ws.comp_max[cid].max(p0).max(p1).max(p2);
    }

    let num_comps = ws.orig_comp_area.len();
    ws.orig_comp_rad.reserve(num_comps);
    let mut min_area = f32::INFINITY;
    let mut max_area = 0.0_f32;
    let mut max_tris = 0u32;
    for c in 0..num_comps {
        let area = ws.orig_comp_area[c] * 0.5;
        ws.orig_comp_area[c] = area;
        if area > 0.0 {
            min_area = min_area.min(area);
            max_area = max_area.max(area);
        }
        max_tris = max_tris.max(ws.comp_tri_count[c]);
        ws.orig_comp_rad
            .push((ws.comp_max[c] - ws.comp_min[c]).length() * 0.5);
    }

    let use_area_guard =
        max_tris >= AREA_GUARD_LARGE_PART_TRIS && max_area > min_area * AREA_GUARD_SCALE_RATIO;
    if use_area_guard {
        ws.orig_comp_of_canon.resize(n_canon, 0);
        for c in 0..n_canon {
            let root = find_rep(&mut ws.comp_parent, c as u32) as usize;
            ws.orig_comp_of_canon[c] = ws.comp_id[root];
        }
        ws.surv_comp_area.extend_from_slice(&ws.orig_comp_area);
    }
    (num_comps, use_area_guard)
}

/// Exact surface area change (`new_area - old_area`) of all live triangles incident to
/// canonical vertices `u` and `v` when collapsing `u -> v` to `p_opt`.
/// Walks the circular `wedge_next` rings directly without any fixed-size ring cap.
#[inline]
pub fn collapse_area_delta(ws: &SimplifyWorkspace, u: usize, v: usize, p_opt: Vec3) -> f32 {
    let lc_u = ws.local_canon[u];
    let lc_v = ws.local_canon[v];
    let mut double_delta = 0.0_f32;

    let mut wu = u;
    loop {
        for &ti_u in &ws.local_vtris[wu] {
            let ti = ti_u as usize;
            if !ws.tri_alive[ti] {
                continue;
            }
            let t = ws.tris[ti];
            let cs = [
                ws.local_canon[t[0] as usize],
                ws.local_canon[t[1] as usize],
                ws.local_canon[t[2] as usize],
            ];
            let p0 = ws.local_pos[t[0] as usize];
            let p1 = ws.local_pos[t[1] as usize];
            let p2 = ws.local_pos[t[2] as usize];
            let old_2a = (p1 - p0).cross(p2 - p0).length();
            if cs[0] == lc_v || cs[1] == lc_v || cs[2] == lc_v {
                double_delta -= old_2a;
            } else {
                let np = [0, 1, 2].map(|k| {
                    if cs[k] == lc_u {
                        p_opt
                    } else {
                        ws.local_pos[t[k] as usize]
                    }
                });
                let new_2a = (np[1] - np[0]).cross(np[2] - np[0]).length();
                double_delta += new_2a - old_2a;
            }
        }
        wu = ws.wedge_next[wu] as usize;
        if wu == u {
            break;
        }
    }

    let mut wv = v;
    loop {
        for &ti_v in &ws.local_vtris[wv] {
            let ti = ti_v as usize;
            if !ws.tri_alive[ti] {
                continue;
            }
            let t = ws.tris[ti];
            let cs = [
                ws.local_canon[t[0] as usize],
                ws.local_canon[t[1] as usize],
                ws.local_canon[t[2] as usize],
            ];
            if cs[0] == lc_u || cs[1] == lc_u || cs[2] == lc_u {
                continue;
            }
            let p0 = ws.local_pos[t[0] as usize];
            let p1 = ws.local_pos[t[1] as usize];
            let p2 = ws.local_pos[t[2] as usize];
            let old_2a = (p1 - p0).cross(p2 - p0).length();
            let np = [0, 1, 2].map(|k| {
                if cs[k] == lc_v {
                    p_opt
                } else {
                    ws.local_pos[t[k] as usize]
                }
            });
            let new_2a = (np[1] - np[0]).cross(np[2] - np[0]).length();
            double_delta += new_2a - old_2a;
        }
        wv = ws.wedge_next[wv] as usize;
        if wv == v {
            break;
        }
    }
    double_delta * 0.5
}

/// Charge per-part surface area loss on multi-part groups so thin slats/boards collapsed
/// to slivers report silhouette error proportional to `sqrt(lost_area)` capped by part radius.
pub fn charge_component_area_loss(
    ws: &mut SimplifyWorkspace,
    num_orig_comps: usize,
    tol_frac: f32,
    max_err: &mut f32,
) {
    if num_orig_comps < 2 {
        return;
    }
    ws.surv_comp_area.clear();
    ws.surv_comp_area.resize(num_orig_comps, 0.0);
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let cid = ws.orig_comp_of_tri[ti] as usize;
        let t = ws.tris[ti];
        let p0 = ws.local_pos[t[0] as usize];
        let p1 = ws.local_pos[t[1] as usize];
        let p2 = ws.local_pos[t[2] as usize];
        ws.surv_comp_area[cid] += 0.5 * (p1 - p0).cross(p2 - p0).length();
    }
    for c in 0..num_orig_comps {
        let a0 = ws.orig_comp_area[c];
        if a0 <= 0.0 {
            continue;
        }
        let loss = (a0 - ws.surv_comp_area[c]).max(0.0);
        if loss > a0 * tol_frac {
            let area_err = loss.sqrt().min(ws.orig_comp_rad[c]);
            *max_err = max_err.max(area_err);
        }
    }
}

/// Prune smallest unlocked disconnected components (e.g. individual foliage leaf cards) when
/// manifold edge collapses alone cannot reach `target_tris`, pricing each pruned component with
/// a feature-size floor and gently scaling surviving unlocked peers to preserve coarse-level area.
pub fn prune_disconnected_components(
    ws: &mut SimplifyWorkspace,
    lattice: &DyadicLattice,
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

    let largest_was_locked = ws.comp_locked[largest_cid];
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
    let mut max_pruned_area = 0.0_f32;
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
        max_pruned_area = max_pruned_area.max(ws.comp_area[cid]);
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

    // Area-compensating thinning: gently scale surviving unlocked components of comparable
    // size around their centroids so coarse levels keep silhouette coverage instead of vanishing.
    let scale_cap_area = max_pruned_area * 4.0;
    let mut area_before = 0.0_f32;
    let mut area_kept = 0.0_f32;
    for c in 0..num_comps {
        let has_locked = if c == largest_cid {
            largest_was_locked
        } else {
            ws.comp_pinned[c]
        };
        if has_locked || ws.comp_area[c] > scale_cap_area {
            continue;
        }
        area_before += ws.comp_area[c];
        if !ws.comp_locked[c] {
            area_kept += ws.comp_area[c];
        }
    }
    let inflate = if area_kept > 0.0 && area_before > area_kept {
        (area_before / area_kept)
            .sqrt()
            .clamp(1.0, PRUNE_INFLATE_MAX_SCALE)
    } else {
        1.0
    };

    let nv = ws.local_pos.len();
    if inflate > 1.001 {
        if ws.live_vert_seen.len() < nv {
            ws.live_vert_seen.resize(nv, 0);
        }
        ws.live_vert_epoch = ws.live_vert_epoch.wrapping_add(1);
        if ws.live_vert_epoch == 0 {
            ws.live_vert_seen.fill(0);
            ws.live_vert_epoch = 1;
        }
    }
    let epoch = ws.live_vert_epoch;

    for ti in 0..ws.tri_alive.len() {
        if !ws.tri_alive[ti] {
            continue;
        }
        let root = find_rep(&mut ws.comp_parent, ws.local_canon[ws.tris[ti][0] as usize]) as usize;
        let cid = ws.comp_id[root] as usize;
        if ws.comp_locked[cid] {
            ws.tri_alive[ti] = false;
        } else if inflate > 1.001 {
            let has_locked = if cid == largest_cid {
                largest_was_locked
            } else {
                ws.comp_pinned[cid]
            };
            if !has_locked && ws.comp_area[cid] <= scale_cap_area {
                let cent = ws.comp_cent[cid];
                for &v in &ws.tris[ti] {
                    let vu = v as usize;
                    if ws.live_vert_seen[vu] != epoch {
                        ws.live_vert_seen[vu] = epoch;
                        let scaled = cent + (ws.local_pos[vu] - cent) * inflate;
                        ws.local_pos[vu] = Vec3::from_array(lattice.snap(scaled.to_array()));
                    }
                }
            }
        }
    }
}
