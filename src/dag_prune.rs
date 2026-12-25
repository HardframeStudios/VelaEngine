//! Dropping small loose parts of a group once edge collapses alone cannot reach its target.
use super::super::{SimplifyWorkspace, find_rep};
use glam::Vec3;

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
