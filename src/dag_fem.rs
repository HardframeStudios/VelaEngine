//! 64-cell bitmask-accelerated Hammer-Stroud degree-2 FEM $L^2$ normal refitting
//! extracted from [`crate::dag::simplify`].

use super::SimplifyWorkspace;
use glam::Vec3;

#[inline]
pub fn find_rep(rep: &mut [u32], mut v: u32) -> u32 {
    while rep[v as usize] != v {
        let p = rep[v as usize];
        rep[v as usize] = rep[p as usize];
        v = p;
    }
    v
}

#[inline]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-20);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// 64-cell (`8 x 8` dominant-axes 2D) `u64` bitmask-accelerated 3-point Hammer-Stroud
/// degree-2 FEM $L^2$ normal refitting with zero per-group heap allocations.
pub fn refit_normals_fem(ws: &mut SimplifyWorkspace, collapse_err: f32) {
    let nv = ws.local_pos.len();
    ws.fem_alive.clear();
    let mut min_p = Vec3::INFINITY;
    let mut max_p = Vec3::NEG_INFINITY;
    let mut n_sum = Vec3::ZERO;
    for (ti, &alive) in ws.tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        ws.fem_alive.push(ti);
        for &vi in &ws.tris[ti] {
            let p = ws.local_pos[vi as usize];
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            n_sum += ws.local_nrm[vi as usize];
        }
    }
    if ws.fem_alive.is_empty() {
        return;
    }
    // O(V) fast path when the group is nearly planar/smooth (< 2 deg normal spread).
    let avg_n = n_sum.normalize_or_zero();
    if avg_n.length_squared() > 0.5 {
        let mut max_dev = 0.0_f32;
        for &n in &ws.orig_nrm {
            max_dev = max_dev.max(1.0 - n.dot(avg_n));
        }
        if max_dev < 6e-4 {
            for (vi, n) in ws.local_nrm.iter_mut().enumerate() {
                if !ws.local_locked[vi] {
                    *n = n.normalize_or(avg_n);
                }
            }
            return;
        }
    }

    // Choose the two widest AABB axes for a dense 8x8 (64-cell) 2D manifold bitmask grid.
    let ext = (max_p - min_p).max(Vec3::splat(1e-12));
    let (ax0, ax1) = if ext.x <= ext.y && ext.x <= ext.z {
        (1usize, 2usize)
    } else if ext.y <= ext.x && ext.y <= ext.z {
        (0usize, 2usize)
    } else {
        (0usize, 1usize)
    };
    let min_a = min_p.to_array();
    let ext_a = ext.to_array();
    let (m0, m1) = (min_a[ax0], min_a[ax1]);
    let (inv0, inv1) = (7.999 / ext_a[ax0], 7.999 / ext_a[ax1]);

    // A constrained group can retain all eight 128-triangle members.
    let n_coarse = ws.fem_alive.len().min(1024);
    let words = n_coarse.div_ceil(64);
    let mut grid = [[0u64; 16]; 64];
    for (ci, &ti) in ws.fem_alive.iter().take(n_coarse).enumerate() {
        let t = ws.tris[ti];
        let p0 = ws.local_pos[t[0] as usize].to_array();
        let p1 = ws.local_pos[t[1] as usize].to_array();
        let p2 = ws.local_pos[t[2] as usize].to_array();
        let u_min = p0[ax0].min(p1[ax0]).min(p2[ax0]);
        let u_max = p0[ax0].max(p1[ax0]).max(p2[ax0]);
        let v_min = p0[ax1].min(p1[ax1]).min(p2[ax1]);
        let v_max = p0[ax1].max(p1[ax1]).max(p2[ax1]);
        let gx0 = (((u_min - m0) * inv0).floor().clamp(0.0, 7.0)) as usize;
        let gx1 = (((u_max - m0) * inv0).floor().clamp(0.0, 7.0)) as usize;
        let gy0 = (((v_min - m1) * inv1).floor().clamp(0.0, 7.0)) as usize;
        let gy1 = (((v_max - m1) * inv1).floor().clamp(0.0, 7.0)) as usize;
        let word = ci >> 6;
        let bit = 1u64 << (ci & 63);
        for gy in gy0..=gy1 {
            let row = gy << 3;
            for gx in gx0..=gx1 {
                grid[row + gx][word] |= bit;
            }
        }
    }

    // Reuse preallocated FEM buffers across groups (zero heap allocations).
    ws.fem_diag.clear();
    ws.fem_diag.resize(nv, 0.0);
    ws.fem_rhs.clear();
    ws.fem_rhs.resize(nv, [0.0; 3]);
    if ws.fem_adj.len() < nv {
        ws.fem_adj.resize_with(nv, || Vec::with_capacity(8));
    }
    for adj in ws.fem_adj.iter_mut().take(nv) {
        adj.clear();
    }

    let q_bary_3: [[f32; 3]; 3] = [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ];
    let q_bary_1: [[f32; 3]; 1] = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]];
    let (q_pts, q_div): (&[[f32; 3]], f64) = if ws.orig_tris.len() > 384 {
        (&q_bary_1, 1.0)
    } else {
        (&q_bary_3, 3.0)
    };
    let ring_tol2 = (collapse_err * collapse_err * 2.25).max(1e-12);
    let fallback_ti = ws.fem_alive[0];

    for ot_idx in 0..ws.orig_tris.len() {
        let ot = ws.orig_tris[ot_idx];
        let (a0, a1, a2) = (
            ws.orig_pos[ot[0] as usize],
            ws.orig_pos[ot[1] as usize],
            ws.orig_pos[ot[2] as usize],
        );
        let (n0, n1, n2) = (
            ws.orig_nrm[ot[0] as usize],
            ws.orig_nrm[ot[1] as usize],
            ws.orig_nrm[ot[2] as usize],
        );
        let area = 0.5 * (a1 - a0).cross(a2 - a0).length();
        if area <= 1e-24 {
            continue;
        }
        let qw = f64::from(area) / q_div;
        let rep0 = find_rep(&mut ws.local_rep, ot[0]) as usize;
        let rep1 = find_rep(&mut ws.local_rep, ot[1]) as usize;

        for b in q_pts {
            let qp = a0 * b[0] + a1 * b[1] + a2 * b[2];
            let qn = (n0 * b[0] + n1 * b[1] + n2 * b[2]).normalize_or(n0);

            let mut best_ti = fallback_ti;
            let mut best_dist2 = f32::INFINITY;
            let mut best_l = [0.0; 3];

            for &ti_u in &ws.local_vtris[rep0] {
                let ti = ti_u as usize;
                if !ws.tri_alive[ti] {
                    continue;
                }
                let ct = ws.tris[ti];
                let (cp, lam) = closest_point_on_triangle(
                    qp,
                    ws.local_pos[ct[0] as usize],
                    ws.local_pos[ct[1] as usize],
                    ws.local_pos[ct[2] as usize],
                );
                let d2 = cp.distance_squared(qp);
                if d2 < best_dist2 {
                    best_dist2 = d2;
                    best_ti = ti;
                    best_l = lam;
                }
            }
            let mut interior_hit = best_l[0] > 1e-3 && best_l[1] > 1e-3 && best_l[2] > 1e-3;
            if rep1 != rep0 && !interior_hit && best_dist2 > ring_tol2 {
                for &ti_u in &ws.local_vtris[rep1] {
                    let ti = ti_u as usize;
                    if !ws.tri_alive[ti] {
                        continue;
                    }
                    let ct = ws.tris[ti];
                    let (cp, lam) = closest_point_on_triangle(
                        qp,
                        ws.local_pos[ct[0] as usize],
                        ws.local_pos[ct[1] as usize],
                        ws.local_pos[ct[2] as usize],
                    );
                    let d2 = cp.distance_squared(qp);
                    if d2 < best_dist2 {
                        best_dist2 = d2;
                        best_ti = ti;
                        best_l = lam;
                    }
                }
                interior_hit = best_l[0] > 1e-3 && best_l[1] > 1e-3 && best_l[2] > 1e-3;
            }
            if !interior_hit && best_dist2 > ring_tol2 {
                let qpa = qp.to_array();
                let gx = (((qpa[ax0] - m0) * inv0).floor().clamp(0.0, 7.0)) as usize;
                let gy = (((qpa[ax1] - m1) * inv1).floor().clamp(0.0, 7.0)) as usize;
                let cell = (gy << 3) + gx;
                for (w_idx, &bits_init) in grid[cell][..words].iter().enumerate() {
                    let mut bits = bits_init;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let ci = (w_idx << 6) + tz;
                        if ci >= n_coarse {
                            break;
                        }
                        let ti = ws.fem_alive[ci];
                        let ct = ws.tris[ti];
                        let (cp, lam) = closest_point_on_triangle(
                            qp,
                            ws.local_pos[ct[0] as usize],
                            ws.local_pos[ct[1] as usize],
                            ws.local_pos[ct[2] as usize],
                        );
                        let d2 = cp.distance_squared(qp);
                        if d2 < best_dist2 {
                            best_dist2 = d2;
                            best_ti = ti;
                            best_l = lam;
                        }
                    }
                }
            }

            // No surviving one-ring or grid hit (e.g. a pruned card):
            // never project its normal onto an unrelated fallback face.
            if !best_dist2.is_finite() {
                continue;
            }
            let ct = ws.tris[best_ti];
            let mut locked_contrib = [0.0_f64; 3];
            for k in 0..3 {
                let vk = ct[k] as usize;
                if ws.local_locked[vk] || ws.wedge_next[vk] as usize != vk {
                    let lk = f64::from(best_l[k]);
                    let nk = ws.local_nrm[vk];
                    locked_contrib[0] += lk * f64::from(nk.x);
                    locked_contrib[1] += lk * f64::from(nk.y);
                    locked_contrib[2] += lk * f64::from(nk.z);
                }
            }
            let rem = [
                f64::from(qn.x) - locked_contrib[0],
                f64::from(qn.y) - locked_contrib[1],
                f64::from(qn.z) - locked_contrib[2],
            ];
            for i in 0..3 {
                let vi = ct[i] as usize;
                if ws.local_locked[vi] || ws.wedge_next[vi] as usize != vi {
                    // Preserve sharp seam wedge normals instead of blurring them across hard creases.
                    continue;
                }
                let li = f64::from(best_l[i]);
                let wli = qw * li;
                ws.fem_diag[vi] += wli * li;
                ws.fem_rhs[vi][0] += wli * rem[0];
                ws.fem_rhs[vi][1] += wli * rem[1];
                ws.fem_rhs[vi][2] += wli * rem[2];
                for j in 0..3 {
                    if i == j {
                        continue;
                    }
                    let vj = ct[j] as usize;
                    if ws.local_locked[vj] || ws.wedge_next[vj] as usize != vj {
                        continue;
                    }
                    let val = wli * f64::from(best_l[j]);
                    if let Some(entry) = ws.fem_adj[vi].iter_mut().find(|(k, _)| *k == vj as u32) {
                        entry.1 += val;
                    } else {
                        ws.fem_adj[vi].push((vj as u32, val));
                    }
                }
            }
        }
    }

    let mut sum_diag = 0.0_f64;
    let mut free_count = 0u32;
    for (vi, &d) in ws.fem_diag.iter().enumerate().take(nv) {
        if !ws.local_locked[vi] && d > 0.0 {
            sum_diag += d;
            free_count += 1;
        }
    }
    if free_count == 0 {
        return;
    }
    let avg_diag = sum_diag / f64::from(free_count);
    ws.fem_sol.clear();
    ws.fem_sol.reserve(nv);
    for n in &ws.local_nrm {
        ws.fem_sol
            .push([f64::from(n.x), f64::from(n.y), f64::from(n.z)]);
    }
    for vi in 0..nv {
        if ws.local_locked[vi] || ws.fem_diag[vi] <= 0.0 {
            continue;
        }
        let reg = (ws.fem_diag[vi] * 0.015).max(avg_diag * 0.003) + 1e-18;
        ws.fem_diag[vi] += reg;
        ws.fem_rhs[vi][0] += reg * ws.fem_sol[vi][0];
        ws.fem_rhs[vi][1] += reg * ws.fem_sol[vi][1];
        ws.fem_rhs[vi][2] += reg * ws.fem_sol[vi][2];
    }
    for _ in 0..6 {
        for vi in 0..nv {
            if ws.local_locked[vi] || ws.fem_diag[vi] <= 0.0 {
                continue;
            }
            let mut r = ws.fem_rhs[vi];
            for &(vj, m_ij) in &ws.fem_adj[vi] {
                let sj = ws.fem_sol[vj as usize];
                r[0] -= m_ij * sj[0];
                r[1] -= m_ij * sj[1];
                r[2] -= m_ij * sj[2];
            }
            let inv = 1.0 / ws.fem_diag[vi];
            ws.fem_sol[vi] = [r[0] * inv, r[1] * inv, r[2] * inv];
        }
    }
    for vi in 0..nv {
        if ws.local_locked[vi] || ws.fem_diag[vi] <= 0.0 {
            continue;
        }
        let s = ws.fem_sol[vi];
        let fitted =
            Vec3::new(s[0] as f32, s[1] as f32, s[2] as f32).normalize_or(ws.local_nrm[vi]);
        ws.local_nrm[vi] = if fitted.dot(ws.local_nrm[vi]) >= 0.0 {
            fitted
        } else {
            (fitted * 0.35 + ws.local_nrm[vi] * 0.65).normalize_or(ws.local_nrm[vi])
        };
    }
}
