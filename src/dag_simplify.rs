//! Parallel bottom-up watertight `G = 8` cluster DAG simplifier:
//! - Flat open-addressed dyadic position welding (no `HashMap` churn)
//! - Spatial Morton + shared-border `G = 8` cluster grouping
//! - Two-pass cross-group boundary vertex locking with Garland-Heckbert open-perimeter planes
//! - Scoped-thread parallel Probabilistic QEM (Trettner & Kobbelt 2020) with 1-RCP NR 3x3
//!   Cramer adjugate solver, strict link-condition & locked-boundary half-edge preservation
//! - 64-cell bitmask-accelerated 3-point Hammer-Stroud degree-2 FEM $L^2$ normal refitting
//! - Strictly monotone 4-ULP sphere & error propagation with 1-cluster root guarantee.

#[path = "dag_hierarchy.rs"]
pub mod hierarchy;
pub use hierarchy::*;

use crate::{
    dag::{DAG_GROUP_SIZE, DyadicLattice, MeshletRaw, morton3d_10bit, radix_sort_morton},
    geometry::Bounds,
    simd::rcp_nr_f32,
};
use glam::Vec3;
use std::{cmp::Reverse, collections::BinaryHeap};

/// Symmetric 4x4 error quadric stored as 10 `f64` coefficients + accumulated weight & face count.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quadric {
    pub a00: f64,
    pub a01: f64,
    pub a02: f64,
    pub a11: f64,
    pub a12: f64,
    pub a22: f64,
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub c: f64,
    pub weight: f64,
    pub count: u32,
}

impl Quadric {
    /// Fundamental plane quadric `w * (n . p + d)^2` with probabilistic isotropic regularization
    /// (Trettner & Kobbelt 2020) for numerical conditioning on coplanar/nearly-coplanar fans.
    #[inline]
    pub fn from_plane(n: Vec3, p: Vec3, weight: f64, sigma2: f64) -> Self {
        let (nx, ny, nz) = (n.x as f64, n.y as f64, n.z as f64);
        let (px, py, pz) = (p.x as f64, p.y as f64, p.z as f64);
        let d = -(nx * px + ny * py + nz * pz);
        // Probabilistic noise sigma2 adds sigma2 * (I - 0) centered at p: w * sigma2 * ||x - p||^2.
        let s = weight * sigma2;
        Self {
            a00: weight * nx * nx + s,
            a01: weight * nx * ny,
            a02: weight * nx * nz,
            a11: weight * ny * ny + s,
            a12: weight * ny * nz,
            a22: weight * nz * nz + s,
            b0: weight * nx * d - s * px,
            b1: weight * ny * d - s * py,
            b2: weight * nz * d - s * pz,
            c: weight * d * d + s * (px * px + py * py + pz * pz),
            weight,
            count: 1,
        }
    }

    #[inline]
    pub fn add_assign(&mut self, o: &Self) {
        self.a00 += o.a00;
        self.a01 += o.a01;
        self.a02 += o.a02;
        self.a11 += o.a11;
        self.a12 += o.a12;
        self.a22 += o.a22;
        self.b0 += o.b0;
        self.b1 += o.b1;
        self.b2 += o.b2;
        self.c += o.c;
        self.weight += o.weight;
        self.count = self.count.saturating_add(o.count);
    }

    #[inline]
    pub fn sum(&self, o: &Self) -> Self {
        let mut s = *self;
        s.add_assign(o);
        s
    }

    #[inline]
    pub fn evaluate(&self, p: Vec3) -> f64 {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        let v = x * (self.a00 * x + 2.0 * self.a01 * y + 2.0 * self.a02 * z + 2.0 * self.b0)
            + y * (self.a11 * y + 2.0 * self.a12 * z + 2.0 * self.b1)
            + z * (self.a22 * z + 2.0 * self.b2)
            + self.c;
        v.max(0.0)
    }

    /// Solve `A p = -b` via 3x3 Cramer adjugate + 1-RCP NR reciprocal (`simd::rcp_nr_f32`).
    #[inline]
    pub fn solve_optimal(&self, p0: Vec3, p1: Vec3) -> Vec3 {
        let c00 = self.a11 * self.a22 - self.a12 * self.a12;
        let c01 = self.a02 * self.a12 - self.a01 * self.a22;
        let c02 = self.a01 * self.a12 - self.a02 * self.a11;
        let c11 = self.a00 * self.a22 - self.a02 * self.a02;
        let c12 = self.a01 * self.a02 - self.a00 * self.a12;
        let c22 = self.a00 * self.a11 - self.a01 * self.a01;
        let det = self.a00 * c00 + self.a01 * c01 + self.a02 * c02;
        let trace = (self.a00 + self.a11 + self.a22).abs().max(1.0);
        let mid = (p0 + p1) * 0.5;
        let edge_len = p0.distance(p1);

        if det.abs() > 1e-10 * trace * trace * trace {
            let inv_det = if det.abs() < 1e20 && det.abs() > 1e-20 {
                let s = if det < 0.0 { -1.0_f64 } else { 1.0_f64 };
                let r = f64::from(rcp_nr_f32(det.abs() as f32));
                // One f64 Newton-Raphson refinement lifts 24-bit NR reciprocal to full 48-bit accuracy.
                let r = r * (2.0 - det.abs() * r);
                s * r
            } else {
                1.0 / det
            };
            let px = -(c00 * self.b0 + c01 * self.b1 + c02 * self.b2) * inv_det;
            let py = -(c01 * self.b0 + c11 * self.b1 + c12 * self.b2) * inv_det;
            let pz = -(c02 * self.b0 + c12 * self.b1 + c22 * self.b2) * inv_det;
            let cand = Vec3::new(px as f32, py as f32, pz as f32);
            if cand.is_finite() && cand.distance(mid) <= 0.85 * edge_len + 1e-5 {
                return cand;
            }
        }

        // Analytical 1D optimum along segment p(t) = p0 + t * d, t in [0, 1].
        let d = p1 - p0;
        let (dx, dy, dz) = (d.x as f64, d.y as f64, d.z as f64);
        let (x0, y0, z0) = (p0.x as f64, p0.y as f64, p0.z as f64);
        let adx = self.a00 * dx + self.a01 * dy + self.a02 * dz;
        let ady = self.a01 * dx + self.a11 * dy + self.a12 * dz;
        let adz = self.a02 * dx + self.a12 * dy + self.a22 * dz;
        let qa = dx * adx + dy * ady + dz * adz;
        if qa > 1e-18 {
            let g0 = self.a00 * x0 + self.a01 * y0 + self.a02 * z0 + self.b0;
            let g1 = self.a01 * x0 + self.a11 * y0 + self.a12 * z0 + self.b1;
            let g2 = self.a02 * x0 + self.a12 * y0 + self.a22 * z0 + self.b2;
            let qb = dx * g0 + dy * g1 + dz * g2;
            let t = (-qb / qa).clamp(0.0, 1.0) as f32;
            return p0 + d * t;
        }
        if self.evaluate(p0) <= self.evaluate(p1) {
            p0
        } else {
            p1
        }
    }
}

/// Group active level clusters into spatial + shared-border groups of size `target_g` (`G = 8`).
pub fn group_level_clusters(
    clusters: &[MeshletRaw],
    pos_remap: &[u32],
    canon_count: usize,
    bounds: Bounds,
    target_g: usize,
) -> Vec<Vec<usize>> {
    let nc = clusters.len();
    if nc == 0 {
        return Vec::new();
    }
    let max_g = target_g.clamp(2, DAG_GROUP_SIZE);
    if nc <= max_g {
        return vec![(0..nc).collect()];
    }

    let min_b = bounds.center - bounds.half_size;
    let inv_ext = Vec3::ONE / (bounds.half_size * 2.0).max(Vec3::splat(1e-5));
    let mut order: Vec<(u32, u32)> = clusters
        .iter()
        .enumerate()
        .map(|(i, c)| (morton3d_10bit(c.center, min_b, inv_ext), i as u32))
        .collect();
    radix_sort_morton(&mut order);

    // Build flat CSR `canonical_vert -> cluster_id` for shared-border affinity (skipping hubs > 16).
    let mut v_stamp = vec![u32::MAX; canon_count];
    let mut deg = vec![0u32; canon_count];
    for (ci, c) in clusters.iter().enumerate() {
        let ci_u = ci as u32;
        for &t in &c.tris {
            for &vi in &t {
                let cv = pos_remap[vi as usize] as usize;
                if v_stamp[cv] != ci_u {
                    v_stamp[cv] = ci_u;
                    deg[cv] = deg[cv].saturating_add(1);
                }
            }
        }
    }
    let mut csr_off = vec![0u32; canon_count + 1];
    for v in 0..canon_count {
        let d = if (2..=16).contains(&deg[v]) {
            deg[v]
        } else {
            0
        };
        csr_off[v + 1] = csr_off[v] + d;
    }
    let total_adj = csr_off[canon_count] as usize;
    let mut csr_cur = csr_off[..canon_count].to_vec();
    let mut csr_adj = vec![0u32; total_adj];
    v_stamp.fill(u32::MAX);
    for (ci, c) in clusters.iter().enumerate() {
        let ci_u = ci as u32;
        for &t in &c.tris {
            for &vi in &t {
                let cv = pos_remap[vi as usize] as usize;
                if (2..=16).contains(&deg[cv]) && v_stamp[cv] != ci_u {
                    v_stamp[cv] = ci_u;
                    let p = csr_cur[cv] as usize;
                    csr_cur[cv] = (p + 1) as u32;
                    csr_adj[p] = ci_u;
                }
            }
        }
    }

    // Build compact L1-resident `cluster -> [(neighbor_cluster, shared_border_verts)]` graph once.
    let mut c_adj: Vec<Vec<(u32, u16)>> = vec![Vec::new(); nc];
    for v in 0..canon_count {
        let s = csr_off[v] as usize;
        let e = csr_off[v + 1] as usize;
        if e - s < 2 {
            continue;
        }
        let slice = &csr_adj[s..e];
        for &ca in slice {
            let adj = &mut c_adj[ca as usize];
            for &cb in slice {
                if ca == cb {
                    continue;
                }
                if let Some(entry) = adj.iter_mut().find(|x| x.0 == cb) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    adj.push((cb, 1));
                }
            }
        }
    }

    // Greedy group growth seeded in Morton order maximizing shared vertices - distance.
    let mut assigned = vec![false; nc];
    let mut cand_stamp = vec![0u32; nc];
    let mut cand_shared = vec![0u32; nc];
    let mut cand_list = Vec::with_capacity(64);
    let mut stamp = 0u32;
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(nc.div_ceil(target_g) + 4);
    let mut singles: Vec<usize> = Vec::new();

    for &(_, seed_u) in &order {
        let seed = seed_u as usize;
        if assigned[seed] {
            continue;
        }
        let mut g = Vec::with_capacity(max_g);
        g.push(seed);
        assigned[seed] = true;
        let mut center_sum = clusters[seed].center;

        while g.len() < target_g {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                cand_stamp.fill(0);
                stamp = 1;
            }
            let cur_s = stamp;
            cand_list.clear();
            for &ci in &g {
                for &(nb_u, w) in &c_adj[ci] {
                    let nb = nb_u as usize;
                    if assigned[nb] {
                        continue;
                    }
                    if cand_stamp[nb] != cur_s {
                        cand_stamp[nb] = cur_s;
                        cand_shared[nb] = u32::from(w);
                        cand_list.push(nb);
                    } else {
                        cand_shared[nb] += u32::from(w);
                    }
                }
            }
            if cand_list.is_empty() {
                break;
            }
            let g_center = center_sum / (g.len() as f32);
            let mut best = usize::MAX;
            let mut best_score = f32::NEG_INFINITY;
            for &nb in &cand_list {
                let d = clusters[nb].center.distance(g_center);
                let score = (cand_shared[nb] as f32) * 4.0 - d * 0.5;
                if score > best_score {
                    best_score = score;
                    best = nb;
                }
            }
            if best == usize::MAX {
                break;
            }
            assigned[best] = true;
            center_sum += clusters[best].center;
            g.push(best);
        }

        if g.len() == 1 {
            singles.push(seed);
        } else {
            groups.push(g);
        }
    }

    // Batch any remaining spatial singletons in Morton order so disconnected parts still simplify.
    for chunk in singles.chunks(target_g) {
        if chunk.len() == 1
            && let Some(last) = groups.last_mut()
            && last.len() < max_g
        {
            last.push(chunk[0]);
        } else {
            groups.push(chunk.to_vec());
        }
    }
    groups
}

/// Two-pass cross-group boundary vertex locking: marks every canonical vertex referenced
/// by `>= 2` distinct groups at the current DAG level.
pub fn lock_group_boundaries(
    groups: &[Vec<usize>],
    clusters: &[MeshletRaw],
    pos_remap: &[u32],
    canon_count: usize,
) -> Vec<bool> {
    let mut owner = vec![u32::MAX; canon_count];
    let mut locked = vec![false; canon_count];
    for (gi, g) in groups.iter().enumerate() {
        let g_u = gi as u32;
        for &ci in g {
            for &t in &clusters[ci].tris {
                for &vi in &t {
                    let cv = pos_remap[vi as usize] as usize;
                    let o = owner[cv];
                    if o == u32::MAX {
                        owner[cv] = g_u;
                    } else if o != g_u {
                        locked[cv] = true;
                    }
                }
            }
        }
    }
    locked
}

/// Reusable per-worker scratch buffers so parallel group simplification performs zero heap churn.
#[derive(Default)]
pub struct SimplifyWorkspace {
    pub g_to_l_keys: Vec<u32>,
    pub g_to_l_vals: Vec<u32>,
    pub local_pos: Vec<Vec3>,
    pub local_nrm: Vec<Vec3>,
    pub local_locked: Vec<bool>,
    pub local_open: Vec<bool>,
    pub local_rep: Vec<u32>,
    pub local_quadrics: Vec<Quadric>,
    pub local_vtris: Vec<Vec<u32>>,
    pub local_vedges: Vec<Vec<u32>>,
    pub tris: Vec<[u32; 3]>,
    pub tri_alive: Vec<bool>,
    pub tri_fn: Vec<Vec3>,
    pub orig_tris: Vec<[u32; 3]>,
    pub orig_pos: Vec<Vec3>,
    pub orig_nrm: Vec<Vec3>,
    pub edges: Vec<(u32, u32)>,
    pub edge_cost: Vec<f32>,
    pub edge_opt: Vec<Vec3>,
    pub edge_err: Vec<f32>,
    pub heap: BinaryHeap<Reverse<(u32, u32)>>,
    pub fem_alive: Vec<usize>,
    pub fem_diag: Vec<f64>,
    pub fem_rhs: Vec<[f64; 3]>,
    pub fem_adj: Vec<Vec<(u32, f64)>>,
    pub fem_sol: Vec<[f64; 3]>,
}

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
    let denom = rcp_nr_f32((va + vb + vc).max(1e-20));
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// Fast O(1) QEM cost & optimal target vertex evaluation for heap insertion/refresh
/// (defers Link Condition & normal-flip validation to lazy pop time).
#[inline]
pub fn eval_collapse_cost(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    lattice: &DyadicLattice,
) -> Option<(f32, Vec3, f32)> {
    if u == v || ws.local_locked[u] {
        return None;
    }
    // Never pull an open outer-perimeter vertex inward into a strictly interior vertex.
    if ws.local_open[u] && !ws.local_open[v] {
        return None;
    }
    let qsum = ws.local_quadrics[u].sum(&ws.local_quadrics[v]);
    let p_u = ws.local_pos[u];
    let p_v = ws.local_pos[v];
    let p_opt = if ws.local_locked[v] || ws.local_open[v] {
        p_v
    } else {
        Vec3::from(lattice.snap(qsum.solve_optimal(p_u, p_v).to_array()))
    };
    let raw_q = qsum.evaluate(p_opt);
    let tot_w = qsum.weight.max(1e-12);
    let avg_w = (tot_w / (qsum.count.max(1) as f64)).max(1e-12);
    let qem_err = (raw_q / tot_w).sqrt() as f32;
    let edge_len = p_u.distance(p_v);
    let n_u = ws.local_nrm[u];
    let n_v = ws.local_nrm[v];
    let perp = (p_opt - p_u)
        .dot(n_u)
        .abs()
        .max((p_opt - p_v).dot(n_v).abs());
    let crease = edge_len * ((1.0 - n_u.dot(n_v)).max(0.0) * 0.5).sqrt() * 0.25;
    let world_err = qem_err.max(perp * 0.65).max(crease);
    let lock_mult = if ws.local_locked[v] { 2.0 } else { 1.0 };
    let cost = (raw_q + (f64::from(crease * crease) * 16.0) * lock_mult * avg_w) as f32;
    Some((cost, p_opt, world_err))
}

/// Exact topological Link Condition, locked-boundary half-edge guard, and `sqrt`-free /
/// division-free normal-flip guard executed lazily when an edge pops at the top of the heap.
pub fn can_collapse_topological(ws: &SimplifyWorkspace, u: usize, v: usize, p_opt: Vec3) -> bool {
    if u == v || ws.local_locked[u] {
        return false;
    }
    if ws.local_open[u] && !ws.local_open[v] {
        return false;
    }

    // Single stack-resident pass over alive triangles of `u`: collect unique neighbors `u_nbs`
    // with their incident triangle multiplicity `u_cnt`, plus `shared_tris` and opposite `shared_w`.
    let mut u_nbs = [0u32; 32];
    let mut u_cnt = [0u8; 32];
    let mut u_deg = 0usize;
    let mut shared_tris = 0u32;
    let mut shared_w = [0u32; 2];

    for &ti_u in &ws.local_vtris[u] {
        let ti = ti_u as usize;
        if !ws.tri_alive[ti] {
            continue;
        }
        let t = ws.tris[ti];
        let has_v = t[0] as usize == v || t[1] as usize == v || t[2] as usize == v;
        if has_v {
            if shared_tris >= 2 {
                return false;
            }
            let w = if t[0] as usize != u && t[0] as usize != v {
                t[0]
            } else if t[1] as usize != u && t[1] as usize != v {
                t[1]
            } else {
                t[2]
            };
            shared_w[shared_tris as usize] = w;
            shared_tris += 1;
        }
        for &nb in &t {
            let nbu = nb as usize;
            if nbu == u || nbu == v {
                continue;
            }
            let mut pos = u_deg;
            for (k, &cand) in u_nbs.iter().enumerate().take(u_deg) {
                if cand == nb {
                    pos = k;
                    break;
                }
            }
            if pos == u_deg {
                if u_deg >= 32 {
                    return false;
                }
                u_nbs[u_deg] = nb;
                u_cnt[u_deg] = 1;
                u_deg += 1;
            } else {
                u_cnt[pos] = u_cnt[pos].saturating_add(1);
            }
        }
    }
    if shared_tris == 0 {
        return false;
    }

    // Locked-boundary edge preservation using already-counted `u_cnt` (zero nested loops).
    if ws.local_locked[v] {
        for &w in &shared_w[..shared_tris as usize] {
            if ws.local_locked[w as usize] {
                let mut uw_tris = 0u8;
                for k in 0..u_deg {
                    if u_nbs[k] == w {
                        uw_tris = u_cnt[k];
                        break;
                    }
                }
                if uw_tris < 2 {
                    return false;
                }
            }
        }
    }

    // Single pass over alive triangles of `v` for strict Link Condition `|N(u) ∩ N(v)| == shared_tris`.
    let mut common = 0u32;
    for &ti_v in &ws.local_vtris[v] {
        let ti = ti_v as usize;
        if !ws.tri_alive[ti] {
            continue;
        }
        for &nb in &ws.tris[ti] {
            let nbu = nb as usize;
            if nbu == u || nbu == v {
                continue;
            }
            for item in u_nbs.iter_mut().take(u_deg) {
                if *item == nb {
                    *item = u32::MAX;
                    common += 1;
                    break;
                }
            }
        }
    }
    if common != shared_tris {
        return false;
    }

    // Division-free & `sqrt`-free normal-flip guard: `dot(c, n) / |c| < 0.2 <=> d <= 0 || d^2 < 0.04 * |c|^2`.
    for &center_v in &[u, v] {
        for &ti_u in &ws.local_vtris[center_v] {
            let ti = ti_u as usize;
            if !ws.tri_alive[ti] {
                continue;
            }
            let t = ws.tris[ti];
            let has_u = t[0] as usize == u || t[1] as usize == u || t[2] as usize == u;
            let has_v = t[0] as usize == v || t[1] as usize == v || t[2] as usize == v;
            if has_u && has_v {
                continue;
            }
            let p0 = if t[0] as usize == u || t[0] as usize == v {
                p_opt
            } else {
                ws.local_pos[t[0] as usize]
            };
            let p1 = if t[1] as usize == u || t[1] as usize == v {
                p_opt
            } else {
                ws.local_pos[t[1] as usize]
            };
            let p2 = if t[2] as usize == u || t[2] as usize == v {
                p_opt
            } else {
                ws.local_pos[t[2] as usize]
            };
            let cross = (p1 - p0).cross(p2 - p0);
            let len2 = cross.length_squared();
            if len2 <= 1e-18 {
                return false;
            }
            let d = cross.dot(ws.tri_fn[ti]);
            if d <= 0.0 || d * d < 0.04 * len2 {
                return false;
            }
        }
    }
    true
}

/// Evaluate candidate directed collapse `u -> v` (keeping `v`, removing `u`).
/// Returns `Some((cost, p_opt, world_err))` if topologically valid and non-flipping.
pub fn eval_collapse(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    lattice: &DyadicLattice,
) -> Option<(f32, Vec3, f32)> {
    let (cost, p_opt, err) = eval_collapse_cost(ws, u, v, lattice)?;
    can_collapse_topological(ws, u, v, p_opt).then_some((cost, p_opt, err))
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
    let ext = (max_p - min_p).max(Vec3::splat(1e-5));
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

    let n_coarse = ws.fem_alive.len().min(512);
    let mut grid = [[0u64; 8]; 64];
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
    let ring_tol2 = (collapse_err * collapse_err * 2.25).max(1e-8);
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
        if area <= 1e-12 {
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
            let mut best_l = [1.0 / 3.0; 3];

            // 1. Fast seed via union-find representative 1-rings (`rep0`, plus `rep1` if distinct).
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
            // 2. O(1) 8x8 dominant-axes bitmask fallback only when outside interior/ring tolerance.
            if !interior_hit && best_dist2 > ring_tol2 {
                let qpa = qp.to_array();
                let gx = (((qpa[ax0] - m0) * inv0).floor().clamp(0.0, 7.0)) as usize;
                let gy = (((qpa[ax1] - m1) * inv1).floor().clamp(0.0, 7.0)) as usize;
                let cell = (gy << 3) + gx;
                for (w_idx, &bits_init) in grid[cell].iter().enumerate() {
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

            let ct = ws.tris[best_ti];
            let mut locked_contrib = [0.0_f64; 3];
            for k in 0..3 {
                let vk = ct[k] as usize;
                if ws.local_locked[vk] {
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
                if ws.local_locked[vi] {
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
                    if ws.local_locked[vj] {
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

    // Mild Tikhonov regularization + 12 Gauss-Seidel iterations over unlocked vertices.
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
        let reg = (ws.fem_diag[vi] * 0.015).max(avg_diag * 0.003) + 1e-12;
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
