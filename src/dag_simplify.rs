//! Parallel bottom-up watertight `G = 8` cluster DAG simplifier:
//! - Flat open-addressed dyadic position welding (no `HashMap` churn)
//! - Flat-CSR shared-border `G = 8` cluster grouping (`dag_partition.rs`)
//! - Two-pass cross-group boundary vertex locking with Garland-Heckbert open-perimeter planes
//! - Coupled canonical seam-wedge Probabilistic QEM (Trettner & Kobbelt 2020) with exact
//!   scale-invariant `f64` Cramer solver, strict link-condition & foldover guard
//! - 64-cell bitmask-accelerated Hammer-Stroud degree-2 FEM $L^2$ normal refitting (`dag_fem.rs`)
//! - Strictly monotone 4-ULP sphere & error propagation with a pinned terminal cut.

#[path = "dag_edges.rs"]
pub mod edges;
pub use edges::*;
#[path = "dag_fem.rs"]
pub mod fem;
pub use fem::*;
#[path = "dag_hierarchy.rs"]
pub mod hierarchy;
pub use hierarchy::*;
#[path = "dag_nearest.rs"]
pub mod nearest;
pub use nearest::*;
#[path = "dag_partition.rs"]
pub mod partition;
pub use partition::*;
#[path = "dag_surface_error.rs"]
pub mod surface_error;
pub use surface_error::*;

use crate::{
    dag::{DyadicLattice, MeshletScratch},
    geometry::Vertex,
};
use glam::Vec3;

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
        // Probabilistic noise sigma2 adds sigma2 * I centered at p: w * sigma2 * ||x - p||^2.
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

    /// Solve `A p = -b` via scale-invariant `f64` 3x3 Cramer adjugate + 1D segment fallback.
    #[inline]
    pub fn solve_optimal_with_quantum(&self, p0: Vec3, p1: Vec3, quantum: f32) -> Vec3 {
        let c00 = self.a11 * self.a22 - self.a12 * self.a12;
        let c01 = self.a02 * self.a12 - self.a01 * self.a22;
        let c02 = self.a01 * self.a12 - self.a02 * self.a11;
        let c11 = self.a00 * self.a22 - self.a02 * self.a02;
        let c12 = self.a01 * self.a02 - self.a00 * self.a12;
        let c22 = self.a00 * self.a11 - self.a01 * self.a01;
        let det = self.a00 * c00 + self.a01 * c01 + self.a02 * c02;
        let trace = (self.a00 + self.a11 + self.a22).abs().max(1e-30);
        let mid = (p0 + p1) * 0.5;
        let edge_len = p0.distance(p1);

        if det.abs() > 1e-10 * trace * trace * trace {
            let inv_det = 1.0 / det;
            let px = -(c00 * self.b0 + c01 * self.b1 + c02 * self.b2) * inv_det;
            let py = -(c01 * self.b0 + c11 * self.b1 + c12 * self.b2) * inv_det;
            let pz = -(c02 * self.b0 + c12 * self.b1 + c22 * self.b2) * inv_det;
            let cand = Vec3::new(px as f32, py as f32, pz as f32);
            if cand.is_finite() && cand.distance(mid) <= 0.85 * edge_len + quantum * 2.0 {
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
        if qa > 1e-30 {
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

    /// Solve `A p = -b` with default trust-region floor (`1e-5`).
    #[inline]
    pub fn solve_optimal(&self, p0: Vec3, p1: Vec3) -> Vec3 {
        self.solve_optimal_with_quantum(p0, p1, 1e-5)
    }
}

/// The least height over its longest edge of a face that a collapse may
/// leave between three locked vertices: under it the corner it leans on is
/// within some fourteen degrees of straight. See
/// [`can_collapse_topological_scaled`].
pub const LOCKED_FACE_HEIGHT: f32 = 1.0 / 16.0;

/// Running totals over the faces of a group that decide whether it is a
/// sheet: a surface whose faces, a few slivers aside, all clearly face one
/// axis, each either way, so that it projects along it without folding.
///
/// The slivers are measured by area, not counted out by one face: a
/// zero-area face, or the upright ear that an earlier level left between
/// three vertices of a straight border, has no say over a thousand others.
#[derive(Clone, Copy, Debug, Default)]
pub struct SheetTally {
    /// Twice the area of all faces.
    pub area: f32,
    /// Per axis, twice the area of the faces that do not clearly face it.
    pub steep: Vec3,
    /// Per axis, twice the area of the projection of the faces along it.
    pub footprint: Vec3,
}

impl SheetTally {
    /// A face clearly faces an axis with more than this of its unit normal
    /// along it, either way: about 81 degrees off at most.
    pub const FACING: f32 = 0.15;
    /// The share of the area of a sheet that may not clearly face its axis.
    pub const STEEP_AREA: f32 = 1.0 / 64.0;

    /// Count a face of unit normal `normal`, zero if it has no area, and
    /// of edge cross product `cross`.
    #[inline]
    pub fn add(&mut self, cross: Vec3, normal: Vec3) {
        let area = cross.length();
        self.area += area;
        self.footprint += cross.abs();
        self.steep += Vec3::select(
            normal.abs().cmple(Vec3::splat(Self::FACING)),
            Vec3::splat(area),
            Vec3::ZERO,
        );
    }

    /// Count the faces of `other` too.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.area += other.area;
        self.steep += other.steep;
        self.footprint += other.footprint;
    }

    /// The axis of the sheet, if the faces make one: of those that nearly
    /// all of the area clearly faces, the one with the largest footprint.
    /// The same for a surface and for its reversed copy.
    pub fn axis(&self) -> Option<usize> {
        let allowed = self.area * Self::STEEP_AREA;
        (0..3)
            .filter(|&k| self.steep[k] <= allowed && self.footprint[k] > 0.0)
            .max_by(|&a, &b| self.footprint[a].total_cmp(&self.footprint[b]))
    }

    /// Triangles summed at a time by [`Self::of_mesh`], whatever the number
    /// of workers, so that the total has the same bits on every machine.
    pub const BLOCK: usize = 1 << 15;

    /// The tally of a whole mesh. A mesh that is one sheet, as a terrain is,
    /// keeps its axis in every group of every level: a group left to choose
    /// may take another one where the surface is steep, and what it builds
    /// to face that one squarely can stand upright along the axis of the next
    /// group to hold it.
    pub fn of_mesh(vertices: &[Vertex], indices: &[u32], workers: usize) -> Self {
        let span = Self::BLOCK * 3;
        let blocks = indices.len().div_ceil(span);
        let parts = crate::workers::parallel_map(blocks, workers, |block| {
            let end = ((block + 1) * span).min(indices.len());
            let mut sum = Self::default();
            for corners in indices[block * span..end].as_chunks::<3>().0 {
                let [a, b, c] = corners.map(|i| Vec3::from(vertices[i as usize].position));
                let cross = (b - a).cross(c - a);
                sum.add(cross, cross.normalize_or_zero());
            }
            sum
        });
        parts.iter().fold(Self::default(), |mut sum, part| {
            sum.merge(part);
            sum
        })
    }
}

/// Reusable per-worker scratch buffers so parallel group simplification performs zero heap churn.
#[derive(Default)]
pub struct SimplifyWorkspace {
    #[cfg(feature = "dag-uv")]
    pub uv_targets: Option<[u32; 2]>,
    #[cfg(feature = "dag-uv")]
    pub local_uvs: Vec<[f32; 2]>,
    #[cfg(feature = "asset-light")]
    pub lit: super::GroupLight,
    pub surface: SurfaceScratch,
    pub g_to_l_keys: Vec<u32>,
    pub g_to_l_vals: Vec<u32>,
    pub local_pos: Vec<Vec3>,
    pub local_nrm: Vec<Vec3>,
    pub local_locked: Vec<bool>,
    pub local_open: Vec<bool>,
    pub local_rep: Vec<u32>,
    /// Dense local canonical position ID per local wedge vertex.
    pub local_canon: Vec<u32>,
    /// Primary head wedge vertex index for each local canonical position ID.
    pub canon_head: Vec<u32>,
    /// Circular singly-linked ring connecting all normal-split wedges sharing a canonical position.
    pub wedge_next: Vec<u32>,
    pub local_quadrics: Vec<Quadric>,
    pub local_vtris: Vec<Vec<u32>>,
    pub local_vedges: Vec<Vec<u32>>,
    pub tris: Vec<[u32; 3]>,
    pub tri_alive: Vec<bool>,
    pub tri_fn: Vec<Vec3>,
    /// The axis along which the group is a sheet, see [`SheetTally`]: that
    /// of the whole mesh if it is one, else that of the faces of the group.
    pub projection_axis: Option<usize>,
    /// Group-start geometric face normal (or `Vec3::ZERO` for initially degenerate triangles).
    pub tri_orig_fn: Vec<Vec3>,
    pub orig_tris: Vec<[u32; 3]>,
    pub orig_pos: Vec<Vec3>,
    pub orig_nrm: Vec<Vec3>,
    pub edges: Vec<(u32, u32)>,
    pub edge_cost: Vec<f32>,
    pub edge_opt: Vec<Vec3>,
    pub edge_err: Vec<f32>,
    pub heap: EdgeHeap,
    /// Start of the edges of each lower vertex in `edge_hi`, for the sort.
    pub edge_start: Vec<u32>,
    /// The higher vertex of each face edge, grouped by its lower vertex.
    pub edge_hi: Vec<u32>,
    pub dirty_edges: Vec<u32>,
    pub u_wedges: Vec<u32>,
    pub v_wedges: Vec<u32>,
    pub live_vert_seen: Vec<u32>,
    pub live_vert_epoch: u32,
    pub compact_map: Vec<u32>,
    pub out_verts: Vec<Vertex>,
    pub out_tris: Vec<[u32; 3]>,
    pub morton: Vec<(u32, u32)>,
    pub meshlet_scratch: MeshletScratch,
    pub comp_parent: Vec<u32>,
    pub comp_id: Vec<u32>,
    pub comp_tri_count: Vec<u32>,
    pub comp_area: Vec<f32>,
    pub comp_locked: Vec<bool>,
    pub comp_min: Vec<Vec3>,
    pub comp_max: Vec<Vec3>,
    pub comp_cent: Vec<Vec3>,
    pub comp_rad: Vec<f32>,
    pub comp_pinned: Vec<bool>,
    pub comp_ranked: Vec<(f32, u32)>,
    pub orig_comp_of_tri: Vec<u32>,
    pub orig_comp_of_canon: Vec<u32>,
    pub orig_comp_area: Vec<f32>,
    pub orig_comp_rad: Vec<f32>,
    pub surv_comp_area: Vec<f32>,
    pub fem_alive: Vec<usize>,
    pub fem_diag: Vec<f64>,
    pub fem_rhs: Vec<[f64; 3]>,
    pub fem_adj: Vec<Vec<(u32, f64)>>,
    pub fem_sol: Vec<[f64; 3]>,
    /// Squared distance from the centroid of each original face to a
    /// surviving face, where the normal refit projected it onto one. Empty or
    /// infinite where it did not.
    pub centroid_d2: Vec<f32>,
    /// The surviving faces around each vertex that original faces collapsed
    /// onto, gathered when the first of those faces asks for them.
    pub fem_rings: NearFaces,
    /// The run of each vertex in `fem_rings`.
    pub fem_ring_of: Vec<FaceRun>,
    /// The candidates of a wider search for one quadrature point.
    pub fem_wide: NearFaces,
}

impl SimplifyWorkspace {
    /// Match oriented faces by exact wedge IDs, not just positions. UV seams,
    /// reverse-wound back faces and the original leaf geometry survive.
    pub fn has_face(&self, [a, b, c]: [u32; 3]) -> bool {
        self.local_vtris[a as usize].iter().any(|&id| {
            let t = self.tris[id as usize];
            t == [a, b, c] || t == [b, c, a] || t == [c, a, b]
        })
    }
}

/// Zero-allocation iterator over every wedge index in a circular `wedge_next` ring.
pub struct WedgeRingIter<'a> {
    pub wedge_next: &'a [u32],
    pub start: usize,
    pub cur: usize,
    pub done: bool,
}

impl Iterator for WedgeRingIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.done {
            return None;
        }
        let out = self.cur;
        let next = self.wedge_next[out] as usize;
        if next == self.start {
            self.done = true;
        } else {
            self.cur = next;
        }
        Some(out)
    }
}

/// Iterate over every wedge vertex in `start`'s circular seam ring without any fixed cap.
#[inline]
pub fn wedge_ring_iter(wedge_next: &[u32], start: usize) -> WedgeRingIter<'_> {
    WedgeRingIter {
        wedge_next,
        start,
        cur: start,
        done: false,
    }
}

/// Fast O(1) QEM cost & optimal target vertex evaluation for heap insertion/refresh
/// (sums quadrics across coupled seam wedges; defers Link Condition & flip validation to pop time).
#[inline]
pub fn eval_collapse_cost(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    lattice: &DyadicLattice,
) -> Option<(f32, Vec3, f32)> {
    eval_collapse_candidate(ws, u, v, lattice, false)
}

/// Evaluate the QEM optimum, or a fixed endpoint for a constrained retry.
pub fn eval_collapse_candidate(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    lattice: &DyadicLattice,
    fixed: bool,
) -> Option<(f32, Vec3, f32)> {
    if u == v || ws.local_locked[u] {
        return None;
    }
    // Never pull an open outer-perimeter vertex inward into a strictly interior vertex.
    if ws.local_open[u] && !ws.local_open[v] {
        return None;
    }
    let p_u = ws.local_pos[u];
    let p_v = ws.local_pos[v];
    let single_wedge = ws.wedge_next[u] as usize == u && ws.wedge_next[v] as usize == v;

    let qsum = if single_wedge {
        ws.local_quadrics[u].sum(&ws.local_quadrics[v])
    } else {
        let mut q = Quadric::default();
        for wu in wedge_ring_iter(&ws.wedge_next, u) {
            q.add_assign(&ws.local_quadrics[wu]);
        }
        for wv in wedge_ring_iter(&ws.wedge_next, v) {
            q.add_assign(&ws.local_quadrics[wv]);
        }
        q
    };

    let p_opt = if fixed || ws.local_locked[v] || ws.local_open[v] {
        p_v
    } else {
        Vec3::from(
            lattice.snap(
                qsum.solve_optimal_with_quantum(p_u, p_v, lattice.quantum)
                    .to_array(),
            ),
        )
    };
    let raw_q = qsum.evaluate(p_opt);
    let tot_w = qsum.weight.max(1e-30);
    let avg_w = (tot_w / (qsum.count.max(1) as f64)).max(1e-30);
    let qem_err = (raw_q / tot_w).sqrt() as f32;
    let edge_len = p_u.distance(p_v);

    let (perp, crease) = if single_wedge {
        let n_u = ws.local_nrm[u];
        let n_v = ws.local_nrm[v];
        let perp = (p_opt - p_u)
            .dot(n_u)
            .abs()
            .max((p_opt - p_v).dot(n_v).abs());
        let crease = edge_len * ((1.0 - n_u.dot(n_v)).max(0.0) * 0.5).sqrt() * 0.25;
        (perp, crease)
    } else {
        let du = p_opt - p_u;
        let dv = p_opt - p_v;
        let mut perp = 0.0_f32;
        let mut min_best_dot = 1.0_f32;
        for wu in wedge_ring_iter(&ws.wedge_next, u) {
            let n_u = ws.local_nrm[wu];
            perp = perp.max(du.dot(n_u).abs());
            let mut best_dot = -1.0_f32;
            for wv in wedge_ring_iter(&ws.wedge_next, v) {
                best_dot = best_dot.max(n_u.dot(ws.local_nrm[wv]));
            }
            min_best_dot = min_best_dot.min(best_dot);
        }
        for wv in wedge_ring_iter(&ws.wedge_next, v) {
            perp = perp.max(dv.dot(ws.local_nrm[wv]).abs());
        }
        let crease = edge_len * ((1.0 - min_best_dot).max(0.0) * 0.5).sqrt() * 0.25;
        (perp, crease)
    };

    let world_err = qem_err.max(perp * 0.65).max(crease);
    let lock_mult = if ws.local_locked[v] { 2.0 } else { 1.0 };
    let cost = (raw_q + (f64::from(crease * crease) * 16.0) * lock_mult * avg_w) as f32;
    Some((cost, p_opt, world_err))
}

/// Update a canonical edge, choosing the less destructive direction for a
/// perimeter slide. On a stalled heap, also try fixed endpoints: an optimal
/// off-edge position can flip a skinny face even when an endpoint is legal.
pub fn queue_collapse(
    ws: &mut SimplifyWorkspace,
    ei: usize,
    lattice: &DyadicLattice,
    retry_min_area2: Option<f32>,
) {
    let (a, b) = ws.edges[ei];
    ws.edge_cost[ei] = f32::INFINITY;
    if a == b {
        ws.heap.remove(ei as u32);
        return;
    }
    let reverse =
        retry_min_area2.is_some() || (ws.local_open[a as usize] && ws.local_open[b as usize]);
    for (u, v) in [(a, b), (b, a)] {
        if u == b && !reverse {
            break;
        }
        let Some((cost, pos, err)) = eval_collapse_candidate(
            ws,
            u as usize,
            v as usize,
            lattice,
            retry_min_area2.is_some(),
        ) else {
            continue;
        };
        let cost = cost.max(0.0);
        if cost >= ws.edge_cost[ei] {
            continue;
        }
        if let Some(area2) = retry_min_area2
            && !can_collapse_topological_scaled(ws, u as usize, v as usize, pos, area2)
        {
            continue;
        }
        ws.edges[ei] = (u, v);
        ws.edge_cost[ei] = cost;
        ws.edge_opt[ei] = pos;
        ws.edge_err[ei] = err;
    }
    if ws.edge_cost[ei].is_finite() {
        ws.heap.set(ei as u32, ws.edge_cost[ei].to_bits());
    } else {
        ws.heap.remove(ei as u32);
    }
}

/// Fixed-capacity stack table for canonical link neighbors (fast path for `degree <= 64`).
pub struct InlineLinkNeighbors {
    pub nbs: [u32; 64],
    pub cnt: [u8; 64],
    pub len: usize,
}

/// Unbounded heap-backed table for canonical link neighbors (cold path for `degree > 64`).
pub struct WideLinkNeighbors {
    pub nbs: Vec<u32>,
    pub cnt: Vec<u8>,
    /// Place in `nbs` of each canonical vertex plus one, 0 for none: a search
    /// of `nbs` for every face would make a hub cost the square of its degree.
    pub places: Vec<u32>,
}

/// Backing store for the Link Condition neighbor set of the removed vertex `u`.
pub trait LinkNeighbors {
    /// Record one incidence of canonical neighbor `nb`; returns `false` on inline overflow.
    fn record(&mut self, nb: u32) -> bool;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn slices(&self) -> (&[u32], &[u8]);
    /// Mark `nb` visited when seen around `v`; returns `true` on the first match.
    fn take_common(&mut self, nb: u32) -> bool;
}

impl LinkNeighbors for InlineLinkNeighbors {
    #[inline]
    fn record(&mut self, nb: u32) -> bool {
        for k in 0..self.len {
            if self.nbs[k] == nb {
                self.cnt[k] = self.cnt[k].saturating_add(1);
                return true;
            }
        }
        if self.len >= self.nbs.len() {
            return false;
        }
        self.nbs[self.len] = nb;
        self.cnt[self.len] = 1;
        self.len += 1;
        true
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn slices(&self) -> (&[u32], &[u8]) {
        (&self.nbs[..self.len], &self.cnt[..self.len])
    }

    #[inline]
    fn take_common(&mut self, nb: u32) -> bool {
        for item in self.nbs.iter_mut().take(self.len) {
            if *item == nb {
                *item = u32::MAX;
                return true;
            }
        }
        false
    }
}

impl LinkNeighbors for WideLinkNeighbors {
    #[inline]
    fn record(&mut self, nb: u32) -> bool {
        let place = &mut self.places[nb as usize];
        if *place == 0 {
            self.nbs.push(nb);
            self.cnt.push(1);
            *place = self.nbs.len() as u32;
        } else {
            let cnt = &mut self.cnt[*place as usize - 1];
            *cnt = cnt.saturating_add(1);
        }
        true
    }

    #[inline]
    fn len(&self) -> usize {
        self.nbs.len()
    }

    #[inline]
    fn slices(&self) -> (&[u32], &[u8]) {
        (&self.nbs, &self.cnt)
    }

    #[inline]
    fn take_common(&mut self, nb: u32) -> bool {
        std::mem::take(&mut self.places[nb as usize]) != 0
    }
}

/// Exact topological Link Condition, locked-boundary half-edge guard, and scale-invariant
/// foldover guard executed lazily when an edge pops at the top of the heap.
pub fn can_collapse_topological_scaled(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    p_opt: Vec3,
    min_len2: f32,
) -> bool {
    if u == v || ws.local_locked[u] {
        return false;
    }
    if ws.local_open[u] && !ws.local_open[v] {
        return false;
    }
    if ws.local_canon[u] == ws.local_canon[v] {
        return false;
    }
    let mut inline = InlineLinkNeighbors {
        nbs: [0u32; 64],
        cnt: [0u8; 64],
        len: 0,
    };
    if let Some(ok) = check_collapse_link(ws, u, v, p_opt, min_len2, &mut inline) {
        return ok;
    }
    can_collapse_topological_wide(ws, u, v, p_opt, min_len2)
}

/// Cold fallback for [`can_collapse_topological_scaled`] when removed vertex `u` has more than
/// 64 distinct canonical neighbors, keeping the common path free of heap vectors and drop glue.
#[cold]
#[inline(never)]
pub fn can_collapse_topological_wide(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    p_opt: Vec3,
    min_len2: f32,
) -> bool {
    let mut wide = WideLinkNeighbors {
        nbs: Vec::with_capacity(128),
        cnt: Vec::with_capacity(128),
        places: vec![0; ws.local_canon.len()],
    };
    check_collapse_link(ws, u, v, p_opt, min_len2, &mut wide).unwrap_or(false)
}

/// Generic Link Condition + foldover check parameterized over `N` (`InlineLinkNeighbors` or
/// `WideLinkNeighbors`). Returns `None` only when `N::record` overflows.
#[inline]
pub fn check_collapse_link<N: LinkNeighbors>(
    ws: &SimplifyWorkspace,
    u: usize,
    v: usize,
    p_opt: Vec3,
    min_len2: f32,
    nbs: &mut N,
) -> Option<bool> {
    let lc_u = ws.local_canon[u];
    let lc_v = ws.local_canon[v];

    // Whether moving both ends of the edge to `p_opt` keeps the face `ti`
    // of canonical corners `cs`, which is not on the edge, the right way up
    // and off zero area. Scale-invariant and `sqrt`-free. `moved` marks a
    // face of `u`, which the collapse hands to `v`.
    let keeps_face = |ti: usize, t: [u32; 3], cs: [u32; 3], moved: bool| {
        let [p0, p1, p2] = [0, 1, 2].map(|k| {
            if cs[k] == lc_u || cs[k] == lc_v {
                p_opt
            } else {
                ws.local_pos[t[k] as usize]
            }
        });
        let cross = (p1 - p0).cross(p2 - p0);
        let len2 = cross.length_squared();
        if len2 <= min_len2 {
            return false;
        }
        // A face handed to a locked `v` with its two other corners locked
        // can no longer change at this level. Along a straight border those
        // three are nearly in line: an ear between two border edges, or a
        // sliver over one. None of them is left thin.
        if moved
            && ws.local_locked[v]
            && (0..3).all(|k| cs[k] == lc_u || ws.local_locked[t[k] as usize])
        {
            let longest2 = (p1 - p0)
                .length_squared()
                .max((p2 - p1).length_squared())
                .max((p0 - p2).length_squared());
            // The square of twice the area is that of the longest edge
            // times that of the height over it.
            let thin = LOCKED_FACE_HEIGHT * LOCKED_FACE_HEIGHT;
            if len2 < thin * longest2 * longest2 {
                return false;
            }
        }
        let d = cross.dot(ws.tri_fn[ti]);
        if d <= 0.0 || d * d < 0.09 * len2 {
            return false;
        }
        let orig = ws.tri_orig_fn[ti];
        // A steep heightfield face can flip its footprint while its
        // 3D normal still has a positive dot with the original. A face
        // that clearly faces the axis of the sheet keeps doing so, and the
        // same way: tilting on, one collapse after another, it would stand
        // upright and leave the next level without a sheet.
        if let Some(axis) = ws.projection_axis {
            let (was, along) = (orig[axis], cross[axis]);
            let clear = SheetTally::FACING * SheetTally::FACING;
            if was.abs() > SheetTally::FACING
                && (along * was <= 0.0 || along * along <= clear * len2)
            {
                return false;
            }
        }
        !(orig.length_squared() > 0.5 && cross.dot(orig) <= 0.0)
    };

    // Count each geometric face once in the link. A second incidence with the
    // same opposite vertex must be its reversed twin, not a third sheet.
    let mut shared_tris = 0usize;
    let mut shared_w = [u32::MAX; 2];
    let mut winding = [0u8; 2];
    // The two other corners of each face of `u` that is not on the edge,
    // for the link edge below, as long as they fit.
    let mut u_sides = [[0u32; 2]; 64];
    let mut u_faces = 0usize;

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
            let has_v = cs[0] == lc_v || cs[1] == lc_v || cs[2] == lc_v;
            let k = if cs[0] == lc_u {
                0
            } else if cs[1] == lc_u {
                1
            } else {
                2
            };
            if has_v {
                let (w, side) = if cs[(k + 1) % 3] == lc_v {
                    (cs[(k + 2) % 3], 1)
                } else {
                    (cs[(k + 1) % 3], 2)
                };
                let slot = if shared_w[0] == w {
                    0
                } else if shared_w[1] == w {
                    1
                } else {
                    if shared_tris == 2 {
                        return Some(false);
                    }
                    shared_w[shared_tris] = w;
                    shared_tris += 1;
                    shared_tris - 1
                };
                if winding[slot] & side != 0 {
                    return Some(false);
                }
                winding[slot] |= side;
            } else {
                if !keeps_face(ti, t, cs, true) {
                    return Some(false);
                }
                if let Some(sides) = u_sides.get_mut(u_faces) {
                    *sides = [cs[(k + 1) % 3], cs[(k + 2) % 3]];
                }
                u_faces += 1;
            }
            for &nb in &cs {
                if nb == lc_u || nb == lc_v {
                    continue;
                }
                if !nbs.record(nb) {
                    return None;
                }
            }
        }
        wu = ws.wedge_next[wu] as usize;
        if wu == u {
            break;
        }
    }
    if shared_tris == 0 || (shared_tris == 2 && (winding[0] == 3) != (winding[1] == 3)) {
        return Some(false);
    }
    let layers = if winding[0] == 3 { 2 } else { 1 };
    let (u_nbs, u_cnt) = nbs.slices();
    if ws.local_open[u] {
        // Never pinch the boundary across an interior chord, collapse an
        // isolated face, or cut off a sharp corner of the perimeter.
        if shared_tris != 1 || u_nbs.len() < 2 {
            return Some(false);
        }
        let mut other = None;
        for (&nb, &cnt) in u_nbs.iter().zip(u_cnt) {
            if cnt == layers && other.replace(nb).is_some() {
                return Some(false);
            }
        }
        let Some(w) = other else {
            return Some(false);
        };
        let incoming = ws.local_pos[u] - ws.local_pos[ws.canon_head[w as usize] as usize];
        let outgoing = ws.local_pos[v] - ws.local_pos[u];
        if incoming.dot(outgoing) < 0.25 * incoming.length() * outgoing.length() {
            return Some(false);
        }
    } else if shared_tris != 2 {
        return Some(false);
    }

    // Locked-boundary edge preservation using already-counted `u_cnt` (zero nested loops).
    if ws.local_locked[v] {
        for &w_lc in &shared_w[..shared_tris] {
            let w_head = ws.canon_head[w_lc as usize] as usize;
            if ws.local_locked[w_head] {
                let uw_tris = u_nbs
                    .iter()
                    .position(|&nb| nb == w_lc)
                    .map_or(0, |k| u_cnt[k]);
                if uw_tris < 2 * layers {
                    return Some(false);
                }
            }
        }
    }

    // The full link also contains edges. A common edge between the two
    // opposite vertices would collapse a tetrahedron to a double face.
    let spans_link = |cs: &[u32]| cs.contains(&shared_w[0]) && cs.contains(&shared_w[1]);
    let mut v_link_edge = false;
    // One pass over the alive faces of all wedges of `v`: the strict Link
    // Condition `|N(u) ∩ N(v)| == shared_tris`, and the faces off the edge.
    let mut common = 0usize;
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
            for &nb in &cs {
                if nb == lc_u || nb == lc_v {
                    continue;
                }
                if nbs.take_common(nb) {
                    common += 1;
                }
            }
            if !cs.contains(&lc_u) {
                v_link_edge |= spans_link(&cs);
                if !keeps_face(ti, t, cs, false) {
                    return Some(false);
                }
            }
        }
        wv = ws.wedge_next[wv] as usize;
        if wv == v {
            break;
        }
    }
    if common != shared_tris {
        return Some(false);
    }
    if shared_tris == 2 && v_link_edge {
        let u_link_edge = if u_faces <= u_sides.len() {
            u_sides[..u_faces].iter().any(|sides| spans_link(sides))
        } else {
            // More faces around `u` than were kept: look at them again.
            wedge_ring_iter(&ws.wedge_next, u).any(|wu| {
                ws.local_vtris[wu].iter().any(|&ti| {
                    let cs = ws.tris[ti as usize].map(|w| ws.local_canon[w as usize]);
                    ws.tri_alive[ti as usize] && !cs.contains(&lc_v) && spans_link(&cs)
                })
            })
        };
        if u_link_edge {
            return Some(false);
        }
    }
    Some(true)
}

/// Topological Link Condition + foldover guard with default `1e-18` area^2 threshold.
pub fn can_collapse_topological(ws: &SimplifyWorkspace, u: usize, v: usize, p_opt: Vec3) -> bool {
    can_collapse_topological_scaled(ws, u, v, p_opt, 1e-18)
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
