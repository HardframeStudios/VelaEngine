//! Distances from one point to several triangles at once.
//!
//! [`closest_distances2`] is [`super::closest_point_on_triangle`] written without
//! branches over arrays of coordinates, so the compiler turns its lanes into
//! vector instructions. There is no fused multiply-add and every lane keeps
//! the order of operations of the reference, so each result has the bits
//! that the reference returns.

use glam::Vec3;

/// Triangles of one [`TriangleBatch`].
pub const BATCH: usize = 8;

/// Corners of up to [`BATCH`] triangles: one array per coordinate of each
/// corner. Lanes past the last triangle hold whatever was there before.
#[derive(Clone, Copy, Default)]
pub struct TriangleBatch {
    pub a: [[f32; BATCH]; 3],
    pub b: [[f32; BATCH]; 3],
    pub c: [[f32; BATCH]; 3],
}

impl TriangleBatch {
    #[inline]
    pub fn set(&mut self, lane: usize, [a, b, c]: [Vec3; 3]) {
        for (k, (a, (b, c))) in (a.to_array().into_iter())
            .zip(b.to_array().into_iter().zip(c.to_array()))
            .enumerate()
        {
            self.a[k][lane] = a;
            self.b[k][lane] = b;
            self.c[k][lane] = c;
        }
    }

    #[inline]
    pub fn get(&self, lane: usize) -> [Vec3; 3] {
        let corner = |of: &[[f32; BATCH]; 3]| Vec3::new(of[0][lane], of[1][lane], of[2][lane]);
        [corner(&self.a), corner(&self.b), corner(&self.c)]
    }
}

/// What [`closest_distances2`] finds for each triangle of a batch.
#[derive(Clone, Copy, Default)]
pub struct Closest {
    /// Squared distance from the point to the triangle.
    pub d2: [f32; BATCH],
    /// Barycentric coordinates of the point of the triangle closest to it,
    /// one array per corner.
    pub lam: [[f32; BATCH]; 3],
}

/// The body of [`closest_distances2`], inlined into one copy per instruction
/// set. Every region of [`super::closest_point_on_triangle`] is evaluated and the
/// first one whose test passes is kept, as its early returns do.
#[inline(always)]
pub fn closest_distances2_lanes(p: Vec3, t: &TriangleBatch) -> Closest {
    let mut out = Closest::default();
    for i in 0..BATCH {
        let a = [t.a[0][i], t.a[1][i], t.a[2][i]];
        let b = [t.b[0][i], t.b[1][i], t.b[2][i]];
        let c = [t.c[0][i], t.c[1][i], t.c[2][i]];
        let p = [p.x, p.y, p.z];
        let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
        let dot = |u: [f32; 3], v: [f32; 3]| (u[0] * v[0]) + (u[1] * v[1]) + (u[2] * v[2]);
        let along = |from: [f32; 3], dir: [f32; 3], s: f32| {
            [
                from[0] + dir[0] * s,
                from[1] + dir[1] * s,
                from[2] + dir[2] * s,
            ]
        };
        let pick = |take: bool, u: [f32; 3], v: [f32; 3]| {
            [
                if take { u[0] } else { v[0] },
                if take { u[1] } else { v[1] },
                if take { u[2] } else { v[2] },
            ]
        };
        let ab = sub(b, a);
        let ac = sub(c, a);
        let ap = sub(p, a);
        let d1 = dot(ab, ap);
        let d2 = dot(ac, ap);
        let bp = sub(p, b);
        let d3 = dot(ab, bp);
        let d4 = dot(ac, bp);
        let vc = d1 * d4 - d3 * d2;
        let cp = sub(p, c);
        let d5 = dot(ab, cp);
        let d6 = dot(ac, cp);
        let vb = d5 * d2 - d1 * d6;
        let va = d3 * d6 - d5 * d4;

        // Inside the face, then each earlier region over it, last to first.
        let denom = 1.0 / (va + vb + vc).max(1e-20);
        let (v, w) = (vb * denom, vc * denom);
        let mut q = along(along(a, ab, v), ac, w);
        let mut lam = [1.0 - v - w, v, w];

        let on_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0);
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        q = pick(on_bc, along(b, sub(c, b), w), q);
        lam = pick(on_bc, [0.0, 1.0 - w, w], lam);

        let on_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0);
        let w = d2 / (d2 - d6).max(1e-20);
        q = pick(on_ac, along(a, ac, w), q);
        lam = pick(on_ac, [1.0 - w, 0.0, w], lam);

        let at_c = (d6 >= 0.0) & (d5 <= d6);
        q = pick(at_c, c, q);
        lam = pick(at_c, [0.0, 0.0, 1.0], lam);

        let on_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0);
        let v = d1 / (d1 - d3).max(1e-20);
        q = pick(on_ab, along(a, ab, v), q);
        lam = pick(on_ab, [1.0 - v, v, 0.0], lam);

        let at_b = (d3 >= 0.0) & (d4 <= d3);
        q = pick(at_b, b, q);
        lam = pick(at_b, [0.0, 1.0, 0.0], lam);

        let at_a = (d1 <= 0.0) & (d2 <= 0.0);
        q = pick(at_a, a, q);
        lam = pick(at_a, [1.0, 0.0, 0.0], lam);

        let away = sub(q, p);
        out.d2[i] = dot(away, away);
        out.lam[0][i] = lam[0];
        out.lam[1][i] = lam[1];
        out.lam[2][i] = lam[2];
    }
    out
}

/// [`closest_distances2`] on eight triangles per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn closest_distances2_avx2(p: Vec3, t: &TriangleBatch) -> Closest {
    closest_distances2_lanes(p, t)
}

/// For each triangle of `t`, the squared distance from `p` and the
/// barycentric coordinates of its point closest to `p`: lane by lane the bits
/// that [`super::closest_point_on_triangle`] and `distance_squared` return.
#[inline]
pub fn closest_distances2(p: Vec3, t: &TriangleBatch) -> Closest {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: AVX2 was just detected on this CPU.
        return unsafe { closest_distances2_avx2(p, t) };
    }
    closest_distances2_lanes(p, t)
}

/// Some of the triangles of a [`NearFaces`]: `len` of them from the start of
/// the batch `first`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaceRun {
    pub first: u32,
    pub len: u32,
}

impl FaceRun {
    /// No run: its triangles are still to be gathered.
    pub const UNSET: Self = Self {
        first: u32::MAX,
        len: 0,
    };
}

/// Triangles gathered once, in runs, and searched for the nearest to several
/// points.
#[derive(Default)]
pub struct NearFaces {
    pub batches: Vec<TriangleBatch>,
    /// The caller's name for the triangle in each lane of each batch.
    pub ids: Vec<[u32; BATCH]>,
    /// Batches taken by the runs so far.
    pub used: usize,
}

impl NearFaces {
    /// Forget every run. The batches are kept for the next ones.
    pub fn clear(&mut self) {
        self.used = 0;
    }

    /// An empty run after the others. Fill it before the next one begins.
    #[inline]
    pub fn begin(&self) -> FaceRun {
        FaceRun {
            first: self.used as u32,
            len: 0,
        }
    }

    /// Add a triangle to `run`, the run begun last.
    #[inline]
    pub fn push(&mut self, run: &mut FaceRun, id: u32, face: [Vec3; 3]) {
        let (batch, lane) = (
            run.first as usize + run.len as usize / BATCH,
            run.len as usize % BATCH,
        );
        if batch == self.batches.len() {
            self.batches.push(TriangleBatch::default());
            self.ids.push([0; BATCH]);
        }
        self.batches[batch].set(lane, face);
        self.ids[batch][lane] = id;
        self.used = batch + 1;
        run.len += 1;
    }

    /// The first of the triangles of `run` nearest to `p`, if it is nearer
    /// than `best`, a squared distance that is lowered to its own. With it
    /// come the barycentric coordinates of the point of it closest to `p`.
    #[inline]
    pub fn nearest(&self, run: FaceRun, p: Vec3, best: &mut f32) -> Option<(u32, [f32; 3])> {
        let mut found = None;
        let (first, len) = (run.first as usize, run.len as usize);
        for batch in first..first + len.div_ceil(BATCH) {
            let near = closest_distances2(p, &self.batches[batch]);
            let lanes = (len - (batch - first) * BATCH).min(BATCH);
            for (lane, &d2) in near.d2[..lanes].iter().enumerate() {
                if d2 < *best {
                    *best = d2;
                    found = Some((self.ids[batch][lane], near.lam.map(|of| of[lane])));
                }
            }
        }
        found
    }
}
