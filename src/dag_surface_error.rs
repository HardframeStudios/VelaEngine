//! Group-local geometric error in object space. A plane residual is an RMS
//! estimate, not the distance to the finite triangles left after simplification.

use super::closest_point_on_triangle;
use glam::Vec3;

#[derive(Clone, Copy)]
pub struct SurfaceNode {
    pub lo: Vec3,
    pub hi: Vec3,
    pub start: usize,
    pub count: usize,
    pub right: usize,
}

impl SurfaceNode {
    #[inline]
    pub fn distance2(&self, p: Vec3) -> f32 {
        p.distance_squared(p.clamp(self.lo, self.hi))
    }
}

/// Rebuilt twice per group, with no global geometry or worker synchronization.
#[derive(Default)]
pub struct SurfaceScratch {
    pub faces: Vec<[Vec3; 3]>,
    pub nodes: Vec<SurfaceNode>,
    pub seen: Vec<bool>,
}

impl SurfaceScratch {
    /// Median splits keep the stack bounded even with identical centroids.
    pub fn build(&mut self, start: usize, count: usize) -> usize {
        let idx = self.nodes.len();
        let faces = &mut self.faces[start..start + count];
        let mut lo = Vec3::INFINITY;
        let mut hi = Vec3::NEG_INFINITY;
        for &[a, b, c] in faces.iter() {
            lo = lo.min(a).min(b).min(c);
            hi = hi.max(a).max(b).max(c);
        }
        self.nodes.push(SurfaceNode {
            lo,
            hi,
            start,
            count,
            right: 0,
        });
        if count > 6 {
            let ext = hi - lo;
            let axis = if ext.x >= ext.y.max(ext.z) {
                0
            } else if ext.y >= ext.z {
                1
            } else {
                2
            };
            let key = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
            let mid = count / 2;
            faces.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)));
            self.build(start, mid);
            let right = self.build(start + mid, count - mid);
            self.nodes[idx].right = right;
        }
        idx
    }

    /// Stop at any witness within the error already charged. Only a new
    /// worst sample needs an actual nearest-triangle search.
    pub fn nearest2(&self, idx: usize, p: Vec3, mut best: f32, charged: f32) -> f32 {
        let node = self.nodes[idx];
        if node.right == 0 {
            for &[a, b, c] in &self.faces[node.start..node.start + node.count] {
                let (q, _) = closest_point_on_triangle(p, a, b, c);
                best = best.min(p.distance_squared(q));
                if best <= charged {
                    break;
                }
            }
        } else {
            let left = idx + 1;
            let right = node.right;
            let dl = self.nodes[left].distance2(p);
            let dr = self.nodes[right].distance2(p);
            let (near, far, df) = if dl < dr {
                (left, right, dr)
            } else {
                (right, left, dl)
            };
            if dl.min(dr) < best {
                best = self.nearest2(near, p, best, charged);
            }
            if best > charged && df < best {
                best = self.nearest2(far, p, best, charged);
            }
        }
        best
    }

    #[inline]
    pub fn charge(&self, sample: Vec3, bound: f32) -> f32 {
        bound.max(self.nearest2(0, sample, f32::INFINITY, bound))
    }

    /// Sample vertices, edge midpoints and centroids in one direction. For
    /// unchanged faces all seven distances are zero by construction.
    pub fn measure(
        &mut self,
        src: (&[[u32; 3]], &[Vec3]),
        dst: (&[[u32; 3]], &[Vec3]),
        alive: &[bool],
        to_coarse: bool,
        mut worst2: f32,
    ) -> f32 {
        let points = |t: [u32; 3], verts: &[Vec3]| t.map(|i| verts[i as usize]);
        self.faces.clear();
        self.nodes.clear();
        self.faces.reserve(dst.0.len());
        self.nodes.reserve(dst.0.len());
        for (i, &t) in dst.0.iter().enumerate() {
            if !to_coarse || alive[i] {
                self.faces.push(points(t, dst.1));
            }
        }
        if self.faces.is_empty() {
            return worst2;
        }
        self.build(0, self.faces.len());
        self.seen.clear();
        self.seen.resize(src.1.len(), false);
        for (i, &t) in src.0.iter().enumerate() {
            if !to_coarse && !alive[i] {
                continue;
            }
            let p = points(t, src.1);
            if alive[i] && p == points(dst.0[i], dst.1) {
                continue;
            }
            for k in 0..3 {
                let v = t[k] as usize;
                if !self.seen[v] {
                    self.seen[v] = true;
                    worst2 = self.charge(p[k], worst2);
                }
                worst2 = self.charge((p[k] + p[(k + 1) % 3]) * 0.5, worst2);
            }
            let third = 1.0 / 3.0;
            worst2 = self.charge(p[0] * third + p[1] * third + p[2] * third, worst2);
        }
        worst2
    }
}
