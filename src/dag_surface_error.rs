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

/// Faces of a sheet by the cell of a plane grid their boxes touch.
/// Simplification moves a surface by far less than a face is wide, so a
/// sample nearly always lies within the charged error of a face listed in
/// its own cell. Only a surface that projects onto the plane without folding
/// gains from this: cells of a closed shape list both of its sides.
#[derive(Default)]
pub struct SurfaceGrid {
    /// The axes of the plane.
    pub axes: [usize; 2],
    pub origin: [f32; 2],
    /// Cells per unit of length.
    pub scale: [f32; 2],
    pub dims: [u32; 2],
    /// `cells + 1` offsets into `faces`.
    pub off: Vec<u32>,
    pub faces: Vec<u32>,
}

impl SurfaceGrid {
    /// Cells per face. More cells shorten the lists and lengthen the build.
    pub const DENSITY: f32 = 2.0;
    /// Cells along one axis at most.
    pub const MAX_SIDE: f32 = 96.0;
    /// A longer list is a volume of faces, not a sheet: leave it to the tree.
    pub const MAX_LIST: usize = 12;

    #[inline]
    pub fn cell(&self, p: Vec3) -> [u32; 2] {
        let p = p.to_array();
        [0, 1].map(|k| {
            let at = (p[self.axes[k]] - self.origin[k]) * self.scale[k];
            (at.max(0.0) as u32).min(self.dims[k] - 1)
        })
    }

    /// No sheet: [`Self::near`] lists nothing.
    pub fn clear(&mut self) {
        self.off.clear();
        self.faces.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.off.is_empty()
    }

    /// Index `faces`, which lie in `lo..hi` and project along `normal`
    /// without folding.
    pub fn build(&mut self, faces: &[[Vec3; 3]], lo: Vec3, hi: Vec3, normal: usize) {
        let ext = (hi - lo).max(Vec3::splat(1e-12)).to_array();
        self.axes = [(normal + 1) % 3, (normal + 2) % 3];
        let [u, v] = self.axes;
        let cells = faces.len() as f32 * Self::DENSITY;
        let nu = (cells * ext[u] / ext[v]).sqrt().clamp(1.0, Self::MAX_SIDE);
        let nv = (cells / nu).clamp(1.0, Self::MAX_SIDE);
        self.dims = [nu as u32, nv as u32];
        self.origin = [lo.to_array()[u], lo.to_array()[v]];
        self.scale = [self.dims[0] as f32 / ext[u], self.dims[1] as f32 / ext[v]];
        let stride = self.dims[0] as usize;
        let cell_count = stride * self.dims[1] as usize;
        self.off.clear();
        self.off.resize(cell_count + 1, 0);
        let span = |grid: &Self, &[a, b, c]: &[Vec3; 3]| {
            (grid.cell(a.min(b).min(c)), grid.cell(a.max(b).max(c)))
        };
        for face in faces {
            let (lo, hi) = span(self, face);
            for row in lo[1]..=hi[1] {
                let base = row as usize * stride;
                for count in &mut self.off[base + lo[0] as usize + 1..=base + hi[0] as usize + 1] {
                    *count += 1;
                }
            }
        }
        let mut end = 0u32;
        for slot in &mut self.off[1..] {
            end += *slot;
            *slot = end - *slot;
        }
        // `off[cell + 1]` is now the start of `cell` and becomes its end below.
        self.faces.clear();
        self.faces.resize(end as usize, 0);
        for (index, face) in (0u32..).zip(faces) {
            let (lo, hi) = span(self, face);
            for row in lo[1]..=hi[1] {
                let base = row as usize * stride;
                for slot in &mut self.off[base + lo[0] as usize + 1..=base + hi[0] as usize + 1] {
                    self.faces[*slot as usize] = index;
                    *slot += 1;
                }
            }
        }
    }

    /// Whether `p` projects onto the face `[a, b, c]`, edges included. A
    /// sample within the charged error of a face projects onto it or within
    /// that error of its outline, so this passes nearly every witness for
    /// three cross products.
    #[inline]
    pub fn covers(&self, [a, b, c]: [Vec3; 3], p: Vec3) -> bool {
        let [u, v] = self.axes;
        let flat = |q: Vec3| {
            let q = q.to_array();
            [q[u], q[v]]
        };
        let (a, b, c, p) = (flat(a), flat(b), flat(c), flat(p));
        let side = |from: [f32; 2], to: [f32; 2]| {
            (to[0] - from[0]) * (p[1] - from[1]) - (to[1] - from[1]) * (p[0] - from[0])
        };
        let sides = [side(a, b), side(b, c), side(c, a)];
        !(sides.iter().any(|&s| s < 0.0) && sides.iter().any(|&s| s > 0.0))
    }

    /// The faces listed in the cell of `p`, or none where the list is long.
    #[inline]
    pub fn near(&self, p: Vec3) -> &[u32] {
        if self.is_empty() {
            return &[];
        }
        let [u, v] = self.cell(p);
        let cell = v as usize * self.dims[0] as usize + u as usize;
        let list = &self.faces[self.off[cell] as usize..self.off[cell + 1] as usize];
        if list.len() > Self::MAX_LIST {
            &[]
        } else {
            list
        }
    }
}

/// Rebuilt twice per group, with no global geometry or worker synchronization.
#[derive(Default)]
pub struct SurfaceScratch {
    pub faces: Vec<[Vec3; 3]>,
    pub nodes: Vec<SurfaceNode>,
    /// The face found within the charged error of each source vertex,
    /// `u32::MAX` until its first sample.
    pub witness: Vec<u32>,
    pub grid: SurfaceGrid,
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
    /// worst sample needs an actual nearest-triangle search. `witness` follows
    /// every face that improves on `best`.
    pub fn nearest2(
        &self,
        idx: usize,
        p: Vec3,
        mut best: f32,
        charged: f32,
        witness: &mut u32,
    ) -> f32 {
        let node = self.nodes[idx];
        if node.right == 0 {
            let faces = &self.faces[node.start..node.start + node.count];
            for (face, &[a, b, c]) in (node.start as u32..).zip(faces) {
                let (q, _) = closest_point_on_triangle(p, a, b, c);
                let d = p.distance_squared(q);
                if d < best {
                    best = d;
                    *witness = face;
                    if best <= charged {
                        break;
                    }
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
                best = self.nearest2(near, p, best, charged, witness);
            }
            if best > charged && df < best {
                best = self.nearest2(far, p, best, charged, witness);
            }
        }
        best
    }

    /// Try the faces in `near` before descending the tree: a sample mostly
    /// lies on a face that its neighbors were just charged against. The
    /// charge is the same either way, as the tree is only ever asked for a
    /// face closer than the best of them. `witness` receives the closest face
    /// seen, which is within the returned bound.
    #[inline]
    pub fn charge(&self, sample: Vec3, bound: f32, near: &[u32], witness: &mut u32) -> f32 {
        let mut seed = f32::INFINITY;
        for (i, &face) in near.iter().enumerate() {
            if near[..i].contains(&face) {
                continue;
            }
            let [a, b, c] = self.faces[face as usize];
            let (q, _) = closest_point_on_triangle(sample, a, b, c);
            let d = sample.distance_squared(q);
            if d < seed {
                seed = d;
                *witness = face;
                if d <= bound {
                    return bound;
                }
            }
        }
        for &face in self.grid.near(sample) {
            let [a, b, c] = self.faces[face as usize];
            if !self.grid.covers([a, b, c], sample) {
                continue;
            }
            let (q, _) = closest_point_on_triangle(sample, a, b, c);
            let d = sample.distance_squared(q);
            if d < seed {
                seed = d;
                *witness = face;
                if d <= bound {
                    return bound;
                }
            }
        }
        bound.max(self.nearest2(0, sample, seed, bound, witness))
    }

    /// Sample vertices, edge midpoints and centroids in one direction. For
    /// unchanged faces all seven distances are zero by construction.
    pub fn measure(
        &mut self,
        src: (&[[u32; 3]], &[Vec3]),
        dst: (&[[u32; 3]], &[Vec3]),
        alive: &[bool],
        to_coarse: bool,
        sheet: Option<usize>,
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
        let root = self.nodes[0];
        match sheet {
            Some(normal) => self.grid.build(&self.faces, root.lo, root.hi, normal),
            None => self.grid.clear(),
        }
        self.witness.clear();
        self.witness.resize(src.1.len(), u32::MAX);
        let mut last = 0u32;
        for (i, &t) in src.0.iter().enumerate() {
            if !to_coarse && !alive[i] {
                continue;
            }
            let p = points(t, src.1);
            if alive[i] && p == points(dst.0[i], dst.1) {
                continue;
            }
            let mut near = [0u32; 3];
            for k in 0..3 {
                let v = t[k] as usize;
                if self.witness[v] == u32::MAX {
                    worst2 = self.charge(p[k], worst2, &[last], &mut last);
                    self.witness[v] = last;
                }
                near[k] = self.witness[v];
            }
            for k in 0..3 {
                let n = (k + 1) % 3;
                let mid = (p[k] + p[n]) * 0.5;
                worst2 = self.charge(mid, worst2, &[last, near[k], near[n]], &mut last);
            }
            let third = 1.0 / 3.0;
            let centroid = p[0] * third + p[1] * third + p[2] * third;
            let near = [last, near[0], near[1], near[2]];
            worst2 = self.charge(centroid, worst2, &near, &mut last);
        }
        worst2
    }
}
