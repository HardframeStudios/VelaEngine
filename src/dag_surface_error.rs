//! Group-local geometric error in object space. A plane residual is an RMS
//! estimate, not the distance to the finite triangles left after simplification.

use super::{BATCH, TriangleBatch, closest_distances2, closest_point_on_triangle};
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

/// Faces by the cell of a plane grid their boxes touch.
/// Simplification moves a surface by far less than a face is wide, so a
/// sample nearly always lies within the charged error of a face listed in
/// its own cell, and of the one among them that it projects onto. A surface
/// that projects onto the plane without folding gains the most: cells of a
/// closed shape list both of its sides. Either way the grid alone answers
/// every search, ring by ring, unless faces stack up in a cell.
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
    /// The first and the last cell of each face along both axes.
    pub spans: Vec<[u32; 4]>,
    /// The corners of each face within the plane.
    pub flat: Vec<[[f32; 2]; 3]>,
}

impl SurfaceGrid {
    /// Cells per face. More cells shorten the lists and lengthen the build.
    pub const DENSITY: f32 = 2.0;
    /// Cells along one axis at most.
    pub const MAX_SIDE: f32 = 96.0;
    /// A longer list is a volume of faces, not a sheet: leave it to the tree.
    pub const MAX_LIST: usize = 12;
    /// With a list this long somewhere, faces are stacked along the normal
    /// and [`Self::nearest2`] would scan them all: use the tree instead.
    pub const MAX_SCAN: u32 = 64;
    /// Cells of slack for the rounding of a cell coordinate.
    pub const SLACK: f32 = 1e-3;

    /// `p` within the plane.
    #[inline]
    pub fn project(&self, p: Vec3) -> [f32; 2] {
        let p = p.to_array();
        [p[self.axes[0]], p[self.axes[1]]]
    }

    /// The cell of a point of the plane, or the nearest one from outside.
    #[inline]
    pub fn cell_at(&self, p: [f32; 2]) -> [u32; 2] {
        [0, 1].map(|k| {
            let at = (p[k] - self.origin[k]) * self.scale[k];
            (at.max(0.0) as u32).min(self.dims[k] - 1)
        })
    }

    #[inline]
    pub fn cell(&self, p: Vec3) -> [u32; 2] {
        self.cell_at(self.project(p))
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

    /// Index `faces`, which lie in `lo..hi`, by their projection along
    /// `normal`. Returns the length of the longest list.
    pub fn build(&mut self, faces: &[[Vec3; 3]], lo: Vec3, hi: Vec3, normal: usize) -> u32 {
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
        self.spans.clear();
        self.spans.reserve(faces.len());
        self.flat.clear();
        self.flat.reserve(faces.len());
        for face in faces {
            let [a, b, c] = face.map(|corner| self.project(corner));
            let lo = self.cell_at([0, 1].map(|k| a[k].min(b[k]).min(c[k])));
            let hi = self.cell_at([0, 1].map(|k| a[k].max(b[k]).max(c[k])));
            self.flat.push([a, b, c]);
            for row in lo[1]..=hi[1] {
                let base = row as usize * stride;
                for count in &mut self.off[base + lo[0] as usize + 1..=base + hi[0] as usize + 1] {
                    *count += 1;
                }
            }
            self.spans.push([lo[0], hi[0], lo[1], hi[1]]);
        }
        let (mut end, mut longest) = (0u32, 0u32);
        for slot in &mut self.off[1..] {
            longest = longest.max(*slot);
            end += *slot;
            *slot = end - *slot;
        }
        // `off[cell + 1]` is now the start of `cell` and becomes its end below.
        self.faces.clear();
        self.faces.resize(end as usize, 0);
        for (index, &[u0, u1, v0, v1]) in (0u32..).zip(&self.spans) {
            for row in v0..=v1 {
                let base = row as usize * stride;
                for slot in &mut self.off[base + u0 as usize + 1..=base + u1 as usize + 1] {
                    self.faces[*slot as usize] = index;
                    *slot += 1;
                }
            }
        }
        longest
    }

    /// The squared distance from `p` to the nearest of `faces` where that is
    /// under `best`, else `best`; any distance within `charged` ends the
    /// search. `witness` follows every face that improves on `best`.
    ///
    /// Rings of cells around the cell of `p` are scanned until no face
    /// outside them can be nearer: such a face lies wholly beyond one side of
    /// the scanned block, at least the gap to that side away within the
    /// plane alone. Nothing lies beyond a side on the edge of the grid.
    pub fn nearest2(
        &self,
        faces: &[[Vec3; 3]],
        p: Vec3,
        mut best: f32,
        charged: f32,
        witness: &mut u32,
    ) -> f32 {
        let pa = p.to_array();
        let at = [0, 1].map(|k| (pa[self.axes[k]] - self.origin[k]) * self.scale[k]);
        let dims = self.dims.map(|d| d as i32);
        let c = [0, 1].map(|k| (at[k].max(0.0) as i32).min(dims[k] - 1));
        let stride = dims[0] as usize;
        let mut scan = |u: i32, v: i32, best: &mut f32| {
            let cell = v as usize * stride + u as usize;
            let list = &self.faces[self.off[cell] as usize..self.off[cell + 1] as usize];
            if list.len() >= 4 {
                let mut batch = TriangleBatch::default();
                for chunk in list.chunks(BATCH) {
                    for (lane, &face) in chunk.iter().enumerate() {
                        batch.set(lane, faces[face as usize]);
                    }
                    let near = closest_distances2(p, &batch);
                    for (lane, &face) in chunk.iter().enumerate() {
                        let d = near.d2[lane];
                        if d < *best {
                            *best = d;
                            *witness = face;
                            if d <= charged {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }
            for &face in list {
                let [a, b, c] = faces[face as usize];
                let (q, _) = closest_point_on_triangle(p, a, b, c);
                let d = p.distance_squared(q);
                if d < *best {
                    *best = d;
                    *witness = face;
                    if d <= charged {
                        return true;
                    }
                }
            }
            false
        };
        for ring in 0.. {
            let (u0, u1) = ((c[0] - ring).max(0), (c[0] + ring).min(dims[0] - 1));
            let (v0, v1) = ((c[1] - ring).max(0), (c[1] + ring).min(dims[1] - 1));
            for v in v0..=v1 {
                if (v - c[1]).abs() == ring {
                    for u in u0..=u1 {
                        if scan(u, v, &mut best) {
                            return best;
                        }
                    }
                } else {
                    // Only the two ends of an inner row are new.
                    for u in [c[0] - ring, c[0] + ring] {
                        if (0..dims[0]).contains(&u) && scan(u, v, &mut best) {
                            return best;
                        }
                    }
                }
            }
            let mut gap = f32::INFINITY;
            for k in 0..2 {
                if c[k] - ring > 0 {
                    let cells = at[k] - (c[k] - ring) as f32 - Self::SLACK;
                    gap = gap.min(cells / self.scale[k]);
                }
                if c[k] + ring < dims[k] - 1 {
                    let cells = (c[k] + ring + 1) as f32 - at[k] - Self::SLACK;
                    gap = gap.min(cells / self.scale[k]);
                }
            }
            if gap == f32::INFINITY || (gap > 0.0 && gap * gap >= best) {
                break;
            }
        }
        best
    }

    /// Whether `p`, a point of the plane, lies on the projection of `face`,
    /// edges included. A sample within the charged error of a face projects
    /// onto it or within that error of its outline, so this passes nearly
    /// every witness for three cross products.
    #[inline]
    pub fn covers(&self, face: u32, p: [f32; 2]) -> bool {
        let [a, b, c] = self.flat[face as usize];
        let side = |from: [f32; 2], to: [f32; 2]| {
            (to[0] - from[0]) * (p[1] - from[1]) - (to[1] - from[1]) * (p[0] - from[0])
        };
        let sides = [side(a, b), side(b, c), side(c, a)];
        // Not short-circuited: the three signs are unpredictable.
        let below = (sides[0] < 0.0) | (sides[1] < 0.0) | (sides[2] < 0.0);
        let above = (sides[0] > 0.0) | (sides[1] > 0.0) | (sides[2] > 0.0);
        !(below & above)
    }

    /// The faces listed in the cell of `p`, a point of the plane, or none
    /// where the list is long.
    #[inline]
    pub fn near(&self, p: [f32; 2]) -> &[u32] {
        if self.is_empty() {
            return &[];
        }
        let [u, v] = self.cell_at(p);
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
/// `nodes` is a tree over `faces`, built only where the grid would stack
/// more than [`SurfaceGrid::MAX_SCAN`] faces in a cell, and empty otherwise.
#[derive(Default)]
pub struct SurfaceScratch {
    pub faces: Vec<[Vec3; 3]>,
    pub nodes: Vec<SurfaceNode>,
    /// The face found within the charged error of each source vertex,
    /// `u32::MAX` until its first sample.
    pub witness: Vec<u32>,
    pub grid: SurfaceGrid,
    /// Open-addressed set of the source edges whose midpoint is charged,
    /// each as its two vertices packed low to high. `u64::MAX` is free.
    pub mids: Vec<u64>,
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
            if faces.len() >= 4 {
                let mut batch = TriangleBatch::default();
                for (lane, &tri) in faces.iter().enumerate() {
                    batch.set(lane, tri);
                }
                let near = closest_distances2(p, &batch);
                for (lane, &d) in near.d2.iter().enumerate().take(faces.len()) {
                    if d < best {
                        best = d;
                        *witness = node.start as u32 + lane as u32;
                        if best <= charged {
                            break;
                        }
                    }
                }
            } else {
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

    /// Try the faces in `near`, then those of the grid cell, before the full
    /// search: a sample mostly lies on a face that its neighbors were just
    /// charged against. With a grid, only a face that the sample projects
    /// onto is tried. The charge is the same either way, as the full search,
    /// by the grid or by the tree where there is one, is only ever asked for
    /// a face closer than the best of them. `witness` receives the closest
    /// face seen, which is within the returned bound.
    #[inline]
    pub fn charge(&self, sample: Vec3, bound: f32, near: &[u32], witness: &mut u32) -> f32 {
        let mut seed = f32::INFINITY;
        let filter = !self.grid.is_empty();
        let flat = self.grid.project(sample);
        for (i, &face) in near.iter().enumerate() {
            if near[..i].contains(&face) {
                continue;
            }
            if filter && !self.grid.covers(face, flat) {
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
        for &face in self.grid.near(flat) {
            if !self.grid.covers(face, flat) {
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
        bound.max(if self.nodes.is_empty() {
            self.grid
                .nearest2(&self.faces, sample, seed, bound, witness)
        } else {
            self.nearest2(0, sample, seed, bound, witness)
        })
    }

    /// Sample vertices, edge midpoints and centroids in one direction. For
    /// unchanged faces all seven distances are zero by construction.
    ///
    /// `alive` marks the faces of the coarse side, which is `dst` when the
    /// flag with it is set and `src` otherwise. `sheet` is the axis along
    /// which both surfaces project without folding, if any. `known[i]`,
    /// where present, is the squared distance from the centroid of the
    /// source face `i` to some face of `dst`: no sample is needed where
    /// that is already within the charge.
    pub fn measure(
        &mut self,
        src: (&[[u32; 3]], &[Vec3]),
        dst: (&[[u32; 3]], &[Vec3]),
        (alive, to_coarse): (&[bool], bool),
        (sheet, known): (Option<usize>, &[f32]),
        mut worst2: f32,
    ) -> f32 {
        let points = |t: [u32; 3], verts: &[Vec3]| t.map(|i| verts[i as usize]);
        self.faces.clear();
        self.nodes.clear();
        self.faces.reserve(dst.0.len());
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for (i, &t) in dst.0.iter().enumerate() {
            if !to_coarse || alive[i] {
                let [a, b, c] = points(t, dst.1);
                lo = lo.min(a).min(b).min(c);
                hi = hi.max(a).max(b).max(c);
                self.faces.push([a, b, c]);
            }
        }
        if self.faces.is_empty() {
            return worst2;
        }
        // A sheet has its plane. Any other surface is indexed along the axis
        // it faces most, which stacks the fewest faces in a cell.
        let normal = sheet.unwrap_or_else(|| {
            let facing = self.faces.iter().fold(Vec3::ZERO, |sum, &[a, b, c]| {
                sum + (b - a).cross(c - a).abs()
            });
            if facing.x >= facing.y.max(facing.z) {
                0
            } else if facing.y >= facing.z {
                1
            } else {
                2
            }
        });
        if self.grid.build(&self.faces, lo, hi, normal) > SurfaceGrid::MAX_SCAN {
            self.nodes.reserve(self.faces.len());
            // The tree orders the faces its own way.
            self.build(0, self.faces.len());
            match sheet {
                Some(normal) => {
                    self.grid.build(&self.faces, lo, hi, normal);
                }
                None => self.grid.clear(),
            }
        }
        self.witness.clear();
        self.witness.resize(src.1.len(), u32::MAX);
        // At most three edges per face, at most half of the slots taken.
        let mask = (src.0.len() * 6).next_power_of_two() - 1;
        self.mids.clear();
        self.mids.resize(mask + 1, u64::MAX);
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
                // The face across an edge has the same midpoint, whose
                // distance is within the charge once it has been sampled.
                let key = u64::from(t[k].min(t[n])) << 32 | u64::from(t[k].max(t[n]));
                let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask;
                while self.mids[slot] != u64::MAX && self.mids[slot] != key {
                    slot = (slot + 1) & mask;
                }
                if self.mids[slot] == key {
                    continue;
                }
                self.mids[slot] = key;
                let mid = (p[k] + p[n]) * 0.5;
                worst2 = self.charge(mid, worst2, &[last, near[k], near[n]], &mut last);
            }
            if known.get(i).is_some_and(|&d| d <= worst2) {
                continue;
            }
            let third = 1.0 / 3.0;
            let centroid = p[0] * third + p[1] * third + p[2] * third;
            let near = [last, near[0], near[1], near[2]];
            worst2 = self.charge(centroid, worst2, &near, &mut last);
        }
        worst2
    }
}
