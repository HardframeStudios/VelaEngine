//! Exact extents of cached patches: a flat one that ends inside its voxel keeps its outline, a bent
//! one its triangles.
use super::PlanePatch;
use crate::narrowphase::point_triangle;
use glam::{Vec3, Vec3A, Vec4};

/// Bits of [`super::PatchBlock4::open_sides`]: the patch goes on past this side of its box, which is
/// only where the voxel ends. `OPEN_MIN << axis` and `OPEN_MAX << axis`.
pub const OPEN_MIN: u8 = 1;
pub const OPEN_MAX: u8 = 8;

/// A triangle gathered for a patch.
#[derive(Clone, Copy, Debug)]
pub struct PatchFace {
    pub corners: [Vec3; 3],
    pub normal: Vec3,
}

/// Four triangles of a bent patch. Lanes without one lie out of reach.
#[derive(Clone, Copy, Debug)]
pub struct FaceBlock4 {
    /// By corner, then axis.
    pub corners: [[Vec4; 3]; 3],
    pub normal: [Vec4; 3],
    pub d: Vec4,
}

/// Four pieces of the outline of a flat patch. Lanes without one lie out of reach.
#[derive(Clone, Copy, Debug)]
pub struct EdgeBlock4 {
    pub from: [Vec4; 3],
    pub along: [Vec4; 3],
    /// Unit vector in the plane, towards the surface.
    pub inward: [Vec4; 3],
    /// One over the squared length.
    pub scale: Vec4,
}

#[inline(always)]
pub fn dot4(a: &[Vec4; 3], b: Vec3) -> Vec4 {
    a[0] * b.x + a[1] * b.y + a[2] * b.z
}

impl FaceBlock4 {
    pub const EMPTY: Self = Self {
        corners: [[Vec4::splat(1e15); 3]; 3],
        normal: [Vec4::ZERO; 3],
        d: Vec4::ZERO,
    };

    pub fn set(&mut self, k: usize, face: &PatchFace) {
        for axis in 0..3 {
            for (corner, p) in self.corners.iter_mut().zip(face.corners) {
                corner[axis][k] = p[axis];
            }
            self.normal[axis][k] = face.normal[axis];
        }
        self.d[k] = face.normal.dot(face.corners[0]);
    }

    /// The boxes of the triangles, by axis.
    #[inline(always)]
    pub fn bounds(&self) -> [[Vec4; 3]; 2] {
        let [a, b, c] = &self.corners;
        [
            std::array::from_fn(|axis| a[axis].min(b[axis]).min(c[axis])),
            std::array::from_fn(|axis| a[axis].max(b[axis]).max(c[axis])),
        ]
    }

    #[inline]
    pub fn normal(&self, k: usize) -> Vec3 {
        Vec3::new(self.normal[0][k], self.normal[1][k], self.normal[2][k])
    }

    #[inline]
    pub fn closest(&self, k: usize, p: Vec3) -> Vec3 {
        let corner = |c: &[Vec4; 3]| Vec3::new(c[0][k], c[1][k], c[2][k]);
        let [a, b, c] = &self.corners;
        point_triangle(p, [corner(a), corner(b), corner(c)])
    }
}

/// The lanes whose boxes meet `lo..hi`, as bits.
#[inline(always)]
pub fn overlap4([min, max]: &[[Vec4; 3]; 2], lo: Vec3, hi: Vec3) -> u32 {
    (0..3).fold(0xF, |mask, axis| {
        mask & min[axis].cmple(Vec4::splat(hi[axis])).bitmask()
            & max[axis].cmpge(Vec4::splat(lo[axis])).bitmask()
    })
}

/// Squared distances from `p` to four boxes.
#[inline(always)]
pub fn box_distance4([min, max]: &[[Vec4; 3]; 2], p: Vec3) -> Vec4 {
    (0..3).fold(Vec4::ZERO, |sum, axis| {
        let p = Vec4::splat(p[axis]);
        let away = (min[axis] - p).max(p - max[axis]).max(Vec4::ZERO);
        sum + away * away
    })
}

impl EdgeBlock4 {
    pub const EMPTY: Self = Self {
        from: [Vec4::splat(1e15); 3],
        along: [Vec4::ZERO; 3],
        inward: [Vec4::ZERO; 3],
        scale: Vec4::ZERO,
    };

    pub fn set(&mut self, k: usize, [from, to]: [Vec3; 2], inward: Vec3) {
        let along = to - from;
        for axis in 0..3 {
            self.from[axis][k] = from[axis];
            self.along[axis][k] = along[axis];
            self.inward[axis][k] = inward[axis];
        }
        self.scale[k] = along.length_squared().max(1e-20).recip();
    }
}

/// The point of the outline closest to `q`, a point of its plane, and how far inside it `q` is:
/// negative outside.
#[inline]
pub fn outline(edges: &[EdgeBlock4], q: Vec3) -> (Vec3, f32) {
    let mut best = (f32::INFINITY, 0.0_f32, Vec3::ZERO);
    for e in edges {
        let w = [q.x - e.from[0], q.y - e.from[1], q.z - e.from[2]];
        let dot = |a: &[Vec4; 3], b: &[Vec4; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let t = (dot(&w, &e.along) * e.scale).max(Vec4::ZERO).min(Vec4::ONE);
        let away: [Vec4; 3] = std::array::from_fn(|axis| w[axis] - e.along[axis] * t);
        let d2 = dot(&away, &away).to_array();
        let inside = dot(&w, &e.inward).to_array();
        for k in 0..4 {
            // Two pieces meet in a corner at the same distance: the one `q` faces more squarely
            // knows its side.
            let tie = best.0 * 1e-3 + 1e-10;
            if d2[k] < best.0 - tie || (d2[k] < best.0 + tie && inside[k].abs() > best.1.abs()) {
                let away = Vec3::new(away[0][k], away[1][k], away[2][k]);
                best = (d2[k], inside[k], q - away);
            }
        }
    }
    (best.2, best.1)
}

impl PatchFace {
    /// The two triangles of a rectangle around `center` with the half edges `u` and `v`.
    pub fn quad(center: Vec3, normal: Vec3, u: Vec3, v: Vec3) -> [Self; 2] {
        let v = if u.cross(v).dot(normal) < 0. { -v } else { v };
        let [a, b, c, d] = [
            center - u - v,
            center + u - v,
            center + u + v,
            center - u + v,
        ];
        [[a, b, c], [a, c, d]].map(|corners| Self { corners, normal })
    }

    /// Whether `q`, a point of the triangle's plane, lies on it.
    #[inline]
    pub fn covers(&self, q: Vec3) -> bool {
        let [a, b, c] = self.corners;
        a.min(b).min(c).cmple(q + 1e-4).all()
            && a.max(b).max(c).cmpge(q - 1e-4).all()
            && [(a, b), (b, c), (c, a)]
                .into_iter()
                .all(|(from, to)| (to - from).cross(q - from).dot(self.normal) >= 0.)
    }

    /// Append the triangles of one new patch and chain them; returns the ends of the chain.
    pub fn gather(all: &mut Vec<Self>, links: &mut Vec<u32>, new: &[Self]) -> [u32; 2] {
        let first = all.len() as u32;
        all.extend_from_slice(new);
        links.extend((first + 1..).take(new.len()));
        [first, all.len() as u32 - 1]
    }
}

/// An edge of a face: what it shares with the same edge of a neighbour, which way it runs, and
/// three times the face in [`Extents::chain`] plus its first corner.
#[derive(Clone, Copy, Debug)]
pub struct FaceEdge {
    pub key: u64,
    pub way: i32,
    pub index: u32,
}

/// A hash of a point on a fine grid; the ends of a shared edge fall on the same grid points.
#[inline]
pub fn point_key(p: Vec3, grid: f32) -> u64 {
    let [x, y, z] = (Vec3A::from(p) / grid)
        .round()
        .to_array()
        .map(|c| c as i32 as u32 as u64);
    // Edges add the hashes of their ends, so those must not be linear in the coordinates.
    [x | y << 32, z].into_iter().fold(0, |h: u64, c| {
        let h = (h ^ c).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h = (h ^ h >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^ h >> 32
    })
}

/// The part of the segment inside the box, as a range along it.
#[inline]
pub fn segment_in_box([a, b]: [Vec3; 2], [min, max]: [Vec3; 2]) -> Option<(f32, f32)> {
    let along = b - a;
    let (mut enter, mut leave) = (0.0_f32, 1.0_f32);
    for axis in 0..3 {
        if along[axis].abs() < 1e-12 {
            if a[axis] < min[axis] || a[axis] > max[axis] {
                return None;
            }
        } else {
            let scale = along[axis].recip();
            let t0 = (min[axis] - a[axis]) * scale;
            let t1 = (max[axis] - a[axis]) * scale;
            enter = enter.max(t0.min(t1));
            leave = leave.min(t0.max(t1));
        }
    }
    (enter <= leave).then_some((enter, leave))
}

/// What a patch needs besides its plane and box; ranges count blocks of four.
#[derive(Clone, Copy, Debug)]
pub enum Extent {
    /// The patch fills its box.
    Box,
    Outline(u32, u32),
    Triangles(u32, u32),
}

/// Working memory for [`Extents::measure`] and the results of all cached voxels.
#[derive(Clone, Debug, Default)]
pub struct Extents {
    pub edges: Vec<EdgeBlock4>,
    pub faces: Vec<FaceBlock4>,
    /// Triangles gathered for one voxel; `links` chains those of a patch.
    pub gathered: Vec<PatchFace>,
    pub links: Vec<u32>,
    pub chain: Vec<PatchFace>,
    pub rims: Vec<FaceEdge>,
}

impl Extents {
    pub fn with_capacity(faces: usize) -> Self {
        Self {
            edges: Vec::with_capacity(faces),
            faces: Vec::with_capacity(faces),
            gathered: Vec::with_capacity(faces),
            links: Vec::with_capacity(faces),
            chain: Vec::with_capacity(faces),
            rims: Vec::with_capacity(faces * 3),
        }
    }

    pub fn clear(&mut self) {
        self.edges.clear();
        self.faces.clear();
    }

    pub fn len(&self) -> usize {
        self.edges.len() + self.faces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.faces.is_empty()
    }

    /// Find how far `patch` reaches inside its box, and store what describes it.
    ///
    /// An edge that two triangles share, one along and one against it, is no end of the surface. The
    /// others are its outline. Without any inside the box, one covered point stands for all of them.
    pub fn measure(&mut self, patch: &mut PlanePatch, cell: f32) -> Extent {
        self.chain.clear();
        let [mut at, last] = patch.faces;
        while let Some(face) = self.gathered.get(at as usize) {
            self.chain.push(*face);
            if at == last {
                break;
            }
            at = self.links.get(at as usize).copied().unwrap_or(u32::MAX);
        }
        let (mut inner, mut outer) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in self.chain.iter().flat_map(|f| f.corners) {
            let d = patch.normal.dot(p);
            (inner, outer) = (inner.min(d), outer.max(d));
        }
        // Thinner than a sphere could feel, wider than the rounding of coordinates.
        let eps = cell * 1e-3;
        let normal = patch.normal;
        if outer - inner > eps || self.chain.iter().any(|f| f.normal.dot(normal) < 0.) {
            return self.keep_triangles(patch);
        }
        patch.d = outer;
        let bounds = [patch.min - eps, patch.max + eps];
        self.rims.clear();
        for (i, f) in self.chain.iter().enumerate() {
            let keys = f.corners.map(|p| point_key(p, cell * 1e-4));
            for from in 0..3 {
                let to = (from + 1) % 3;
                self.rims.push(FaceEdge {
                    key: keys[from].wrapping_add(keys[to]),
                    way: (keys[from] > keys[to]) as i32 - (keys[from] < keys[to]) as i32,
                    index: (i * 3 + from) as u32,
                });
            }
        }
        self.rims.sort_unstable_by_key(|e| e.key);
        let ends = |chain: &[PatchFace], e: &FaceEdge| {
            let (face, from) = (e.index as usize / 3, e.index as usize % 3);
            [from, (from + 1) % 3].map(|k| chain[face].corners[k])
        };
        let mut kept = 0;
        let mut at = 0;
        while at < self.rims.len() {
            let key = self.rims[at].key;
            let same = self.rims[at..].iter().take_while(|e| e.key == key).count();
            let run = at..at + same;
            let net: i32 = self.rims[run.clone()].iter().map(|e| e.way).sum();
            let mut left = net.unsigned_abs();
            for i in run {
                if left > 0
                    && self.rims[i].way == net.signum()
                    && segment_in_box(ends(&self.chain, &self.rims[i]), bounds).is_some()
                {
                    self.rims[kept] = self.rims[i];
                    (kept, left) = (kept + 1, left - 1);
                }
            }
            at += same;
        }
        self.rims.truncate(kept);

        // An edge along a side of the box ends the patch where the box does. The closest point of the
        // box is the closest of the patch only if its plane holds one of the axes.
        let inset = Vec3::from_array(
            (patch.max - patch.min)
                .to_array()
                .map(|e| if e > 4. * eps { eps } else { -eps }),
        );
        let inside = [patch.min + inset, patch.max - inset];
        let upright = normal.abs().min_element() < 1e-6;
        if (upright || self.rims.is_empty())
            && !self
                .rims
                .iter()
                .any(|e| segment_in_box(ends(&self.chain, e), inside).is_some())
        {
            let middle = (patch.min + patch.max) * 0.5;
            let middle = middle - normal * (normal.dot(middle) - outer);
            let known = middle.cmpge(bounds[0]).all() && middle.cmple(bounds[1]).all();
            if known && self.chain.iter().any(|f| f.covers(middle)) {
                return Extent::Box;
            }
            if self.rims.is_empty() {
                return self.keep_triangles(patch);
            }
        }
        let start = self.edges.len();
        for (i, e) in self.rims.iter().enumerate() {
            let [from, to] = ends(&self.chain, e);
            let Some((enter, leave)) = segment_in_box([from, to], bounds) else {
                continue;
            };
            let piece = [from.lerp(to, enter), from.lerp(to, leave)];
            let inward = normal.cross(to - from).normalize_or_zero();
            // Where faces overlap or meet without sharing corners, this is no end of the surface.
            let beyond = (piece[0] + piece[1]) * 0.5 - inward * eps;
            if self.chain.iter().any(|f| f.covers(beyond)) {
                self.edges.truncate(start);
                return self.keep_triangles(patch);
            }
            if i % 4 == 0 {
                self.edges.push(EdgeBlock4::EMPTY);
            }
            if let Some(block) = self.edges.last_mut() {
                block.set(i % 4, piece, inward);
            }
        }
        Extent::Outline(start as u32, (self.edges.len() - start) as u32)
    }

    pub fn keep_triangles(&mut self, patch: &mut PlanePatch) -> Extent {
        (patch.normal, patch.d) = (Vec3::ZERO, 0.);
        let start = self.faces.len();
        for four in self.chain.chunks(4) {
            let mut block = FaceBlock4::EMPTY;
            for (k, face) in four.iter().enumerate() {
                block.set(k, face);
            }
            self.faces.push(block);
        }
        Extent::Triangles(start as u32, (self.faces.len() - start) as u32)
    }
}
