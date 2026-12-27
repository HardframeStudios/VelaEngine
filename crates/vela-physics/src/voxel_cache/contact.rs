//! Sphere contacts with the patches of one voxel.
use super::{
    EdgeBlock4, Extents, FaceBlock4, PatchBlock4, PatchResolve, ResolveAcc, SphereSweep,
    SupportBest, box_distance4, dot4, outline, overlap4,
};
use glam::{Vec3, Vec4};

/// How a sphere with its centre behind a face gets out again; the later kinds win.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum RecoveryKind {
    /// Beside the face, touching its edge.
    Edge,
    /// Behind the face since before this step, within the tolerance.
    Behind,
    /// Behind the face, and in front of it at the start of the step.
    Crossed,
}

/// The way out of the nearest face that a sphere has its centre behind.
#[derive(Clone, Copy, Debug)]
pub struct Recovery {
    pub kind: RecoveryKind,
    pub distance: f32,
    pub normal: Vec3,
    pub push: f32,
}

impl Recovery {
    #[inline]
    pub fn offer(best: &mut Option<Self>, next: Self) {
        if best.is_none_or(|b| {
            next.kind > b.kind || (next.kind == b.kind && next.distance < b.distance)
        }) {
            *best = Some(next);
        }
    }

    /// Offer the way back in front of a face.
    #[inline]
    pub fn back(best: &mut Option<Self>, d_old: f32, d_now: f32, normal: Vec3, r: f32) {
        let kind = if d_old >= 0. {
            RecoveryKind::Crossed
        } else {
            RecoveryKind::Behind
        };
        Self::offer(
            best,
            Self {
                kind,
                distance: -d_now,
                normal,
                push: r - d_now,
            },
        );
    }

    /// Offer the way off an edge that `away` leads from.
    #[inline]
    pub fn aside(best: &mut Option<Self>, away: Vec3, r: f32) {
        let d2 = away.length_squared();
        if d2 < r * r && d2 > 1e-10 {
            let distance = d2.sqrt();
            Self::offer(
                best,
                Self {
                    kind: RecoveryKind::Edge,
                    distance,
                    normal: away / distance,
                    push: r - distance,
                },
            );
        }
    }
}

impl ResolveAcc {
    /// Move the sphere until it only touches the point that `away` leads from.
    #[inline(always)]
    pub fn touch(&mut self, away: Vec3, normal: Vec3, r: f32) {
        let d2 = away.length_squared();
        if d2 >= r * r {
            return;
        }
        let distance = d2.sqrt();
        let dir = if d2 > 1e-10 { away / distance } else { normal };
        if dir.dot(normal) > 0. {
            self.p += dir * (r - distance);
            self.normal_sum += dir;
            self.hits += 1;
        }
    }
}

impl From<ResolveAcc> for PatchResolve {
    #[inline]
    fn from(acc: ResolveAcc) -> Self {
        Self {
            position: acc.p,
            normal: (acc.hits > 0).then(|| acc.normal_sum.normalize_or(Vec3::Y)),
            hits: acc.hits,
        }
    }
}

/// Patches of one voxel with what describes their extents, and the sphere to resolve.
#[derive(Clone, Copy, Debug)]
pub struct PatchSweep<'a> {
    pub blocks: &'a [PatchBlock4],
    pub edges: &'a [EdgeBlock4],
    pub faces: &'a [FaceBlock4],
    pub sphere: SphereSweep,
}

impl<'a> PatchSweep<'a> {
    /// Patches that all fill their boxes.
    #[inline]
    pub fn of_blocks(blocks: &'a [PatchBlock4], sphere: SphereSweep) -> Self {
        Self {
            blocks,
            edges: &[],
            faces: &[],
            sphere,
        }
    }

    #[inline]
    pub fn new(blocks: &'a [PatchBlock4], extents: &'a Extents, sphere: SphereSweep) -> Self {
        Self {
            blocks,
            edges: &extents.edges,
            faces: &extents.faces,
            sphere,
        }
    }
}

impl PatchSweep<'_> {
    #[inline]
    pub fn resolve(&self, p: Vec3) -> PatchResolve {
        self.resolve_with(p, Self::pass).into()
    }

    #[inline]
    pub fn resolve_scalar(&self, p: Vec3) -> PatchResolve {
        self.resolve_with(p, Self::pass_scalar).into()
    }

    /// Run `pass` over the blocks, first back in front of any face the sphere's centre went through.
    #[inline(always)]
    pub fn resolve_with(
        &self,
        p: Vec3,
        pass: impl Fn(&Self, &mut ResolveAcc, &mut Option<Recovery>),
    ) -> ResolveAcc {
        let mut start = ResolveAcc {
            p,
            normal_sum: Vec3::ZERO,
            hits: 0,
        };
        // Three planes make a corner; the last pass only pushes.
        let mut left = 3;
        loop {
            let mut acc = start;
            let mut behind = None;
            pass(self, &mut acc, &mut behind);
            let Some(b) = behind else {
                return acc;
            };
            let free = acc.hits == start.hits;
            let back = match b.kind {
                RecoveryKind::Crossed => true,
                RecoveryKind::Behind => acc.hits == 0,
                RecoveryKind::Edge => free,
            };
            if left == 0 || !back {
                return acc;
            }
            start.p += b.normal * b.push;
            start.normal_sum += b.normal;
            start.hits += 1;
            left -= 1;
        }
    }

    /// The point of lane `k` closest to `q`, a point of its plane, and whether `q` itself is on it.
    #[inline(always)]
    pub fn closest(&self, blk: &PatchBlock4, k: usize, q: Vec3, slack: f32) -> (Vec3, bool) {
        let [min, max] = blk.bounds(k);
        let on_box = q.clamp(min, max);
        let inside = (q - on_box).abs().max_element() <= slack;
        if blk.extent_count[k] == 0 {
            return (on_box, inside);
        }
        let start = blk.extent_start[k] as usize;
        let edges = self.edges.get(start..start + blk.extent_count[k] as usize);
        let (rim, depth) = outline(edges.unwrap_or(&[]), q);
        if depth >= -slack {
            (q, inside)
        } else {
            (rim, false)
        }
    }

    /// Push the sphere out of lane `k`, or note in `behind` how to get back in front of it.
    #[inline(always)]
    pub fn lane(
        &self,
        blk: &PatchBlock4,
        k: usize,
        acc: &mut ResolveAcc,
        behind: &mut Option<Recovery>,
    ) {
        let SphereSweep {
            old_p,
            radius: r,
            neg_tol,
            max_back_pen,
        } = self.sphere;
        let [min, max] = blk.bounds(k);
        let (lo, hi) = (acc.p.min(old_p) - r, acc.p.max(old_p) + r);
        if hi.cmplt(min).any() || lo.cmpgt(max).any() {
            return;
        }
        if !blk.is_flat(k) {
            return self.bent_lane(blk, k, acc, behind);
        }
        let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
        let d_old = n.dot(old_p) - blk.d[k];
        let d_now = n.dot(acc.p) - blk.d[k];
        if d_old < neg_tol || d_now < -max_back_pen || d_now >= r {
            return;
        }
        let on_plane = acc.p - n * d_now;
        let slack = r * 1e-3;
        let (q, on_it) = self.closest(blk, k, on_plane, slack);
        if !on_it {
            let past = on_plane - on_plane.clamp(min, max);
            if past.abs().max_element() > slack && blk.ends_open(k, past, slack) {
                // Only the voxel ends here, so nothing is known about the surface at this point.
                // Go by where the centre went through.
                if d_now <= 0. && d_old > 0. {
                    let through = old_p.lerp(acc.p, d_old / (d_old - d_now));
                    if self.closest(blk, k, through, slack).1 {
                        Recovery::back(behind, d_old, d_now, n, r);
                    }
                }
                return;
            }
        }
        if d_now > 0. {
            let hits = acc.hits;
            acc.touch(acc.p - q, n, r);
            if !on_it && blk.extent_count[k] != 0 && acc.hits != hits {
                self.other_edge(blk, k, n, acc);
            }
        } else if on_it {
            Recovery::back(behind, d_old, d_now, n, r);
        } else {
            Recovery::aside(behind, acc.p - q, r);
        }
    }

    /// In an inner corner of its outline a patch touches the sphere twice.
    #[cold]
    pub fn other_edge(&self, blk: &PatchBlock4, k: usize, n: Vec3, acc: &mut ResolveAcc) {
        for _ in 0..3 {
            let d_now = n.dot(acc.p) - blk.d[k];
            let (q, _) = self.closest(blk, k, acc.p - n * d_now, 0.);
            let (away, r) = (acc.p - q, self.sphere.radius);
            if away.length() > r - r * 1e-4 {
                break;
            }
            acc.touch(away, n, r);
        }
    }

    /// [`Self::lane`] for a patch whose triangles do not share a plane.
    #[inline(never)]
    pub fn bent_lane(
        &self,
        blk: &PatchBlock4,
        k: usize,
        acc: &mut ResolveAcc,
        behind: &mut Option<Recovery>,
    ) {
        let SphereSweep {
            old_p,
            radius: r,
            neg_tol,
            max_back_pen,
        } = self.sphere;
        let start = blk.extent_start[k] as usize;
        let blocks = self.faces.get(start..start + blk.extent_count[k] as usize);
        let blocks = blocks.unwrap_or(&[]);
        // A sphere in a fold touches more than one triangle.
        for _ in 0..4 {
            let p = acc.p;
            let (lo, hi) = (p.min(old_p) - r, p.max(old_p) + r);
            let mut nearest: Option<(f32, Vec3, Vec3)> = None;
            let mut back = None;
            for b in blocks {
                let bounds = b.bounds();
                let swept = overlap4(&bounds, lo, hi);
                if swept == 0 {
                    continue;
                }
                let d_old = dot4(&b.normal, old_p) - b.d;
                let d_now = dot4(&b.normal, p) - b.d;
                let limit = nearest.map_or(r * r, |(best, ..)| best);
                let close = box_distance4(&bounds, p).cmplt(Vec4::splat(limit));
                let mut bits = swept
                    & (close | d_now.cmple(Vec4::ZERO)).bitmask()
                    & d_old.cmpge(Vec4::splat(neg_tol)).bitmask()
                    & d_now.cmpge(Vec4::splat(-max_back_pen)).bitmask()
                    & d_now.cmplt(Vec4::splat(r)).bitmask();
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let (n, d_now) = (b.normal(i), d_now[i]);
                    let away = p - b.closest(i, p);
                    let d2 = away.length_squared();
                    if d_now > 0. {
                        if d2 < r * r && nearest.is_none_or(|(best, ..)| d2 < best) {
                            nearest = Some((d2, away, n));
                        }
                    } else if (away - n * d_now).abs().max_element() <= r * 1e-3 {
                        Recovery::back(&mut back, d_old[i], d_now, n, r);
                    } else {
                        Recovery::aside(&mut back, away, r);
                    }
                }
            }
            let Some((_, away, n)) = nearest else {
                if let Some(b) = back {
                    Recovery::offer(behind, b);
                }
                break;
            };
            let hits = acc.hits;
            acc.touch(away, n, r);
            if acc.hits == hits {
                break;
            }
        }
    }

    /// Offer the faces of lane `k` within `skin` of `p` to `best`. `box_d2` is the squared distance to
    /// the box of the lane.
    #[inline(always)]
    pub fn support(
        &self,
        blk: &PatchBlock4,
        k: usize,
        p: Vec3,
        (skin, wall_normal_y): (f32, f32),
        box_d2: f32,
        best: &mut SupportBest,
    ) {
        if !blk.is_flat(k) {
            if box_d2 < best.wall_dist2.max(best.floor_dist2) {
                self.bent_support(blk, k, p, (skin, wall_normal_y), best);
            }
            return;
        }
        let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
        // The patch is no closer than its box or its plane.
        let d_now = n.dot(p) - blk.d[k];
        if box_d2.max(d_now * d_now) >= best.reach(n, wall_normal_y) {
            return;
        }
        let d2 = if blk.extent_count[k] == 0 && n.abs().max_element() > 0.999_999 {
            box_d2
        } else {
            let on_plane = p - n * d_now;
            p.distance_squared(self.closest(blk, k, on_plane, 0.).0)
        };
        if d2 <= skin * skin {
            best.consider(n, d2, blk.top_y[k], p.y, wall_normal_y);
        }
    }

    #[inline(never)]
    pub fn bent_support(
        &self,
        blk: &PatchBlock4,
        k: usize,
        p: Vec3,
        (skin, wall_normal_y): (f32, f32),
        best: &mut SupportBest,
    ) {
        let start = blk.extent_start[k] as usize;
        let blocks = self.faces.get(start..start + blk.extent_count[k] as usize);
        for b in blocks.unwrap_or(&[]) {
            let off_plane = dot4(&b.normal, p) - b.d;
            let at_least = box_distance4(&b.bounds(), p).max(off_plane * off_plane);
            let steep = b.normal[1].abs().cmplt(Vec4::splat(wall_normal_y));
            let reach = Vec4::select(
                steep,
                Vec4::splat(best.wall_dist2),
                Vec4::splat(best.floor_dist2),
            );
            let mut bits = at_least
                .cmplt(reach.min(Vec4::splat(skin * skin)))
                .bitmask();
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let n = b.normal(i);
                if at_least[i] < best.reach(n, wall_normal_y) {
                    let d2 = p.distance_squared(b.closest(i, p));
                    if d2 <= skin * skin {
                        best.consider(n, d2, blk.top_y[k], p.y, wall_normal_y);
                    }
                }
            }
        }
    }
}
