use crate::{
    Capsule, Contact, Filter, OrientedCapsule, Shape, SpatialWorld, SweepHit, contact_rounding,
};
use glam::Vec3;

impl Shape {
    /// Error bound of a separation between this shape and a body at `position`. A rotated
    /// or slanted face mixes the axes, so the largest one counts.
    pub fn separation_rounding(self, position: Vec3) -> f32 {
        let bounds = self.bounds();
        contact_rounding(position, bounds.center, bounds.half).max_element()
    }
}

/// What one evaluation of the gap means for a conservative cast.
#[derive(Clone, Copy, Debug)]
pub enum CastStep {
    /// Nothing blocks the rest of the cast.
    Free,
    /// Blocked at the current fraction.
    Hit(Contact),
    /// The gap is still open: continue from this fraction.
    Advance(f32),
}
impl CastStep {
    /// Shared by both capsule casts. `previous` is the depth one step earlier, or negative
    /// infinity. `rounding` is evaluated only when the plain tolerance cannot decide.
    #[inline]
    pub fn classify(
        mut contact: Contact,
        closing: f32,
        [fraction, previous]: [f32; 2],
        tolerance: f32,
        rounding: impl Fn() -> f32,
    ) -> Self {
        let depth = contact.depth;
        if depth >= -tolerance {
            // A tangential component, however large, cannot cancel approach
            // along the support normal. Tolerance applies only to the gap.
            if fraction == 0.
                && closing <= 0.
                && (depth <= tolerance || depth <= tolerance + rounding())
            {
                return Self::Free;
            }
            contact.depth = if fraction == 0. { depth.max(0.) } else { 0. };
            return Self::Hit(contact);
        }
        if closing <= 0. {
            return Self::Free;
        }
        // Far from the origin the body stops at its last representable position while the
        // fraction keeps growing. A gap that shrinks slowly and is within rounding is the
        // surface; running out of steps would report a miss and let the body through.
        let stalled = depth < previous * 0.5 && depth >= -tolerance - rounding();
        let next = fraction - depth / closing;
        if stalled || next == fraction {
            contact.depth = 0.;
            return Self::Hit(contact);
        }
        if next > 1. {
            Self::Free
        } else {
            Self::Advance(next)
        }
    }
}

impl Capsule {
    pub fn sweep_tolerance(self) -> f32 {
        1e-5 * self.radius.min(1.)
    }
    /// Continuous cast against one convex shape. A negative gap is initial
    /// penetration; touching while separating or sliding is not a new impact.
    pub fn sweep(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        if !self.valid() || !delta.is_finite() {
            return None;
        }
        if delta.abs().max_element() > 4096. * self.radius {
            return self.sweep_long(shape, delta);
        }
        self.advance(shape, delta)
    }

    /// On a long cast a single f32 time step can span the entire obstacle.
    /// Clip to a padded candidate interval in double precision, then run the
    /// usual convex test near the obstacle, not at the original world scale.
    pub fn sweep_long(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        let bounds = shape.bounds();
        let origin = bounds.center;
        let direction = delta.to_array().map(f64::from);
        let major = delta.abs().max_position();
        let speed = direction[major];
        if speed == 0. {
            return self.advance(shape, delta);
        }
        // Measure time relative to crossing the obstacle's center plane.
        // Products of two f32 inputs are exact in f64. Project each point
        // separately so even a sub-ulp obstacle retains its full width.
        let project =
            |p: Vec3, i: usize| f64::from(p[i]) * speed - f64::from(p[major]) * direction[i];
        let offset = [0, 1, 2].map(|i| (project(self.center, i) - project(origin, i)) / speed);
        let plane = f64::from(origin[major]);
        let from = f64::from(self.center[major]);
        let mut start = (from - plane) / speed;
        let mut end = (from + speed - plane) / speed;
        let half = self.bounds().half;
        for (axis, d) in direction.into_iter().enumerate() {
            let extent =
                f64::from(bounds.half[axis]) + f64::from(half[axis]) + f64::from(self.radius);
            if d == 0. {
                if offset[axis].abs() > extent {
                    return None;
                }
                continue;
            }
            let a = (-extent - offset[axis]) / d;
            let b = (extent - offset[axis]) / d;
            start = start.max(a.min(b));
            end = end.min(a.max(b));
        }
        if start > end {
            return None;
        }
        let local = match shape {
            Shape::Box(b) => Shape::Box(crate::Aabb {
                center: Vec3::ZERO,
                ..b
            }),
            Shape::OrientedBox(b) => Shape::OrientedBox(crate::OrientedBox {
                center: Vec3::ZERO,
                ..b
            }),
            Shape::Sphere(s) => Shape::Sphere(crate::Sphere {
                center: Vec3::ZERO,
                ..s
            }),
            Shape::Capsule(c) => Shape::Capsule(Self {
                center: Vec3::ZERO,
                ..c
            }),
            Shape::OrientedCapsule(c) => Shape::OrientedCapsule(OrientedCapsule {
                a: c.a - origin,
                b: c.b - origin,
                radius: c.radius,
            }),
            Shape::Triangle(t) => Shape::Triangle(t.map(|p| p - origin)),
        };
        let body = Self {
            center: Vec3::from_array([0, 1, 2].map(|i| (offset[i] + direction[i] * start) as f32)),
            ..self
        };
        let travel = Vec3::from_array(direction.map(|d| (d * (end - start)) as f32));
        // The local frame hides how coarse the caller's world coordinates are.
        let rounding = shape.separation_rounding(self.center);
        let mut hit = body.advance_with(local, travel, || rounding)?;
        let local_time = start + f64::from(hit.fraction) * (end - start);
        let t = local_time + (plane - from) / speed;
        hit.fraction = t.clamp(0., 1.) as f32;
        // Rounding a late hit upwards can move the caller past the far face.
        let rounded = (from + f64::from(hit.fraction) * speed - plane) / speed;
        if hit.fraction > 0. && rounded > local_time {
            hit.fraction = hit.fraction.next_down();
        }
        Some(hit)
    }

    /// Conservative advancement over a local, finite cast.
    pub fn advance(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        self.advance_with(shape, delta, || shape.separation_rounding(self.center))
    }

    /// [`Self::advance`] with an explicit error bound for the measured gaps.
    pub fn advance_with(
        self,
        shape: Shape,
        delta: Vec3,
        rounding: impl Fn() -> f32,
    ) -> Option<SweepHit> {
        let mut fraction = 0.;
        let mut previous = f32::NEG_INFINITY;
        let tolerance = self.sweep_tolerance();
        for _ in 0..32 {
            let body = Self {
                center: self.center + delta * fraction,
                ..self
            };
            let contact = body.separation(shape)?;
            let closing = -contact.normal.dot(delta);
            let times = [fraction, previous];
            match CastStep::classify(contact, closing, times, tolerance, &rounding) {
                CastStep::Free => return None,
                CastStep::Hit(contact) => return Some(SweepHit { fraction, contact }),
                CastStep::Advance(next) => fraction = next,
            }
            previous = contact.depth;
        }
        None
    }
}
impl SpatialWorld {
    pub fn overlap_capsule(
        &self,
        body: Capsule,
        filter: Filter,
        mut visit: impl FnMut(u32, Contact),
    ) {
        if !body.valid() {
            return;
        }
        self.query(body.bounds(), filter, |c| {
            if let Some(contact) = body.separation(c.shape).filter(|h| h.depth >= 0.) {
                visit(c.id, contact);
            }
        });
    }
    pub fn sweep_capsule(
        &self,
        body: Capsule,
        delta: Vec3,
        filter: Filter,
    ) -> Option<(u32, SweepHit)> {
        let mut best = None;
        self.sweep_capsule_hits(body, delta, filter, |id, hit| {
            if best.is_none_or(|(old_id, old): (u32, SweepHit)| {
                (hit.fraction, -hit.contact.depth, id) < (old.fraction, -old.contact.depth, old_id)
            }) {
                best = Some((id, hit));
            }
        });
        best
    }

    /// Visit all blocking contacts, including simultaneous supports.
    /// Sweep a capsule against a pre-filtered slice of colliders without re-traversing the BVH.
    pub fn sweep_capsule_slice(
        colliders: &[crate::Collider],
        body: Capsule,
        delta: Vec3,
    ) -> Option<(u32, SweepHit)> {
        if !body.valid() || !delta.is_finite() {
            return None;
        }
        let mut bounds = body.bounds();
        bounds.half += Vec3::splat(body.sweep_tolerance());
        let [lo, hi] = bounds.swept_limits(delta);
        let mut best = None;
        for c in colliders {
            let cb = c.shape.bounds();
            let cmin = cb.center - cb.half;
            let cmax = cb.center + cb.half;
            if cmax.x < lo.x
                || cmin.x > hi.x
                || cmax.y < lo.y
                || cmin.y > hi.y
                || cmax.z < lo.z
                || cmin.z > hi.z
            {
                continue;
            }
            if let Some(hit) = body.sweep(c.shape, delta)
                && best.is_none_or(|(old_id, old): (u32, SweepHit)| {
                    (hit.fraction, -hit.contact.depth, c.id)
                        < (old.fraction, -old.contact.depth, old_id)
                })
            {
                best = Some((c.id, hit));
            }
        }
        best
    }

    pub fn sweep_capsule_hits(
        &self,
        body: Capsule,
        delta: Vec3,
        filter: Filter,
        mut visit: impl FnMut(u32, SweepHit),
    ) {
        if !body.valid() || !delta.is_finite() {
            return;
        }
        // Retain contacts that conservative advancement accepts within its gap tolerance.
        let mut bounds = body.bounds();
        bounds.half += Vec3::splat(body.sweep_tolerance());
        self.query_limits(bounds.swept_limits(delta), filter, |c| {
            if let Some(hit) = body.sweep(c.shape, delta) {
                visit(c.id, hit);
            }
        });
    }
}

impl OrientedCapsule {
    #[inline]
    pub fn sweep_tolerance(self) -> f32 {
        1e-5 * self.radius.min(1.)
    }

    /// Conservative advancement of an oriented capsule along `delta` against `shape`.
    pub fn sweep(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        if !self.valid() || !delta.is_finite() {
            return None;
        }
        if delta.abs().max_element() > 4096. * self.radius {
            return self.sweep_long(shape, delta);
        }
        self.advance_with(shape, delta, || {
            shape.separation_rounding(self.a.abs().max(self.b.abs()))
        })
    }

    /// Double-precision clipped local sweep for long casts (`delta > 4096 * radius`), matching
    /// [`Capsule::sweep_long`] to prevent tunneling thin walls at multi-kilometer distances.
    pub fn sweep_long(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        let bounds = shape.bounds();
        let origin = bounds.center;
        let center = self.center();
        let half_axis = (self.b - self.a) * 0.5;
        let direction = delta.to_array().map(f64::from);
        let major = delta.abs().max_position();
        let speed = direction[major];
        if speed == 0. {
            return self.advance_with(shape, delta, || {
                shape.separation_rounding(self.a.abs().max(self.b.abs()))
            });
        }
        let project =
            |p: Vec3, i: usize| f64::from(p[i]) * speed - f64::from(p[major]) * direction[i];
        let offset = [0, 1, 2].map(|i| (project(center, i) - project(origin, i)) / speed);
        let plane = f64::from(origin[major]);
        let from = f64::from(center[major]);
        let mut start = (from - plane) / speed;
        let mut end = (from + speed - plane) / speed;
        let half = self.bounds().half;
        for (axis, d) in direction.into_iter().enumerate() {
            let extent =
                f64::from(bounds.half[axis]) + f64::from(half[axis]) + f64::from(self.radius);
            if d == 0. {
                if offset[axis].abs() > extent {
                    return None;
                }
                continue;
            }
            let a = (-extent - offset[axis]) / d;
            let b = (extent - offset[axis]) / d;
            start = start.max(a.min(b));
            end = end.min(a.max(b));
        }
        if start > end {
            return None;
        }
        let local = match shape {
            Shape::Box(b) => Shape::Box(crate::Aabb {
                center: Vec3::ZERO,
                ..b
            }),
            Shape::OrientedBox(b) => Shape::OrientedBox(crate::OrientedBox {
                center: Vec3::ZERO,
                ..b
            }),
            Shape::Sphere(s) => Shape::Sphere(crate::Sphere {
                center: Vec3::ZERO,
                ..s
            }),
            Shape::Capsule(c) => Shape::Capsule(Capsule {
                center: Vec3::ZERO,
                ..c
            }),
            Shape::OrientedCapsule(c) => Shape::OrientedCapsule(OrientedCapsule {
                a: c.a - origin,
                b: c.b - origin,
                radius: c.radius,
            }),
            Shape::Triangle(t) => Shape::Triangle(t.map(|p| p - origin)),
        };
        let local_center =
            Vec3::from_array([0, 1, 2].map(|i| (offset[i] + direction[i] * start) as f32));
        let body = Self {
            a: local_center - half_axis,
            b: local_center + half_axis,
            radius: self.radius,
        };
        let travel = Vec3::from_array(direction.map(|d| (d * (end - start)) as f32));
        let rounding = shape.separation_rounding(self.a.abs().max(self.b.abs()));
        let mut hit = body.advance_with(local, travel, || rounding)?;
        let local_time = start + f64::from(hit.fraction) * (end - start);
        let t = local_time + (plane - from) / speed;
        hit.fraction = t.clamp(0., 1.) as f32;
        let rounded = (from + f64::from(hit.fraction) * speed - plane) / speed;
        if hit.fraction > 0. && rounded > local_time {
            hit.fraction = hit.fraction.next_down();
        }
        Some(hit)
    }

    pub fn advance_with(
        self,
        shape: Shape,
        delta: Vec3,
        rounding: impl Fn() -> f32,
    ) -> Option<SweepHit> {
        let mut fraction = 0.;
        let mut previous = f32::NEG_INFINITY;
        let tolerance = self.sweep_tolerance();
        for _ in 0..32 {
            let step = delta * fraction;
            let body = Self {
                a: self.a + step,
                b: self.b + step,
                radius: self.radius,
            };
            let contact = body.separation(shape)?;
            let closing = -contact.normal.dot(delta);
            let times = [fraction, previous];
            match CastStep::classify(contact, closing, times, tolerance, &rounding) {
                CastStep::Free => return None,
                CastStep::Hit(contact) => return Some(SweepHit { fraction, contact }),
                CastStep::Advance(next) => fraction = next,
            }
            previous = contact.depth;
        }
        None
    }
}

impl SpatialWorld {
    /// Overlap test between an arbitrary-orientation [`OrientedCapsule`] and static/dynamic colliders.
    pub fn overlap_oriented_capsule(
        &self,
        body: OrientedCapsule,
        filter: Filter,
        mut visit: impl FnMut(u32, Contact),
    ) {
        if !body.valid() {
            return;
        }
        self.query(body.bounds(), filter, |c| {
            if let Some(contact) = body.separation(c.shape).filter(|h| h.depth >= 0.) {
                visit(c.id, contact);
            }
        });
    }

    /// Sweep an arbitrary-orientation [`OrientedCapsule`] along `delta`, returning the earliest hit.
    pub fn sweep_oriented_capsule(
        &self,
        body: OrientedCapsule,
        delta: Vec3,
        filter: Filter,
    ) -> Option<(u32, SweepHit)> {
        let mut best = None;
        self.sweep_oriented_capsule_hits(body, delta, filter, |id, hit| {
            if best.is_none_or(|(old_id, old): (u32, SweepHit)| {
                (hit.fraction, -hit.contact.depth, id) < (old.fraction, -old.contact.depth, old_id)
            }) {
                best = Some((id, hit));
            }
        });
        best
    }

    /// Visit all blocking contacts along an [`OrientedCapsule`] sweep.
    pub fn sweep_oriented_capsule_hits(
        &self,
        body: OrientedCapsule,
        delta: Vec3,
        filter: Filter,
        mut visit: impl FnMut(u32, SweepHit),
    ) {
        if !body.valid() || !delta.is_finite() {
            return;
        }
        let mut bounds = body.bounds();
        bounds.half += Vec3::splat(body.sweep_tolerance());
        self.query_limits(bounds.swept_limits(delta), filter, |c| {
            if let Some(hit) = body.sweep(c.shape, delta) {
                visit(c.id, hit);
            }
        });
    }
}
