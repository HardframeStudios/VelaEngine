use crate::{Capsule, Contact, Filter, OrientedCapsule, Shape, SpatialWorld, SweepHit};
use glam::Vec3;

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
        let mut hit = body.advance(local, travel)?;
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
        let mut fraction = 0.;
        let tolerance = self.sweep_tolerance();
        for _ in 0..32 {
            let body = Self {
                center: self.center + delta * fraction,
                ..self
            };
            let mut contact = body.separation(shape)?;
            let closing = -contact.normal.dot(delta);
            if contact.depth >= -tolerance {
                // A tangential component, however large, cannot cancel approach
                // along the support normal. Tolerance applies only to the gap.
                if fraction == 0. && contact.depth <= tolerance && closing <= 0. {
                    return None;
                }
                contact.depth = if fraction == 0. {
                    contact.depth.max(0.)
                } else {
                    0.
                };
                return Some(SweepHit { fraction, contact });
            }
            if closing <= 0. {
                return None;
            }
            let next = fraction - contact.depth / closing;
            if next > 1. {
                return None;
            }
            if next == fraction {
                contact.depth = 0.;
                return Some(SweepHit { fraction, contact });
            }
            fraction = next;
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
        (self.radius * 1e-4).max(1e-5)
    }

    /// Conservative advancement of an oriented capsule along `delta` against `shape`.
    pub fn sweep(self, shape: Shape, delta: Vec3) -> Option<SweepHit> {
        if !self.valid() || !delta.is_finite() {
            return None;
        }
        let mut fraction = 0.0_f32;
        let tolerance = self.sweep_tolerance();
        for _ in 0..32 {
            let step = delta * fraction;
            let body = Self {
                a: self.a + step,
                b: self.b + step,
                radius: self.radius,
            };
            let mut contact = body.separation(shape)?;
            let closing = -contact.normal.dot(delta);
            if contact.depth >= -tolerance {
                if fraction == 0. && contact.depth <= tolerance && closing <= 0. {
                    return None;
                }
                contact.depth = if fraction == 0. {
                    contact.depth.max(0.)
                } else {
                    0.
                };
                return Some(SweepHit { fraction, contact });
            }
            if closing <= 0. {
                return None;
            }
            let next = fraction - contact.depth / closing;
            if next > 1. {
                return None;
            }
            if next == fraction {
                contact.depth = 0.;
                return Some(SweepHit { fraction, contact });
            }
            fraction = next;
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
