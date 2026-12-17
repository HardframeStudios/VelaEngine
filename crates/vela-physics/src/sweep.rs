use crate::{Capsule, Contact, Filter, Shape, SpatialWorld, SweepHit};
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
        if !body.valid() || !delta.is_finite() {
            return None;
        }
        let mut best = None;
        // Retain contacts that conservative advancement accepts within its gap tolerance.
        let mut bounds = body.bounds();
        bounds.half += Vec3::splat(body.sweep_tolerance());
        self.query_limits(bounds.swept_limits(delta), filter, |c| {
            if let Some(hit) = body.sweep(c.shape, delta)
                && best.is_none_or(|(id, old): (u32, SweepHit)| {
                    (hit.fraction, -hit.contact.depth, c.id)
                        < (old.fraction, -old.contact.depth, id)
                })
            {
                best = Some((c.id, hit));
            }
        });
        best
    }
}
