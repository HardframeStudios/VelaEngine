use crate::{Filter, SpatialWorld, dynamics::Body};
#[derive(Clone, Copy, Debug)]
pub struct Distance {
    pub a: usize,
    pub b: usize,
    pub length: f32,
}
impl Distance {
    /// Mass-weighted position correction, swept so links cannot pull through walls.
    pub fn solve(self, bodies: &mut [Body], world: &SpatialWorld, filter: Filter, dt: f32) {
        let Ok([a, b]) = bodies.get_disjoint_mut([self.a, self.b]) else {
            return;
        };
        let mass = a.inverse_mass + b.inverse_mass;
        if mass <= 0.
            || !mass.is_finite()
            || dt <= 0.
            || !dt.is_finite()
            || !a.valid()
            || !b.valid()
            || !self.length.is_finite()
            || self.length < 0.
        {
            return;
        }
        let d = b.sphere.center - a.sphere.center;
        let correction = (d - d.normalize_or(glam::Vec3::X) * self.length.max(0.)) / mass;
        for (body, sign) in [(a, 1.), (b, -1.)] {
            if body.inverse_mass <= 0. {
                continue;
            }
            let delta = correction * (sign * body.inverse_mass);
            let travel = body.move_projected(world, delta, filter);
            // Large spawn errors are position fixes, not a launch impulse.
            // Bound the feedback per projection before dividing by a tiny dt.
            let velocity = body.velocity + travel.clamp_length_max(50. * dt) / dt;
            if velocity.is_finite() {
                body.velocity = velocity;
            }
        }
    }
    /// Unswept mass-weighted distance projection for fast batched chain/cloth passes.
    #[inline]
    pub fn solve_unswept(self, bodies: &mut [Body]) {
        let Ok([a, b]) = bodies.get_disjoint_mut([self.a, self.b]) else {
            return;
        };
        let mass = a.inverse_mass + b.inverse_mass;
        if mass <= 0.
            || !mass.is_finite()
            || !a.valid()
            || !b.valid()
            || !self.length.is_finite()
            || self.length < 0.
        {
            return;
        }
        let d = b.sphere.center - a.sphere.center;
        let len_sq = d.length_squared();
        let inv_len = if len_sq > 1e-20 {
            len_sq.sqrt().recip()
        } else {
            0.
        };
        let dir = if inv_len > 0. {
            d * inv_len
        } else {
            glam::Vec3::X
        };
        let corr = (d - dir * self.length) / mass;
        if a.inverse_mass > 0. {
            a.sphere.center += corr * a.inverse_mass;
        }
        if b.inverse_mass > 0. {
            b.sphere.center -= corr * b.inverse_mass;
        }
    }
}
