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
        if mass <= 0. || dt <= 0. || !dt.is_finite() {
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
            body.velocity += travel / dt;
        }
    }
}
