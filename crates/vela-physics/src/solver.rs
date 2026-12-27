use crate::{Filter, SpatialWorld, dynamics::Body};
use glam::Vec3;
#[derive(Clone, Copy, Debug)]
pub struct Distance {
    pub a: usize,
    pub b: usize,
    pub length: f32,
}
impl Distance {
    /// Mass-weighted position correction, swept so links cannot pull through walls.
    pub fn solve(self, bodies: &mut [Body], world: &SpatialWorld, filter: Filter, dt: f32) {
        self.project::<false>(bodies, &mut [], world, filter, dt);
    }
    /// [`Self::solve`] that may slow the bodies or turn them around, but adds no kinetic energy.
    /// The positions are the same. The velocity it held back adds up in `held`, which is as long
    /// as `bodies`: added to theirs, it gives what the plain solve would have.
    pub fn solve_passive(
        self,
        bodies: &mut [Body],
        held: &mut [Vec3],
        world: &SpatialWorld,
        filter: Filter,
        dt: f32,
    ) {
        self.project::<true>(bodies, held, world, filter, dt);
    }
    /// [`Self::solve_passive`] if `PASSIVE`, else [`Self::solve`], which leaves `held` alone.
    pub fn project<const PASSIVE: bool>(
        self,
        bodies: &mut [Body],
        held: &mut [Vec3],
        world: &SpatialWorld,
        filter: Filter,
        dt: f32,
    ) {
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
        let correction = (d - d.normalize_or(Vec3::X) * self.length.max(0.)) / mass;
        let mut pair = [(a, 1., Vec3::ZERO), (b, -1., Vec3::ZERO)];
        for (body, sign, pull) in &mut pair {
            if body.inverse_mass <= 0. {
                continue;
            }
            let delta = correction * (*sign * body.inverse_mass);
            let travel = body.move_projected(world, delta, filter);
            // Large spawn errors are position fixes, not a launch impulse.
            // Bound the feedback per projection before dividing by a tiny dt.
            *pull = travel.clamp_length_max(50. * dt) / dt;
        }
        let mut share = 1.;
        if PASSIVE {
            // A blocked body gets less than its half, so the energy is that of the real travel.
            let (mut along, mut size) = (0., 0.);
            for (body, _, pull) in &pair {
                if body.inverse_mass > 0. {
                    let mass = 1. / body.inverse_mass;
                    along += mass * body.velocity.dot(*pull);
                    size += mass * pull.length_squared();
                }
            }
            share = passive_share(along, size);
            for ((.., pull), index) in pair.iter().zip([self.a, self.b]) {
                if let Some(held) = held.get_mut(index) {
                    *held += *pull * (1. - share);
                }
            }
        }
        for (body, _, pull) in pair {
            let velocity = body.velocity + pull * share;
            if body.inverse_mass > 0. && velocity.is_finite() {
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
        let Some(corr) = self.unswept_correction(a, b) else {
            return;
        };
        if a.inverse_mass > 0. {
            a.sphere.center += corr * a.inverse_mass;
        }
        if b.inverse_mass > 0. {
            b.sphere.center -= corr * b.inverse_mass;
        }
    }
    /// How far to move the bodies per unit of inverse mass, `a` along it and `b` against it.
    #[inline(always)]
    pub fn unswept_correction(self, a: &Body, b: &Body) -> Option<Vec3> {
        let mass = a.inverse_mass + b.inverse_mass;
        if mass <= 0.
            || !mass.is_finite()
            || !a.valid()
            || !b.valid()
            || !self.length.is_finite()
            || self.length < 0.
        {
            return None;
        }
        let d = b.sphere.center - a.sphere.center;
        let len_sq = d.length_squared();
        let inv_len = if len_sq > 1e-20 {
            len_sq.sqrt().recip()
        } else {
            0.
        };
        let dir = if inv_len > 0. { d * inv_len } else { Vec3::X };
        Some((d - dir * self.length) / mass)
    }
    /// [`Self::solve_unswept`] that adds up in `pulls`, as long as `bodies`, the velocity the link
    /// gives each body. If `PASSIVE`, by the rule of [`Self::solve_passive`].
    #[inline]
    pub fn project_unswept<const PASSIVE: bool>(
        self,
        bodies: &mut [Body],
        pulls: &mut [Vec3],
        inv_dt: f32,
    ) {
        let pair = [self.a, self.b];
        let (Ok([a, b]), Ok([pull_a, pull_b])) =
            (bodies.get_disjoint_mut(pair), pulls.get_disjoint_mut(pair))
        else {
            return;
        };
        let Some(corr) = self.unswept_correction(a, b) else {
            return;
        };
        let kick = corr * inv_dt;
        // Mass and inverse mass cancel out, a fixed body takes no part.
        let (mut along, mut size) = (0., 0.);
        if a.inverse_mass > 0. {
            a.sphere.center += corr * a.inverse_mass;
            along += (a.velocity + *pull_a).dot(kick);
            size += a.inverse_mass;
        }
        if b.inverse_mass > 0. {
            b.sphere.center -= corr * b.inverse_mass;
            along -= (b.velocity + *pull_b).dot(kick);
            size += b.inverse_mass;
        }
        size *= kick.length_squared();
        let given = if PASSIVE {
            kick * passive_share(along, size)
        } else {
            kick
        };
        *pull_a += given * a.inverse_mass.max(0.);
        *pull_b -= given * b.inverse_mass.max(0.);
    }
}
/// The largest share of a velocity change, up to the whole, that adds no kinetic energy.
/// `along` is the sum of `mass * velocity.dot(change)` over the bodies and `size` the sum of
/// `mass * change.length_squared()`: the energy grows by `share * along + share^2 * size / 2`.
#[inline]
pub fn passive_share(along: f32, size: f32) -> f32 {
    let bound = -2. * along;
    // Most links end up at one or zero. The branches spare them the wait for the division.
    if bound >= size {
        1.
    } else if bound > 0. {
        bound / size
    } else {
        0.
    }
}
