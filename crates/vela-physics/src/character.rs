use crate::{Capsule, Filter, SpatialWorld};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Character {
    pub body: Capsule,
    pub filter: Filter,
    pub ground: Option<Vec3>,
    pub vertical_speed: f32,
    pub gravity: f32,
    pub jump_speed: f32,
    /// Maximum climb angle in radians.
    pub slope_limit: f32,
    pub snap: f32,
    /// Maximum grounded curb rise, in world units. Zero disables extra casts.
    pub step_height: f32,
    pub skin: f32,
}
impl Character {
    pub fn new(body: Capsule) -> Self {
        Self {
            body,
            filter: Default::default(),
            ground: None,
            vertical_speed: 0.,
            gravity: 19.6,
            jump_speed: 6.2,
            slope_limit: 45_f32.to_radians(),
            snap: 0.12,
            step_height: 0.,
            skin: 0.001,
        }
    }
    pub fn feet(&self) -> Vec3 {
        self.body.center - Vec3::Y * (self.body.radius + self.body.half_segment)
    }
    /// Clearance is optional: a second surface can be closer than the skin.
    pub fn clear_contact(&mut self, world: &SpatialWorld, offset: Vec3) {
        if offset == Vec3::ZERO {
            return;
        }
        let fraction = world
            .sweep_capsule(self.body, offset, self.filter)
            .map_or(1., |(_, hit)| hit.fraction);
        self.body.center += offset * fraction;
    }
    /// Try a swept up/forward/down detour. Never add horizontal distance. At
    /// small tick sizes the foot may still be on the rounded lip: require a
    /// walkable tread on that same collider within one radius ahead.
    pub fn climb(&mut self, world: &SpatialWorld, delta: Vec3, threshold: f32) -> bool {
        let forward = Vec3::new(delta.x, 0., delta.z);
        let Some(dir) = forward.try_normalize() else {
            return false;
        };
        let up = Vec3::Y * (self.step_height + self.skin);
        let mut body = self.body;
        if world.sweep_capsule(body, up, self.filter).is_some() {
            return false;
        }
        body.center += up;
        if world.sweep_capsule(body, forward, self.filter).is_some() {
            return false;
        }
        body.center += forward;
        let Some((id, hit)) = world.sweep_capsule(body, -up, self.filter) else {
            return false;
        };
        let mut normal = hit.contact.normal;
        if normal.y <= 0. || hit.contact.depth > 0. {
            return false;
        }
        if normal.y < threshold {
            let probe = self.feet() + forward + dir * self.body.radius + up;
            let Some(tread) = world.raycast(probe, -Vec3::Y, up.y, self.filter) else {
                return false;
            };
            if tread.id != id || tread.normal.y < threshold || tread.distance < self.skin {
                return false;
            }
            normal = tread.normal;
        }
        // Stay within the vertical interval already swept clear.
        body.center.y += (self.skin - up.y * hit.fraction).min(0.);
        let rise = body.center.y - self.body.center.y;
        if rise <= self.body.sweep_tolerance()
            || rise > self.step_height + self.body.sweep_tolerance()
        {
            return false;
        }
        self.body = body;
        self.ground = Some(normal);
        self.vertical_speed = 0.;
        true
    }
    /// Consume world-space horizontal *displacement* (e.g. root motion) at a
    /// fixed tick. The controller owns gravity, slope projection and jumping.
    pub fn step(&mut self, world: &SpatialWorld, motion: Vec3, jump: bool, dt: f32) -> Vec3 {
        if !dt.is_finite()
            || dt <= 0.
            || !motion.is_finite()
            || !self.body.valid()
            || !self.vertical_speed.is_finite()
            || ![
                self.skin,
                self.step_height,
                self.snap,
                self.gravity,
                self.jump_speed,
            ]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.)
            || !(0. ..=std::f32::consts::FRAC_PI_2).contains(&self.slope_limit)
        {
            return Vec3::ZERO;
        }
        let start = self.body.center;
        let threshold = self.slope_limit.cos();
        let previous = self
            .ground
            .take()
            .filter(|n| n.is_normalized() && n.y > 0. && n.y >= threshold);
        let launched = jump && previous.is_some();
        let mut delta = Vec3::new(motion.x, 0., motion.z);
        if launched {
            self.vertical_speed = self.jump_speed;
        }
        // Only a supported displacement gets its height from horizontal travel.
        // A launch (and every subsequent airborne tick) owns its Y independently.
        let mut slope = previous.filter(|_| !launched);
        let rise = |n: Vec3, d: Vec3| -(n.x * d.x + n.z * d.z) / n.y;
        if let Some(n) = slope {
            delta.y = rise(n, delta);
            self.vertical_speed = 0.;
        } else {
            self.vertical_speed -= self.gravity * dt;
            delta.y = self.vertical_speed * dt;
        }
        if !(start + delta).is_finite() {
            self.vertical_speed = 0.;
            self.ground = previous;
            return Vec3::ZERO;
        }
        for _ in 0..6 {
            let Some((_, hit)) = world.sweep_capsule(self.body, delta, self.filter) else {
                self.body.center += delta;
                break;
            };
            let n = hit.contact.normal;
            let travel = delta * hit.fraction;
            self.body.center += travel + n * hit.contact.depth;
            delta *= 1. - hit.fraction;
            if n.y > 0. && n.y >= threshold {
                if self.vertical_speed > 0. {
                    // A ramp can win a simultaneous hit with the wall. Clip
                    // the approach horizontally without boosting the jump.
                    let horizontal = Vec3::new(n.x, 0., n.z);
                    let approach = delta.dot(n);
                    let length_sq = horizontal.length_squared();
                    if approach < 0. && length_sq > 0. {
                        delta -= horizontal * (approach / length_sq);
                    }
                } else {
                    // A landing can precede a wall hit in the same sweep loop.
                    slope = Some(n);
                    self.vertical_speed = 0.;
                    self.clear_contact(world, n * self.skin);
                    delta -= n * delta.dot(n).min(0.);
                }
                // At zero skin even a rounding error into the floor consumes
                // another sweep at t=0. Round the tangent toward free space.
                let residual = delta.dot(n);
                if residual < 0. {
                    delta.y = (delta.y - residual / n.y).next_up();
                }
                continue;
            }
            if n.y >= 0. {
                if self.step_height > 0.
                    && previous.is_some()
                    && !launched
                    && hit.contact.depth == 0.
                    && self.climb(world, delta, threshold)
                {
                    return self.body.center - start;
                }
                // Clip against the horizontal wall first. Keep clearance
                // horizontal too, so repeated pushes never add skin as lift.
                let wall = Vec3::new(n.x, 0., n.z);
                let scale = if n.y == 0. {
                    1.
                } else {
                    wall.length_squared().recip()
                };
                let clearance = wall * (self.skin * scale);
                // On a head-on hit the return path is already clear.
                let approach = -travel.dot(wall);
                if n.y == 0. && approach >= self.skin && travel == -wall * approach {
                    self.body.center += clearance;
                } else {
                    self.clear_contact(world, clearance);
                }
                delta -= wall * (delta.dot(wall).min(0.) * scale);
                if let Some(floor) = slope {
                    // Keep the rise already traveled, plus only the rise due
                    // to the remaining slide along the ramp/wall intersection.
                    delta.y = rise(floor, delta);
                }
                if n.y == 0. {
                    // A head-on stop needs only the support probe below.
                    // Keep iterating for overlaps that need depenetration.
                    if delta == Vec3::ZERO && hit.contact.depth == 0. {
                        break;
                    }
                    continue;
                }
            } else {
                self.vertical_speed = self.vertical_speed.min(0.);
                self.clear_contact(world, n * self.skin);
            }
            // Gravity can still slide down a steep face.
            delta -= n * delta.dot(n).min(0.);
        }
        if self.vertical_speed <= 0. && !launched {
            // Only support below the resolved position authorizes a jump.
            // Even with zero skin a nonzero probe distinguishes touching from sliding.
            let probe = (self.skin * 3.).max(1e-5);
            let distance = if previous.is_some() {
                self.snap.max(probe)
            } else {
                probe
            };
            let down = Vec3::NEG_Y * distance;
            // A simultaneous steep contact is not grounds to reject a floor.
            // Still stop the snap at a genuinely earlier blocking surface.
            let mut first = 1_f32;
            let mut support = None;
            world.sweep_capsule_hits(self.body, down, self.filter, |id, hit| {
                first = first.min(hit.fraction);
                let y = hit.contact.normal.y;
                if y > 0.
                    && y >= threshold
                    && support.is_none_or(|(old_id, old): (u32, crate::SweepHit)| {
                        (hit.fraction, -y, -hit.contact.depth, id)
                            < (
                                old.fraction,
                                -old.contact.normal.y,
                                -old.contact.depth,
                                old_id,
                            )
                    })
                {
                    support = Some((id, hit));
                }
            });
            if let Some((_, hit)) = support
                && (hit.fraction - first) * distance <= self.body.sweep_tolerance()
            {
                let n = hit.contact.normal;
                let shift = down.y * hit.fraction + (self.skin + hit.contact.depth) / n.y;
                if shift <= 0. {
                    self.body.center.y += shift;
                } else if shift > self.body.sweep_tolerance() || hit.contact.depth > 0. {
                    self.clear_contact(world, Vec3::Y * shift);
                }
                self.ground = Some(n);
                self.vertical_speed = 0.;
            }
        }
        if !(self.body.center - start).is_finite() {
            self.body.center = start;
            self.vertical_speed = 0.;
            self.ground = previous;
        }
        self.body.center - start
    }
}
