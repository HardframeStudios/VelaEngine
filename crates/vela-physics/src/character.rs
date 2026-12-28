use crate::{Capsule, Filter, SpatialWorld};
use glam::Vec3;

/// Why [`Character::try_climb`] declined a curb/stair step-up attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClimbRejection {
    NoHorizontalMotion,
    BlockedHeadroom,
    BlockedForward,
    NoLandingSurface,
    UnwalkableLanding,
    RiseOutOfRange,
}

/// Diagnostic outcome of [`Character::try_climb`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClimbOutcome {
    Climbed {
        rise: f32,
        normal: Vec3,
        collider_id: u32,
    },
    Rejected(ClimbRejection),
}

impl ClimbOutcome {
    pub fn climbed(self) -> bool {
        matches!(self, Self::Climbed { .. })
    }
}

/// Tunable edge-case parameters for [`Character::try_climb`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct ClimbConfig {
    /// Contacts with `|normal.y| < grazing_normal_y` and penetration within skin
    /// tolerance are ignored on vertical climb sweeps (`+up` / `-up`) and ground-snap.
    pub grazing_normal_y: f32,
    /// Horizontal collide-and-slide iterations during the lifted forward sweep.
    pub slide_iterations: u32,
    /// Maximum non-forward lateral clearance shift (world units) off steep side
    /// overhangs such as wall handrails/conduits (`-threshold < normal.y < -grazing`).
    pub overhang_clearance: f32,
    /// Inward offsets past the exact bottom-hemisphere lip contact for narrow open-riser treads.
    pub lip_probe_inward: [f32; 4],
    /// Lateral `±` offset around each lip probe to sidestep tread bumps or rebar.
    pub lip_probe_lateral: f32,
}

impl Default for ClimbConfig {
    fn default() -> Self {
        Self {
            grazing_normal_y: 0.05,
            slide_iterations: 3,
            overhang_clearance: 0.08,
            lip_probe_inward: [0.015, 0.045, 0.095, 0.165],
            lip_probe_lateral: 0.03,
        }
    }
}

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
    /// Tunable parameters for stair/curb climbing.
    pub climb: ClimbConfig,
    /// Outcome of the most recent stair/curb climb attempt, for debugging.
    pub last_climb: Option<ClimbOutcome>,
    /// Downward impact speed (`>= 0`, world units/s) on the tick the character touched down
    /// (`0.0` when already grounded or still airborne). Cleared at the start of every [`Self::step`].
    pub last_landing_speed: f32,
}

/// Displacement and touchdown impact speed returned by [`Character::step_with_outcome`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepOutcome {
    pub motion: Vec3,
    pub landed_speed: f32,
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
            climb: ClimbConfig::default(),
            last_climb: None,
            last_landing_speed: 0.,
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
    /// Try a swept up/forward/down detour. Never add horizontal distance.
    pub fn climb(&mut self, world: &SpatialWorld, delta: Vec3, threshold: f32) -> bool {
        self.try_climb(world, delta, threshold, None).climbed()
    }
    /// Diagnostic stair/curb climb supporting partial headroom, partial forward
    /// travel on narrow landings, adjacent landing colliders, and inward riser
    /// tread probing for diagonal approaches.
    pub fn try_climb(
        &mut self,
        world: &SpatialWorld,
        delta: Vec3,
        threshold: f32,
        wall_normal: Option<Vec3>,
    ) -> ClimbOutcome {
        let outcome = self.try_climb_inner(world, delta, threshold, wall_normal);
        self.last_climb = Some(outcome);
        outcome
    }
    /// Vertical capsule sweep that ignores grazing nearly-vertical wall contacts.
    pub fn sweep_vertical_filtered(
        &self,
        world: &SpatialWorld,
        body: Capsule,
        delta: Vec3,
        tol: f32,
    ) -> Option<(u32, crate::SweepHit)> {
        let grazing = self.climb.grazing_normal_y.max(0.);
        let skin_limit = self.skin * 2. + tol;
        let mut best = None;
        world.sweep_capsule_hits(body, delta, self.filter, |id, hit| {
            if hit.contact.normal.y.abs() < grazing && hit.contact.depth <= skin_limit {
                return;
            }
            let sign = delta.y.signum();
            if best.is_none_or(|(old_id, old): (u32, crate::SweepHit)| {
                (
                    hit.fraction,
                    hit.contact.normal.y * sign,
                    -hit.contact.depth,
                    id,
                ) < (
                    old.fraction,
                    old.contact.normal.y * sign,
                    -old.contact.depth,
                    old_id,
                )
            }) {
                best = Some((id, hit));
            }
        });
        best
    }
    /// Internal step-climb helper invoked by [`Self::try_climb`].
    #[doc(hidden)]
    pub fn try_climb_inner(
        &mut self,
        world: &SpatialWorld,
        delta: Vec3,
        threshold: f32,
        wall_normal: Option<Vec3>,
    ) -> ClimbOutcome {
        let forward = Vec3::new(delta.x, 0., delta.z);
        let Some(dir) = forward.try_normalize() else {
            return ClimbOutcome::Rejected(ClimbRejection::NoHorizontalMotion);
        };
        let tol = self.body.sweep_tolerance();
        let max_up = self.step_height + self.skin;
        let mut body = self.body;

        // 1. Upward lift: filter grazing vertical walls, and allow a small strictly
        //    perpendicular clearance shift off steep side overhangs (handrails/conduits)
        //    while stopping strictly on real ceilings/soffits (`normal.y <= -threshold`).
        let mut up_hit = self.sweep_vertical_filtered(world, body, Vec3::Y * max_up, tol);
        let mut up_dist = match up_hit {
            None => max_up,
            Some((_, hit)) => (max_up * hit.fraction - self.skin).max(0.),
        };
        if let Some((_, hit)) = up_hit
            && up_dist < max_up - tol
            && hit.contact.normal.y > -threshold
            && self.climb.overhang_clearance > tol
        {
            let horiz = Vec3::new(hit.contact.normal.x, 0., hit.contact.normal.z);
            let lateral = horiz - dir * horiz.dot(dir);
            let side = horiz - dir * horiz.dot(dir).max(0.);
            // Require meaningful lateral deflection (> ~11.5 deg) so head-on sloped
            // overhangs do not push backward, while side conduits shift non-forward.
            if lateral.length_squared() > 0.04 * horiz.length_squared()
                && let Some(side_dir) = side.try_normalize()
            {
                let max_shift = self.climb.overhang_clearance;
                let probe_shifts = [max_shift * 0.4, max_shift];
                for shift_len in probe_shifts {
                    let shift = side_dir * shift_len;
                    let frac = world
                        .sweep_capsule(self.body, shift, self.filter)
                        .map_or(1., |(_, h)| h.fraction);
                    let actual_len = (shift_len * frac - self.skin).max(0.);
                    if actual_len <= tol {
                        continue;
                    }
                    let mut shifted = self.body;
                    shifted.center += side_dir * actual_len;
                    let retry_hit =
                        self.sweep_vertical_filtered(world, shifted, Vec3::Y * max_up, tol);
                    let retry_dist = match retry_hit {
                        None => max_up,
                        Some((_, h)) => (max_up * h.fraction - self.skin).max(0.),
                    };
                    if retry_dist > up_dist + tol {
                        body = shifted;
                        up_hit = retry_hit;
                        up_dist = retry_dist;
                        if up_hit.is_none() {
                            break;
                        }
                    }
                }
            }
        }
        if up_dist <= tol {
            return ClimbOutcome::Rejected(ClimbRejection::BlockedHeadroom);
        }
        let up = Vec3::Y * up_dist;
        body.center += up;

        // 2. Lifted forward sweep with horizontal collide-and-slide along side walls
        //    and horizontal skin clearance before sweeping downward.
        let iters = self.climb.slide_iterations.max(1);
        let mut remaining = forward;
        let mut moved = Vec3::ZERO;
        for _ in 0..iters {
            if remaining.length_squared() <= tol * tol {
                break;
            }
            match world.sweep_capsule(body, remaining, self.filter) {
                None => {
                    body.center += remaining;
                    moved += remaining;
                    break;
                }
                Some((_, hit)) => {
                    if hit.contact.depth > self.skin * 2. + tol {
                        break;
                    }
                    let step = remaining * hit.fraction;
                    body.center += step;
                    moved += step;
                    let wn = Vec3::new(hit.contact.normal.x, 0., hit.contact.normal.z);
                    let Some(wn_dir) = wn.try_normalize() else {
                        break;
                    };
                    let clear_dist = hit.contact.depth.max(0.) + self.skin.max(0.);
                    if clear_dist > 0. {
                        let clear_vec = wn_dir * clear_dist;
                        let clear_frac = world
                            .sweep_capsule(body, clear_vec, self.filter)
                            .map_or(1., |(_, h)| h.fraction);
                        body.center += clear_vec * clear_frac;
                    }
                    remaining *= 1. - hit.fraction;
                    remaining -= wn_dir * remaining.dot(wn_dir).min(0.);
                    if remaining.dot(dir) <= 0. {
                        break;
                    }
                }
            }
        }
        if moved.dot(dir) <= tol {
            return ClimbOutcome::Rejected(ClimbRejection::BlockedForward);
        }

        // 3. Downward landing sweep (filtering grazing nearly-vertical side walls).
        let Some((id, hit)) = self.sweep_vertical_filtered(world, body, -up, tol) else {
            return ClimbOutcome::Rejected(ClimbRejection::NoLandingSurface);
        };
        let mut normal = hit.contact.normal;
        let mut land_id = id;
        if normal.y <= 0. || hit.contact.depth > self.skin * 2. + tol {
            return ClimbOutcome::Rejected(ClimbRejection::UnwalkableLanding);
        }
        if normal.y < threshold {
            // Foot capsule rests on a riser lip or narrow open-riser tread edge:
            // compute the exact bottom-hemisphere contact and probe tightly inward
            // (with small lateral offsets for diamond-plate/rebar bumps), then fall
            // back to wider radius-fraction probes for rounded solid lips.
            let rise_est = (up.y * (1. - hit.fraction)).max(0.);
            let landed_center = body.center - up * hit.fraction;
            let sphere_center = landed_center - Vec3::Y * body.half_segment;
            let contact = sphere_center - normal * body.radius;
            let probe_top_y = self.feet().y + up.y;
            let lip_inward = Vec3::new(-normal.x, 0., -normal.z)
                .try_normalize()
                .or_else(|| wall_normal.and_then(|wn| Vec3::new(-wn.x, 0., -wn.z).try_normalize()))
                .unwrap_or(dir);
            let lip_lat = Vec3::new(-lip_inward.z, 0., lip_inward.x);
            let check_probe = |probe: Vec3| -> Option<(u32, Vec3)> {
                let tread = world.raycast(probe, -Vec3::Y, up.y, self.filter)?;
                let tread_rise = up.y - tread.distance;
                let height_ok = tread.id == id
                    || (tread_rise > tol
                        && tread_rise <= self.step_height + tol
                        && (tread_rise - rise_est).abs() <= self.body.radius + self.skin);
                if tread.normal.y >= threshold && tread.distance >= self.skin && height_ok {
                    Some((tread.id, tread.normal))
                } else {
                    None
                }
            };
            let mut found = None;
            let lat_offs = if self.climb.lip_probe_lateral > 0. {
                [
                    0.,
                    self.climb.lip_probe_lateral,
                    -self.climb.lip_probe_lateral,
                ]
            } else {
                [0., 0., 0.]
            };
            'lip: for &in_d in &self.climb.lip_probe_inward {
                for &lat in &lat_offs {
                    let pt = Vec3::new(
                        contact.x + lip_inward.x * in_d + lip_lat.x * lat,
                        probe_top_y,
                        contact.z + lip_inward.z * in_d + lip_lat.z * lat,
                    );
                    if let Some(hit_tread) = check_probe(pt) {
                        found = Some(hit_tread);
                        break 'lip;
                    }
                    if self.climb.lip_probe_lateral <= 0. {
                        break;
                    }
                }
            }
            if found.is_none() {
                let base = Vec3::new(body.center.x, probe_top_y, body.center.z);
                let wall_in =
                    wall_normal.and_then(|wn| Vec3::new(-wn.x, 0., -wn.z).try_normalize());
                let fallbacks = [
                    Some(base + dir * self.body.radius),
                    wall_in.map(|n| base + n * (self.body.radius * 0.65)),
                    Some(base + dir * (self.body.radius * 0.35)),
                ];
                for probe in fallbacks.into_iter().flatten() {
                    if let Some(hit_tread) = check_probe(probe) {
                        found = Some(hit_tread);
                        break;
                    }
                }
            }
            let Some((tid, tn)) = found else {
                return ClimbOutcome::Rejected(ClimbRejection::UnwalkableLanding);
            };
            land_id = tid;
            normal = tn;
        }
        // Stay within the vertical interval already verified clear by the upward sweep.
        body.center.y += (self.skin - up.y * hit.fraction).min(0.);
        let rise = body.center.y - self.body.center.y;
        if rise <= tol || rise > self.step_height + tol {
            return ClimbOutcome::Rejected(ClimbRejection::RiseOutOfRange);
        }
        self.body = body;
        self.ground = Some(normal);
        self.vertical_speed = 0.;
        ClimbOutcome::Climbed {
            rise,
            normal,
            collider_id: land_id,
        }
    }
    /// Trigger an immediate upward launch even while ungrounded (e.g. coyote-time jumps).
    /// Clears `self.ground` and sets `self.vertical_speed = self.jump_speed`.
    #[inline]
    pub fn jump_ungrounded(&mut self) {
        self.vertical_speed = self.jump_speed;
        self.ground = None;
    }

    /// As [`Self::step`], returning both net displacement and touchdown impact speed.
    #[inline]
    pub fn step_with_outcome(
        &mut self,
        world: &SpatialWorld,
        motion: Vec3,
        jump: bool,
        dt: f32,
    ) -> StepOutcome {
        let motion = self.step(world, motion, jump, dt);
        StepOutcome {
            motion,
            landed_speed: self.last_landing_speed,
        }
    }

    pub fn step(&mut self, world: &SpatialWorld, motion: Vec3, jump: bool, dt: f32) -> Vec3 {
        self.last_landing_speed = 0.;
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
        let takeoff = self.vertical_speed;
        // Only a supported displacement gets its height from horizontal travel.
        // A launch (and every subsequent airborne tick) owns its Y independently.
        let mut slope = previous.filter(|_| !launched);
        let rise = |n: Vec3, d: Vec3| -(n.x * d.x + n.z * d.z) / n.y;
        if let Some(n) = slope {
            delta.y = rise(n, delta);
            self.vertical_speed = 0.;
        } else {
            // The mean speed over the tick: exact for constant gravity at any tick length.
            self.vertical_speed -= self.gravity * dt;
            delta.y = (takeoff + self.vertical_speed) * 0.5 * dt;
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
            let touch_y = self.body.center.y + travel.y;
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
                    if previous.is_none() && self.vertical_speed < 0. {
                        // The speed at the touch, not at the end of the tick.
                        let drop = start.y - touch_y;
                        let speed = (takeoff * takeoff + 2. * self.gravity * drop)
                            .max(0.)
                            .sqrt()
                            .min(-self.vertical_speed);
                        self.last_landing_speed = self.last_landing_speed.max(speed);
                    }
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
                    && hit.contact.depth <= self.skin * 2. + self.body.sweep_tolerance()
                    && self.try_climb(world, delta, threshold, Some(n)).climbed()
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
            let grazing = self.climb.grazing_normal_y.max(0.);
            let skin_limit = self.skin * 2. + self.body.sweep_tolerance();
            world.sweep_capsule_hits(self.body, down, self.filter, |id, hit| {
                let y = hit.contact.normal.y;
                if y.abs() < grazing && hit.contact.depth <= skin_limit {
                    return;
                }
                first = first.min(hit.fraction);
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
                if previous.is_none() && self.vertical_speed < 0. {
                    self.last_landing_speed = self.last_landing_speed.max(-self.vertical_speed);
                }
                self.ground = Some(n);
                self.vertical_speed = 0.;
            }
        }
        if self.ground.is_none() {
            self.last_landing_speed = 0.;
        }
        if !(self.body.center - start).is_finite() {
            self.body.center = start;
            self.vertical_speed = 0.;
            self.ground = previous;
            self.last_landing_speed = 0.;
        }
        self.body.center - start
    }
}
