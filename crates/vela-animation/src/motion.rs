//! Extract an explicit mover before visual LOD. Deltas are in actor space:
//! apply translation with the old actor orientation, then append rotation.
use crate::{
    AnimationClip, AnimationError, AnimationMixer, Channel, Interpolation, Local, Pose, Result,
};
use glam::{Quat, Vec3};

#[derive(Debug, Default, Clone, Copy)]
pub struct RootDelta {
    pub translation: Vec3,
    pub rotation: Quat,
}
impl RootDelta {
    pub fn inverse(self) -> Self {
        let rotation = self.rotation.conjugate();
        Self {
            translation: rotation * -self.translation,
            rotation,
        }
    }
    pub fn then(self, next: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * next.translation,
            rotation: (self.rotation * next.rotation).normalize(),
        }
    }
    /// Binary exponentiation also handles turning, reverse and multi-loop strides.
    pub fn repeat(self, count: i64) -> Self {
        let mut step = if count < 0 { self.inverse() } else { self };
        let mut n = count.unsigned_abs();
        let mut out = Self::default();
        while n != 0 {
            if n & 1 != 0 {
                out = out.then(step);
            }
            n >>= 1;
            if n != 0 {
                step = step.then(step);
            }
        }
        out
    }
}
#[derive(Debug, Default, Clone, Copy)]
pub struct RootVelocity {
    pub linear: Vec3,
    pub angular: Vec3,
}
impl RootVelocity {
    /// Velocity of a point fixed to the actor, expressed in actor axes.
    pub fn at(self, point: Vec3) -> Vec3 {
        self.linear + self.angular.cross(point)
    }
}
#[derive(Debug)]
pub struct RootMotion {
    pub joint: u32,
    pub rest: Local,
    pub translation: Option<usize>,
    pub rotation: Option<usize>,
    pub delta: RootDelta,
    pub velocity: RootVelocity,
    pub from_velocity: RootVelocity,
    /// Blended actor orientation relative to the start of this fade.
    pub fade_rotation: Quat,
}
impl AnimationMixer {
    /// Select a parentless mover. Keep body bob/lean on a child joint.
    pub fn extract_root(&mut self, joint: u32) -> Result<&mut Self> {
        let node = self
            .pose
            .skeleton
            .joints
            .get(joint as usize)
            .ok_or(AnimationError::Target)?;
        if node.parent.is_some() {
            return Err(AnimationError::Hierarchy);
        }
        let mut root = RootMotion {
            joint,
            rest: node.rest,
            translation: None,
            rotation: None,
            delta: Default::default(),
            velocity: Default::default(),
            from_velocity: Default::default(),
            fade_rotation: Quat::IDENTITY,
        };
        root.bind(&self.clip);
        root.strip(&mut self.pose)?;
        self.from[joint as usize] = self.pose.local[joint as usize];
        self.pose.compose();
        self.root = Some(root);
        Ok(self)
    }
}
impl RootMotion {
    pub fn bind(&mut self, clip: &AnimationClip) {
        let find = |channel| {
            clip.tracks
                .iter()
                .rposition(|t| t.channel == channel && t.index == self.joint)
        };
        self.translation = find(Channel::Translation);
        self.rotation = find(Channel::Rotation);
        self.fade_rotation = Quat::IDENTITY;
        self.delta = RootDelta::default();
    }
    pub fn strip(&self, pose: &mut Pose) -> Result<()> {
        let root = pose
            .local
            .get_mut(self.joint as usize)
            .ok_or(AnimationError::Target)?;
        root.translation = self.rest.translation;
        root.rotation = self.rest.rotation;
        Ok(())
    }
    pub fn sample(&self, clip: &AnimationClip, time: f32) -> Result<RootDelta> {
        let sample = |i| {
            clip.tracks
                .get(i)
                .map(|t: &crate::AnimationTrack| t.sample(time))
                .ok_or(AnimationError::Track)
        };
        Ok(RootDelta {
            translation: match self.translation {
                Some(i) => sample(i)?.truncate(),
                None => self.rest.translation,
            },
            rotation: match self.rotation {
                Some(i) => Quat::from_array(sample(i)?.to_array()),
                None => self.rest.rotation,
            },
        })
    }
    /// Relative motion over an unattenuated span, including signed full cycles.
    pub fn between(&self, clip: &AnimationClip, a: f32, b: f32, loops: i64) -> Result<RootDelta> {
        let mut delta = self.pivot_delta(clip, a, b, loops)?;
        delta.translation += self.rest.translation - delta.rotation * self.rest.translation;
        Ok(delta)
    }

    /// Express the sampled relative transform in the stripped joint's rest
    /// basis. Apply the pivot offset only *after* blending rotation.
    pub fn pivot_delta(
        &self,
        clip: &AnimationClip,
        a: f32,
        b: f32,
        loops: i64,
    ) -> Result<RootDelta> {
        let start = self.sample(clip, a)?;
        let end = self.sample(clip, b)?;
        if self.rotation.is_none() {
            // The rest basis cancels exactly. Avoid exponentiating even a
            // tiny spurious rotation over millions of straight strides.
            let mut translation = end.translation - start.translation;
            if loops != 0 && self.translation.is_some() {
                let stride = self.sample(clip, clip.duration)?.translation
                    - self.sample(clip, 0.)?.translation;
                translation += stride * loops as f32;
            }
            return Ok(RootDelta {
                translation,
                rotation: Quat::IDENTITY,
            });
        }
        // Subtract before rotating: a stationary offset pivot must stay fixed,
        // including when raising a whole turning cycle to a large power.
        let relative = |a: RootDelta, b: RootDelta| RootDelta {
            translation: a.rotation.conjugate() * (b.translation - a.translation),
            rotation: (a.rotation.conjugate() * b.rotation).normalize(),
        };
        let step = if loops == 0 {
            relative(start, end)
        } else {
            let first = self.sample(clip, 0.)?;
            let cycle = relative(first, self.sample(clip, clip.duration)?);
            relative(start, first)
                .then(cycle.repeat(loops))
                .then(relative(first, end))
        };
        let basis = self.rest.rotation;
        Ok(RootDelta {
            translation: basis * step.translation,
            rotation: (basis * step.rotation * basis.conjugate()).normalize(),
        })
    }

    /// Bounds in playback order of the joint translation/rotation interval.
    /// At a key, select the interval we are about to traverse.
    pub fn interval(&self, clip: &AnimationClip, time: f64, reverse: bool) -> [f64; 2] {
        let (mut lo, mut hi) = (0_f64, f64::from(clip.duration));
        for index in [self.translation, self.rotation].into_iter().flatten() {
            let keys = &clip.tracks[index].times;
            let k = keys.partition_point(|&t| {
                if reverse {
                    f64::from(t) < time
                } else {
                    f64::from(t) <= time
                }
            });
            if k > 0 {
                lo = lo.max(keys[k - 1].into());
            }
            if let Some(&next) = keys.get(k) {
                hi = hi.min(next.into());
            }
        }
        if reverse { [hi, lo] } else { [lo, hi] }
    }

    /// A constant-rate span inferred from the two samples. The mixer supplies
    /// the actual rate separately so non-looping clips can stop mid-tick.
    pub fn advance(
        &mut self,
        clip: &AnimationClip,
        [a, b]: [f32; 2],
        loops: i64,
        dt: f32,
        fade: [f32; 2],
    ) -> Result<()> {
        let rate = if dt > 0. {
            (b - a + loops as f32 * clip.duration) / dt
        } else {
            0.
        };
        self.advance_at_rate(clip, [a.into(), b.into()], loops, dt, fade, rate)
    }

    /// Batch complete fade cycles at their mean starting weight. Translation
    /// with no turn is affine in that weight, so a single batch is exact.
    /// For noncommuting turns use bounded midpoint quadrature across the fade,
    /// preserving authored key order within each representative cycle.
    pub fn fade_cycles(
        &self,
        clip: &AnimationClip,
        clock: f64,
        duration: f32,
        rate: f64,
        count: i64,
    ) -> Result<RootDelta> {
        let reverse = rate < 0.;
        let length = f64::from(clip.duration);
        let period = length / rate.abs();
        let (start, end) = if reverse { (length, 0.) } else { (0., length) };
        let cycle = |root: &Self, base: f64, seconds: f64, fade: f32| -> Result<RootDelta> {
            let mut a = start;
            let mut delta = RootDelta::default();
            while a != end {
                let [_, b] = root.interval(clip, a, reverse);
                let span = (b - a) / (end - start);
                if span <= 0. {
                    return Err(AnimationError::Track);
                }
                let weight = (base + (a - start) / (end - start) * seconds) / f64::from(fade);
                delta = delta.then(root.fade_prefix(
                    clip,
                    a as f32,
                    b as f32,
                    [weight as f32, (span * seconds) as f32],
                    fade,
                    reverse,
                )?);
                a = b;
            }
            Ok(delta)
        };
        if self.from_velocity.angular == Vec3::ZERO
            && self.rotation.is_none_or(|i| clip.tracks[i].is_constant())
        {
            // Separate constant and ramp terms. Adding a tiny period to a
            // large f32 weight would erase the motion of an out-and-back cycle.
            let straight = Self {
                rotation: None,
                ..*self
            };
            let stride = straight.pivot_delta(clip, start as f32, end as f32, 0)?;
            let ramp = cycle(&straight, 0., 1., 1.)?;
            let middle = clock + (count - 1) as f64 * 0.5 * period;
            let factor = count as f64 / f64::from(duration);
            let mut translation = stride.translation * (middle * factor) as f32
                + ramp.translation * (period * factor) as f32;
            // A fixed orientation changes the translation basis, not the
            // weights. Apply it once, after summing in authored coordinates.
            if let Some(i) = self.rotation {
                let fixed = Quat::from_array(clip.tracks[i].sample(0.).to_array());
                translation = self.rest.rotation * (fixed.conjugate() * translation);
            }
            return Ok(RootDelta {
                translation,
                rotation: Quat::IDENTITY,
            });
        }
        let batches = count.min(64);
        let mut out = RootDelta::default();
        let mut done = 0;
        for batch in 0..batches {
            let n = (count - done) / (batches - batch);
            let middle = clock + (done as f64 + (n - 1) as f64 * 0.5) * period;
            out = out.then(cycle(self, middle, period, duration)?.repeat(n));
            done += n;
        }
        Ok(out)
    }

    pub fn advance_at_rate(
        &mut self,
        clip: &AnimationClip,
        [mut a, b]: [f64; 2],
        mut loops: i64,
        dt: f32,
        [elapsed, duration]: [f32; 2],
        rate: f32,
    ) -> Result<()> {
        self.delta = RootDelta::default();
        if dt <= 0. {
            return Ok(());
        }
        if [self.translation, self.rotation]
            .into_iter()
            .flatten()
            .any(|i| i >= clip.tracks.len())
            || !rate.is_finite()
        {
            return Err(AnimationError::Track);
        }
        let mut delta = RootDelta::default();
        let moving = loops != 0 || a != b;
        let mut tail = true;
        let mut incoming_frame = Quat::IDENTITY;
        let pivot = self.rest.translation;
        let outgoing = self.from_velocity.at(pivot);
        let mut angular_span = 0.;
        if elapsed < duration {
            let rate = f64::from(rate);
            let length = f64::from(clip.duration);
            let mut clock = f64::from(elapsed);
            let finish = (clock + f64::from(dt)).min(f64::from(duration));
            tail = clock + f64::from(dt) > finish;
            let reverse = rate < 0.;
            while clock < finish {
                if reverse && a == 0. && loops < 0 {
                    a = length;
                    loops += 1;
                }
                if !reverse && a == length && loops > 0 {
                    a = 0.;
                    loops -= 1;
                }
                if rate == 0. || length == 0. || (a == b && loops == 0) {
                    // A clamped clip contributes no motion for the rest of the fade.
                    let prefix = |t: f64| {
                        let old = (t * (1. - 0.5 * t / f64::from(duration))) as f32;
                        RootDelta {
                            translation: Vec3::ZERO,
                            rotation: Quat::from_scaled_axis(self.from_velocity.angular * old),
                        }
                    };
                    delta = delta.then(prefix(clock).inverse().then(prefix(finish)));
                    break;
                }
                // Leave the endpoint interval to the normal path for its
                // one-sided velocity. Never step once per microscopic loop.
                const MAX_EXACT_CYCLES: i64 = 1024;
                let boundary = if reverse { length } else { 0. };
                if loops.saturating_abs() > MAX_EXACT_CYCLES && a == boundary {
                    let period = length / rate.abs();
                    let whole = ((finish - clock) / period) as i64;
                    let count = whole.min(loops.saturating_abs()).saturating_sub(1);
                    if count >= MAX_EXACT_CYCLES {
                        delta = delta.then(self.fade_cycles(clip, clock, duration, rate, count)?);
                        clock = (clock + period * count as f64).min(finish);
                        loops -= loops.signum() * count;
                        continue;
                    }
                }
                let [start, limit] = self.interval(clip, a, reverse);
                let end = if loops != 0 {
                    limit
                } else if reverse {
                    limit.max(b)
                } else {
                    limit.min(b)
                };
                let span = (end - a) / rate;
                if span <= 0. {
                    return Err(AnimationError::Track);
                }
                let next = if span <= finish - clock {
                    end
                } else {
                    a + (finish - clock) * rate
                };
                // Anchor partial spans at the authored boundary (or fade start),
                // never at the last tick. Prefix transforms telescope even when
                // translation and rotation are blended together.
                let origin = if reverse {
                    start.min(a - clock * rate)
                } else {
                    start.max(a - clock * rate)
                };
                let base = clock - (a - origin) / rate;
                let prefix = |t: f64| {
                    self.fade_prefix(
                        clip,
                        origin as f32,
                        t as f32,
                        [
                            (base / f64::from(duration)) as f32,
                            ((t - origin) / rate) as f32,
                        ],
                        duration,
                        reverse,
                    )
                };
                let old = prefix(a)?;
                let new = prefix(next)?;
                delta = delta.then(old.inverse().then(new));
                angular_span = ((next - origin) / rate) as f32;
                if !tail && span >= finish - clock && self.translation.is_some() {
                    // The authored velocity is in endpoint axes, but the
                    // translation prefix moves in the interval anchor's axes.
                    incoming_frame = new.rotation.conjugate();
                    if self.rotation.is_some() {
                        incoming_frame *= self
                            .pivot_delta(clip, origin as f32, next as f32, 0)?
                            .rotation;
                    }
                }
                a = next;
                clock = if span >= finish - clock {
                    finish
                } else {
                    clock + span
                };
            }
            // An interrupted clip coasts along its last world-space tangent.
            // Integrate the outgoing velocity in the fade-start frame, even
            // when the incoming clip crosses keys or the actor keeps turning.
            let seconds = finish - f64::from(elapsed);
            let old = seconds * (1. - (f64::from(elapsed) + seconds * 0.5) / f64::from(duration));
            delta.translation += self.fade_rotation.conjugate() * outgoing * old as f32;
            self.fade_rotation = (self.fade_rotation * delta.rotation).normalize();
        }
        if tail {
            delta = delta.then(self.pivot_delta(clip, a as f32, b as f32, loops)?);
        }
        delta.translation += pivot - delta.rotation * pivot;
        let incoming = if moving && rate != 0. {
            let t = if b == 0. && rate > 0. {
                clip.duration
            } else {
                b as f32
            };
            self.pivot_velocity(clip, t, rate)?
        } else {
            RootVelocity::default()
        };
        self.velocity = if tail {
            incoming
        } else {
            let w = ((elapsed + dt) / duration).min(1.);
            let spin = self.from_velocity.angular;
            let mut angular = spin.lerp(incoming.angular, w);
            if spin != Vec3::ZERO
                && self
                    .rotation
                    .is_some_and(|i| clip.tracks[i].interpolation == Interpolation::Linear)
            {
                // The linear prefix is exp(axis), not a product of infinitesimal
                // turns. Its body velocity is the SO(3) right Jacobian times
                // axis', not simply axis' when the two spins are not parallel.
                let mean = w - 0.5 * angular_span / duration;
                let axis = spin.lerp(incoming.angular, mean) * angular_span;
                let angle = axis.length();
                let (a, b) = if angle < 0.01 {
                    (0.5, 1. / 6.)
                } else {
                    let (s, c) = angle.sin_cos();
                    ((1. - c) / angle.powi(2), (angle - s) / angle.powi(3))
                };
                let cross = axis.cross(angular);
                angular += axis.cross(cross) * b - cross * a;
            }
            RootVelocity {
                linear: (self.fade_rotation.conjugate() * outgoing)
                    .lerp(incoming_frame * incoming.linear, w),
                angular,
            }
        };
        self.velocity.linear -= self.velocity.angular.cross(pivot);
        self.delta = delta;
        Ok(())
    }

    /// One-sided endpoint velocity for interruptible fades. Differentiate the
    /// authored interval, not the (possibly tiny) final fragment of the tick.
    pub fn velocity_at(&self, clip: &AnimationClip, t: f32, rate: f32) -> Result<RootVelocity> {
        let mut velocity = self.pivot_velocity(clip, t, rate)?;
        velocity.linear -= velocity.angular.cross(self.rest.translation);
        Ok(velocity)
    }

    pub fn pivot_velocity(&self, clip: &AnimationClip, t: f32, rate: f32) -> Result<RootVelocity> {
        let mut velocity = RootVelocity::default();
        for i in [self.translation, self.rotation].into_iter().flatten() {
            let track = clip.tracks.get(i).ok_or(AnimationError::Track)?;
            let hi = track
                .times
                .partition_point(|&k| if rate > 0. { k < t } else { k <= t });
            if hi == 0 || hi == track.times.len() || track.interpolation == Interpolation::Step {
                continue;
            }
            let lo = hi - 1;
            let span = track.times[hi] - track.times[lo];
            let a = track.values.decode(lo);
            let b = track.values.decode(hi);
            let angular = track.channel == Channel::Rotation;
            let slope = if let Some(tangents) = &track.tangents {
                let u = (t - track.times[lo]) / span;
                let s = 1. - u;
                let m = tangents.decode(2 * lo + 1);
                let n = tangents.decode(2 * hi);
                let derivative = (b - a) * (6. * u * s / span)
                    + m * (s * (1. - 3. * u))
                    + n * (u * (3. * u - 2.));
                if angular {
                    // For q = normalize(v), the radial term drops out of
                    // 2 * imag(conjugate(q) * q').
                    let v = a * (s * s * (1. + 2. * u))
                        + b * (u * u * (3. - 2. * u))
                        + (m * s - n * u) * (span * u * s);
                    let spin = Quat::from_array(v.to_array()).conjugate()
                        * Quat::from_array(derivative.to_array());
                    spin.xyz() * (2. / v.length_squared().max(f32::EPSILON))
                } else {
                    derivative.truncate()
                }
            } else if angular {
                let q = Quat::from_array(a.to_array()).normalize().conjugate()
                    * Quat::from_array(b.to_array()).normalize();
                Self::shortest_axis(q) / span
            } else {
                (b - a).truncate() / span
            };
            if angular {
                velocity.angular = self.rest.rotation * slope * rate;
            } else {
                let rotation = match self.rotation {
                    Some(j) => Quat::from_array(
                        clip.tracks
                            .get(j)
                            .ok_or(AnimationError::Track)?
                            .sample(t)
                            .to_array(),
                    ),
                    None => self.rest.rotation,
                };
                velocity.linear = self.rest.rotation * (rotation.conjugate() * slope) * rate;
            }
        }
        Ok(velocity)
    }

    pub fn shortest_axis(q: Quat) -> Vec3 {
        Self::signed_axis(if q.w < 0. { -q } else { q })
    }

    pub fn signed_axis(q: Quat) -> Vec3 {
        // glam treats a very small turn as zero. Its first-order logarithm
        // still matters when the same cycle is repeated billions of times.
        if q.w > 0. && q.xyz().length_squared() < 1e-8 {
            q.xyz() * 2.
        } else {
            q.to_scaled_axis()
        }
    }

    /// Integrate w dx over one key interval. Linear velocity uses mean weight;
    /// for Hermite, integration by parts and Simpson's rule are exact. Rotation
    /// is blended in the local tangent space of this same fixed anchor.
    pub fn fade_prefix(
        &self,
        clip: &AnimationClip,
        a: f32,
        b: f32,
        [weight, seconds]: [f32; 2],
        duration: f32,
        reverse: bool,
    ) -> Result<RootDelta> {
        if seconds == 0. {
            return Ok(RootDelta::default());
        }
        let change = seconds / duration;
        let mean = weight + 0.5 * change;
        let old = (1. - mean) * seconds;
        let d = self.pivot_delta(clip, a, b, 0)?;
        let step_weight = if reverse { weight } else { weight + change };
        let translation = match self.translation.map(|i| clip.tracks[i].interpolation) {
            None => Vec3::ZERO,
            Some(Interpolation::Step) => d.translation * step_weight,
            Some(Interpolation::Linear) => d.translation * mean,
            Some(Interpolation::Cubic) => {
                let mid = self.pivot_delta(clip, a, a + (b - a) * 0.5, 0)?;
                d.translation * (weight + change)
                    - (d.translation + 4. * mid.translation) * (change / 6.)
            }
        };
        let spin = self.from_velocity.angular;
        let rotation = if let Some(i) = self.rotation
            && clip.tracks[i].interpolation == Interpolation::Cubic
        {
            // glTF cubic quaternions are signed Hermite curves, not shortest
            // arcs. Follow ordered increments instead of folding the endpoint
            // through pi. Fixed prefix quadrature is independent of tick rate.
            const STEPS: usize = 32;
            let mut cursor = 0;
            let mut sample =
                |t| Quat::from_array(clip.tracks[i].sample_with_cursor(t, &mut cursor).to_array());
            let mut previous = sample(a);
            let mut turn = Quat::IDENTITY;
            for j in 1..=STEPS {
                let u = j as f32 / STEPS as f32;
                let q = sample(if j == STEPS { b } else { a + (b - a) * u });
                let arc = self.rest.rotation * Self::signed_axis(previous.conjugate() * q);
                let w = weight + change * ((j as f32 - 0.5) / STEPS as f32);
                turn *=
                    Quat::from_scaled_axis(arc * w + spin * ((1. - w) * seconds / STEPS as f32));
                previous = q;
            }
            turn.normalize()
        } else {
            let w = if self
                .rotation
                .is_some_and(|i| clip.tracks[i].interpolation == Interpolation::Step)
            {
                step_weight
            } else {
                mean
            };
            Quat::from_scaled_axis(spin * old + Self::shortest_axis(d.rotation) * w)
        };
        Ok(RootDelta {
            translation,
            rotation,
        })
    }
}
