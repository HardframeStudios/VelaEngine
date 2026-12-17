//! Extract an explicit mover before visual LOD. Deltas are in actor space:
//! apply translation with the old actor orientation, then append rotation.
use crate::{AnimationClip, AnimationError, AnimationMixer, Channel, Local, Pose, Result};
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
#[derive(Debug)]
pub struct RootMotion {
    pub joint: u32,
    pub rest: Local,
    pub translation: Option<usize>,
    pub rotation: Option<usize>,
    pub delta: RootDelta,
    pub velocity: RootVelocity,
    pub from_velocity: RootVelocity,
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
    pub fn advance(
        &mut self,
        clip: &AnimationClip,
        [a, b]: [f32; 2],
        loops: i64,
        dt: f32,
        [elapsed, duration]: [f32; 2],
    ) -> Result<()> {
        self.delta = RootDelta::default();
        if dt <= 0. {
            return Ok(());
        }
        let mut delta = self.sample(clip, a)?.inverse();
        if loops != 0 {
            // In clip space the next cycle starts at end * inverse(start).
            let cycle = self
                .sample(clip, clip.duration)?
                .then(self.sample(clip, 0.)?.inverse());
            delta = delta.then(cycle.repeat(loops));
        }
        delta = delta.then(self.sample(clip, b)?);
        // Snapshot velocities just as the mixer snapshots the outgoing pose.
        // Integrate the linear fade over this tick, including a partial last tick.
        if elapsed < duration {
            let span = dt.min(duration - elapsed);
            let old = (1. - (elapsed + span * 0.5) / duration) * (span / dt);
            delta.translation = delta.translation.lerp(self.from_velocity.linear * dt, old);
            delta.rotation = delta
                .rotation
                .slerp(Quat::from_scaled_axis(self.from_velocity.angular * dt), old);
        }
        self.velocity = RootVelocity {
            linear: delta.translation / dt,
            angular: delta.rotation.to_scaled_axis() / dt,
        };
        self.delta = delta;
        Ok(())
    }
}
