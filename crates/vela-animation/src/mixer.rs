use crate::{AnimationClip, Local, Pose, Result, Skeleton};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct AnimationLod {
    pub visible: bool,
    pub stride: u32,
    pub phase: u32,
}
impl Default for AnimationLod {
    fn default() -> Self {
        Self {
            visible: true,
            stride: 1,
            phase: 0,
        }
    }
}
impl AnimationLod {
    pub fn for_screen_height(pixels: f32, phase: u32) -> Self {
        Self {
            visible: pixels > 0.,
            stride: if pixels >= 160. {
                1
            } else if pixels >= 48. {
                2
            } else {
                4
            },
            phase,
        }
    }
}

/// Each fade starts from the last displayed pose, so interrupting a fade
/// preserves continuity without creating another player.
pub struct AnimationMixer {
    #[cfg(feature = "root-motion")]
    pub root: Option<crate::RootMotion>,
    pub pose: Pose,
    pub clip: Arc<AnimationClip>,
    pub time: f64,
    pub starting: bool,
    pub speed: f32,
    pub looping: bool,
    pub from: Vec<Local>,
    #[cfg(feature = "morph-targets")]
    pub from_weights: Vec<f32>,
    pub fade_duration: f32,
    pub fade_elapsed: f32,
    pub frame: u64,
    pub visible: bool,
}
impl AnimationMixer {
    pub fn new(skeleton: Arc<Skeleton>, clip: Arc<AnimationClip>) -> Result<Self> {
        let mut pose = Pose::new(skeleton);
        clip.sample(0., &mut pose)?;
        Ok(Self {
            #[cfg(feature = "root-motion")]
            root: None,
            from: pose.local.clone(),
            #[cfg(feature = "morph-targets")]
            from_weights: pose.weights.clone(),
            pose,
            clip,
            time: 0.,
            starting: true,
            speed: 1.,
            looping: true,
            fade_duration: 0.,
            fade_elapsed: 0.,
            frame: 0,
            visible: false,
        })
    }
    pub fn play(&mut self, clip: Arc<AnimationClip>, fade_seconds: f32) -> &mut Self {
        self.from.copy_from_slice(&self.pose.local);
        #[cfg(feature = "morph-targets")]
        self.from_weights.copy_from_slice(&self.pose.weights);
        self.fade_duration = fade_seconds.max(0.);
        self.fade_elapsed = 0.;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            root.bind(&clip);
            root.from_velocity = root.velocity;
        }
        self.clip = clip;
        self.time = 0.;
        self.starting = true;
        self.visible = false;
        self
    }
    pub fn seek(&mut self, time: f32) -> Result<()> {
        self.starting = false;
        self.time = f64::from(self.clip.time(time, self.looping));
        self.fade_elapsed = self.fade_duration;
        self.clip.sample_local(self.time as f32, &mut self.pose)?;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            root.delta = Default::default();
            root.velocity = Default::default();
            root.fade_rotation = Default::default();
            root.strip(&mut self.pose)?;
        }
        self.pose.compose();
        Ok(())
    }
    /// Advance even when culled. Returns whether a new pose was evaluated.
    /// For shared poses pass the most detailed LOD of all visible followers.
    pub fn update(&mut self, dt: f32, lod: AnimationLod) -> Result<bool> {
        let dt = if dt.is_finite() { dt.max(0.) } else { 0. };
        let duration = f64::from(self.clip.duration);
        if self.starting && !self.looping && self.time == 0. && self.speed < 0. {
            self.time = duration;
        }
        self.starting = false;
        #[cfg(feature = "root-motion")]
        let start = self.time;
        let time = self.time + f64::from(dt) * f64::from(self.speed);
        self.time = if !time.is_finite() || duration <= 0. {
            0.
        } else if self.looping {
            time.rem_euclid(duration)
        } else {
            time.clamp(0., duration)
        };
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            let loops = if self.looping && duration > 0. && time.is_finite() {
                (time / duration).floor() as i64
            } else {
                0
            };
            root.advance_at_rate(
                &self.clip,
                [start, self.time],
                loops,
                dt,
                [self.fade_elapsed, self.fade_duration],
                self.speed,
            )?;
            if !self.looping && dt > 0. && (time <= 0. || time >= duration) {
                let old = if self.fade_elapsed < self.fade_duration {
                    (1. - (self.fade_elapsed + dt) / self.fade_duration).max(0.)
                } else {
                    0.
                };
                // The clamped clip stops at the pivot, not at the actor
                // origin. Coast in fade-start axes, then shift back to origin.
                let pivot = root.rest.translation;
                root.velocity.angular = root.from_velocity.angular * old;
                root.velocity.linear =
                    root.fade_rotation.conjugate() * root.from_velocity.at(pivot) * old
                        - root.velocity.angular.cross(pivot);
            }
        }
        self.fade_elapsed = (self.fade_elapsed + dt).min(self.fade_duration);
        let due = !self.visible
            || self
                .frame
                .wrapping_add(lod.phase as u64)
                .is_multiple_of(lod.stride.max(1) as u64);
        self.frame = self.frame.wrapping_add(1);
        self.visible = lod.visible;
        if !due || !lod.visible {
            return Ok(false);
        }
        self.clip.sample_local(self.time as f32, &mut self.pose)?;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &self.root {
            root.strip(&mut self.pose)?;
        }
        if self.fade_elapsed < self.fade_duration {
            let t = self.fade_elapsed / self.fade_duration;
            for (p, a) in self.pose.local.iter_mut().zip(&self.from) {
                p.translation = a.translation.lerp(p.translation, t);
                p.scale = a.scale.lerp(p.scale, t);
                p.rotation = a.rotation.slerp(p.rotation, t);
            }
            #[cfg(feature = "morph-targets")]
            for (w, &a) in self.pose.weights.iter_mut().zip(&self.from_weights) {
                *w = a + (*w - a) * t;
            }
        }
        self.pose.compose();
        Ok(true)
    }
}
