//! A compact locomotion graph. Gameplay supplies speed intent and support;
//! animation never guesses landing time from the jump clip's duration.
use crate::{AnimationClip, AnimationLod, AnimationMixer, Result, Skeleton};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocomotionState {
    Idle,
    Walk,
    Run,
    Jump,
}

pub struct Locomotion {
    pub clips: [Arc<AnimationClip>; 4],
    pub state: LocomotionState,
    pub mixer: AnimationMixer,
    pub walk_speed: f32,
    pub run_speed: f32,
    pub hysteresis: f32,
    pub fade: f32,
}
impl Locomotion {
    /// Clips in Idle, Walk, Run, Jump order. Speed thresholds are in m/s.
    pub fn new(skeleton: Arc<Skeleton>, clips: [Arc<AnimationClip>; 4]) -> Result<Self> {
        let mixer = AnimationMixer::new(skeleton, clips[0].clone())?;
        Ok(Self {
            clips,
            mixer,
            state: LocomotionState::Idle,
            walk_speed: 0.15,
            run_speed: 3.,
            hysteresis: 0.06,
            fade: 0.16,
        })
    }
    pub fn update(
        &mut self,
        dt: f32,
        speed: f32,
        grounded: bool,
        lod: AnimationLod,
    ) -> Result<bool> {
        use LocomotionState::*;
        let h = self.hysteresis.clamp(0., self.walk_speed.max(0.));
        let speed = speed.abs();
        let next = if !grounded {
            Jump
        } else if speed >= self.run_speed + if self.state == Run { -h } else { h } {
            Run
        } else if speed
            > self.walk_speed
                + if matches!(self.state, Walk | Run) {
                    -h
                } else {
                    h
                }
        {
            Walk
        } else {
            Idle
        };
        if next != self.state {
            let phase = if matches!((self.state, next), (Walk, Run) | (Run, Walk))
                && self.mixer.clip.duration > 0.
            {
                self.mixer.time / f64::from(self.mixer.clip.duration)
            } else {
                0.
            };
            self.state = next;
            self.mixer
                .play(self.clips[next as usize].clone(), self.fade);
            self.mixer.looping = next != Jump;
            self.mixer.time = phase * f64::from(self.mixer.clip.duration);
        }
        self.mixer.update(dt, lod)
    }
}
