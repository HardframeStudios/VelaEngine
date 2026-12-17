//! Ordered gameplay messages. Keep `Events<T>` in `World::resources`, inspect
//! `pending` from multiple systems and drain once after the last consumer.
use crate::scene::{Object, Scene};
use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameplayEvent {
    Enter { actor: Object, target: Object },
    Exit { actor: Object, target: Object },
    Interact { actor: Object, target: Object },
    Animation { actor: Object, marker: u32 },
}

pub struct Events<T = GameplayEvent> {
    pub pending: Vec<T>,
}
impl<T> Default for Events<T> {
    fn default() -> Self {
        Self::with_capacity(32)
    }
}
impl<T> Events<T> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pending: Vec::with_capacity(capacity),
        }
    }
    pub fn send(&mut self, event: T) {
        self.pending.push(event);
    }
    pub fn drain(&mut self) -> std::vec::Drain<'_, T> {
        self.pending.drain(..)
    }
}

pub use crate::scene::Trigger;
impl Trigger {
    pub fn contains(self, delta: Vec3) -> bool {
        delta.abs().cmple(self.half).all()
    }
}

/// One sensor per actor. Targets are generational handles, not slot numbers.
pub struct Sensor {
    pub actor: Object,
    pub inside: Vec<Object>,
    pub focus: Option<Object>,
}
impl Sensor {
    pub fn new(actor: Object) -> Self {
        Self {
            actor,
            inside: Vec::with_capacity(4),
            focus: None,
        }
    }
    /// Call after `update_world`. Exits (including despawns) precede entries.
    /// The closest interactive volume receives a single use edge.
    pub fn update(&mut self, scene: &Scene, interact: bool, events: &mut Events) {
        let actor = self.actor;
        let position = scene.world_matrix(actor).map(|m| Vec3::from(m.translation));
        let distance = |target, trigger: Trigger| {
            let delta = Vec3::from(scene.world_matrix(target)?.translation) - position?;
            (target != actor && trigger.contains(delta)).then(|| delta.length_squared())
        };
        self.inside.retain(|&target| {
            let keep = scene
                .get::<Trigger>(target)
                .is_some_and(|&t| distance(target, t).is_some());
            if !keep {
                events.send(GameplayEvent::Exit { actor, target });
            }
            keep
        });
        self.focus = None;
        if position.is_none() {
            return;
        }
        let mut best = (f32::INFINITY, u32::MAX);
        for (target, &trigger) in scene.iter::<Trigger>() {
            let Some(d) = distance(target, trigger) else {
                continue;
            };
            if !self.inside.contains(&target) {
                self.inside.push(target);
                events.send(GameplayEvent::Enter { actor, target });
            }
            if trigger.interactive && (d, target.slot) < best {
                best = (d, target.slot);
                self.focus = Some(target);
            }
        }
        if interact && let Some(target) = self.focus {
            events.send(GameplayEvent::Interact { actor, target });
        }
    }
}

/// Sorted (seconds, message) pairs for one clip. Intervals exclude the old
/// playhead and include the new one, including in reverse. In looping clips
/// use time zero rather than duration for a marker on the seam.
#[derive(Clone, Copy)]
pub struct Markers<'a>(pub &'a [(f64, u32)]);
impl Markers<'_> {
    /// Playheads are unwrapped (e.g. 0.9 -> 2.1). Reject malformed tracks
    /// and discontinuities over 1024 loops rather than flooding the queue.
    pub fn emit(
        self,
        actor: Object,
        range: [f64; 2],
        duration: f64,
        looping: bool,
        events: &mut Events,
    ) -> bool {
        let [mut start, mut end] = range;
        if !start.is_finite()
            || !end.is_finite()
            || !duration.is_finite()
            || duration <= 0.
            || !self.0.is_sorted_by(|a, b| a.0 <= b.0)
            || self
                .0
                .iter()
                .any(|&(t, _)| !(0. ..=duration).contains(&t) || (looping && t == duration))
        {
            return false;
        }
        if looping {
            let span = end - start;
            if (span / duration).abs() > 1024. {
                return false;
            }
            start = start.rem_euclid(duration);
            end = start + span;
            if !end.is_finite() {
                return false;
            }
        } else {
            start = start.clamp(0., duration);
            end = end.clamp(0., duration);
        }
        let last = if looping {
            (end / duration).floor() as i32
        } else {
            0
        };
        let mut send = |marker| events.send(GameplayEvent::Animation { actor, marker });
        if start < end {
            for cycle in 0..=last {
                for &(t, id) in self.0 {
                    let at = t + cycle as f64 * duration;
                    if start < at && at <= end {
                        send(id);
                    }
                }
            }
        } else if start > end {
            for cycle in (last..=0).rev() {
                for &(t, id) in self.0.iter().rev() {
                    let at = t + cycle as f64 * duration;
                    if end <= at && at < start {
                        send(id);
                    }
                }
            }
        }
        true
    }
    /// Call before `AnimationMixer::update`, even when the pose is culled.
    #[cfg(feature = "animation-blending")]
    pub fn advance(
        self,
        actor: Object,
        mixer: &crate::animation::AnimationMixer,
        dt: f32,
        events: &mut Events,
    ) -> bool {
        let duration = f64::from(mixer.clip.duration);
        let start = if mixer.starting && !mixer.looping && mixer.speed < 0. && mixer.time == 0. {
            duration
        } else {
            mixer.time
        };
        self.emit(
            actor,
            [
                start,
                start + f64::from(dt.max(0.)) * f64::from(mixer.speed),
            ],
            duration,
            mixer.looping,
            events,
        )
    }
}
