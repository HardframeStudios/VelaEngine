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
        let inside = |target, trigger: Trigger| {
            let delta = Vec3::from(scene.world_matrix(target)?.translation) - position?;
            (target != actor && trigger.contains(delta)).then_some(delta)
        };
        self.inside.retain(|&target| {
            let keep = scene
                .get::<Trigger>(target)
                .is_some_and(|&t| inside(target, t).is_some());
            if !keep {
                events.send(GameplayEvent::Exit { actor, target });
            }
            keep
        });
        self.focus = None;
        if position.is_none() {
            return;
        }
        let mut best = (f64::INFINITY, u32::MAX);
        for (target, &trigger) in scene.iter::<Trigger>() {
            let Some(delta) = inside(target, trigger) else {
                continue;
            };
            if !self.inside.contains(&target) {
                self.inside.push(target);
                events.send(GameplayEvent::Enter { actor, target });
            }
            if trigger.interactive {
                // Finite f32 offsets can overflow when squared in f32.
                let [x, y, z] = delta.to_array().map(f64::from);
                let rank = (x * x + y * y + z * z, target.slot);
                if rank < best {
                    best = rank;
                    self.focus = Some(target);
                }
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
        if !looping {
            start = start.clamp(0., duration);
            end = end.clamp(0., duration);
        }
        if start == end {
            return true;
        }
        let forward = start < end;
        let (low, high) = if forward { (start, end) } else { (end, start) };
        let mut send = |&(_, marker): &(f64, u32)| {
            events.send(GameplayEvent::Animation { actor, marker });
        };
        if !looping || (low >= 0. && high < duration) {
            if forward {
                for m in self.0 {
                    if low < m.0 && m.0 <= high {
                        send(m);
                    }
                }
            } else {
                for m in self.0.iter().rev() {
                    if low <= m.0 && m.0 < high {
                        send(m);
                    }
                }
            }
            return true;
        }
        if (high - low) / duration > 1024. {
            return false;
        }
        // Keep the cycle separate: adding a marker just below duration to
        // its base can round it onto the next seam, losing it on reverse.
        let split = |time: f64| {
            let nearest = (time / duration).round();
            let cycle = if nearest * duration > time {
                nearest - 1.
            } else {
                nearest
            };
            let base = cycle * duration;
            let local = time - base;
            let cut = self.0.partition_point(|&(t, _)| {
                // Match endpoints expressed in either local or absolute time.
                // At an exact seam only a zero marker belongs to this instant.
                if t == local || (local > 0. && t > 0. && base + t == time) {
                    forward
                } else {
                    t < local
                }
            });
            (cycle, cut)
        };
        let (first, from) = split(low);
        let (last, to) = split(high);
        let loops = (last - first) as u32;
        for i in 0..=loops {
            let cycle = if forward { i } else { loops - i };
            let begin = if cycle == 0 { from } else { 0 };
            let end = if cycle == loops { to } else { self.0.len() };
            let crossed = &self.0[begin..end];
            if forward {
                crossed.iter().for_each(&mut send);
            } else {
                crossed.iter().rev().for_each(&mut send);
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
