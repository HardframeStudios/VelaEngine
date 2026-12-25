//! Fingers on a canvas: a stick under the left thumb, looking around with the right one,
//! and taps. Knows nothing of the browser.
use crate::input::Event;
use std::time::Duration;
use vela::glam::Vec2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchOptions {
    /// Share of the width, from the left, where a finger becomes the stick. Zero: no stick,
    /// every finger looks around.
    pub stick_zone: f32,
    /// How far from where it went down the finger pushes the stick fully, in CSS pixels.
    pub stick_radius: f32,
    /// A finger that leaves within this time, and moves no farther than this, is a tap.
    pub tap_time: Duration,
    pub tap_distance: f32,
}

impl Default for TouchOptions {
    fn default() -> Self {
        Self {
            stick_zone: 0.45,
            stick_radius: 56.,
            tap_time: Duration::from_millis(280),
            tap_distance: 12.,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Stick,
    Look,
}

/// Points are in CSS pixels from the corner of the canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finger {
    pub id: i32,
    pub role: Role,
    pub start: Vec2,
    pub at: Vec2,
    pub down_ms: f64,
    /// It moved too far to be a tap.
    pub moved: bool,
}

/// One finger moves the stick and another looks around at the same time. A further finger
/// can tap, but takes neither over.
#[derive(Debug, Clone, PartialEq)]
pub struct Touches {
    pub options: TouchOptions,
    pub fingers: Vec<Finger>,
}

/// More fingers than two hands have.
pub const MAX_FINGERS: usize = 10;

impl Touches {
    pub fn new(options: TouchOptions) -> Self {
        Self {
            options,
            fingers: Vec::with_capacity(MAX_FINGERS),
        }
    }

    pub fn active(&self, role: Role) -> Option<&Finger> {
        self.fingers.iter().find(|finger| finger.role == role)
    }

    pub fn down(&mut self, id: i32, at: Vec2, width: f32, time_ms: f64) {
        if self.fingers.len() == MAX_FINGERS {
            return;
        }
        let left = at.x < width * self.options.stick_zone;
        let role = if left && self.active(Role::Stick).is_none() {
            Role::Stick
        } else {
            Role::Look
        };
        // The browser reuses a number only after its finger has gone.
        self.fingers.retain(|finger| finger.id != id);
        self.fingers.push(Finger {
            id,
            role,
            start: at,
            at,
            down_ms: time_ms,
            moved: false,
        });
    }

    /// How far the stick is pushed: `x` to the right, `y` forward, at most 1 long.
    pub fn stick(&self) -> Vec2 {
        self.active(Role::Stick).map_or(Vec2::ZERO, |finger| {
            let push = (finger.at - finger.start) / self.options.stick_radius.max(1.);
            (push * Vec2::new(1., -1.)).clamp_length_max(1.)
        })
    }

    pub fn moved(&mut self, id: i32, at: Vec2) -> Option<Event> {
        let far = self.options.tap_distance;
        let looking = self.active(Role::Look).map(|finger| finger.id);
        let finger = self.fingers.iter_mut().find(|finger| finger.id == id)?;
        let motion = at - finger.at;
        finger.at = at;
        finger.moved |= at.distance(finger.start) > far;
        match finger.role {
            Role::Stick => Some(Event::Stick(self.stick())),
            // Two fingers that look around would add up.
            Role::Look => (looking == Some(id)).then_some(Event::Motion(motion)),
        }
    }

    /// The finger left the glass: what that changes, and where it tapped if it was a tap.
    pub fn up(&mut self, id: i32, time_ms: f64) -> (Option<Event>, Option<Vec2>) {
        let Some(finger) = self.remove(id) else {
            return (None, None);
        };
        let quick = time_ms - finger.down_ms <= self.options.tap_time.as_secs_f64() * 1000.;
        let tap = (quick && !finger.moved).then_some(finger.at);
        (Self::released(finger), tap)
    }

    /// The system took the finger over, for a gesture of its own or a call.
    pub fn cancel(&mut self, id: i32) -> Option<Event> {
        self.remove(id).and_then(Self::released)
    }

    pub fn remove(&mut self, id: i32) -> Option<Finger> {
        let index = self.fingers.iter().position(|finger| finger.id == id)?;
        Some(self.fingers.remove(index))
    }

    pub fn released(finger: Finger) -> Option<Event> {
        (finger.role == Role::Stick).then_some(Event::Stick(Vec2::ZERO))
    }
}
