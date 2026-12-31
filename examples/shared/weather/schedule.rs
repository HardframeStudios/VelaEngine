//! One outstanding prediction. A slow weather tick subsumes the light and
//! view ticks; idle cameras don't need a new world-oriented direction atlas.
use super::protocol::{Layout, Update, View};

pub const DEFAULT_HZ: u32 = 12;

pub struct Cadence {
    pub period: f64,
    pub next: f64,
}

impl Cadence {
    pub fn new(hz: u32) -> Self {
        let period = 1. / f64::from(hz);
        Self {
            period,
            next: period,
        }
    }

    pub fn consume(&mut self, now: f64) {
        // Skip missed intervals, retaining the original phase after a stall.
        self.next += (1. + ((now - self.next) / self.period).floor()) * self.period;
    }
}

pub struct Schedule {
    pub fast: Cadence,
    pub fields: Cadence,
    pub sent_at: f64,
    pub view: View,
    pub update: Update,
    pub light_changed: bool,
    pub moved: bool,
}

impl Schedule {
    pub fn new(hz: u32, field_hz: Option<u32>, view: View) -> Self {
        Self {
            fast: Cadence::new(hz),
            fields: Cadence::new(field_hz.unwrap_or(hz)),
            sent_at: 0.,
            view,
            update: Update::Full,
            light_changed: false,
            moved: false,
        }
    }

    /// Called only when the previous frame has been received. A change of
    /// sun, sky or ground invalidates *both* the lighting and the fog atlas.
    pub fn request(&mut self, now: f64, view: View, mist: bool) -> Option<Update> {
        if now < self.fast.next {
            return None;
        }
        self.fast.consume(now);
        self.light_changed = self.view[3..] != view[3..];
        self.moved = self.view[..3] != view[..3];
        self.update = if now >= self.fields.next {
            self.fields.consume(now);
            Update::Full
        } else if self.light_changed {
            Update::Relight
        } else if mist && self.moved {
            Update::Fog
        } else {
            return None;
        };
        self.sent_at = now;
        self.view = view;
        Some(self.update)
    }
}

/// Each group ping-pongs independently. A fog refresh must never restart
/// interpolation of cloud shadows or expose the old bank of wet materials.
#[derive(Clone, Copy)]
pub struct Blend {
    pub from: u32,
    pub to: u32,
    pub start: f64,
    pub period: f64,
}

impl Default for Blend {
    fn default() -> Self {
        Self {
            from: 0,
            to: 0,
            start: -1.,
            period: 1.,
        }
    }
}

impl Blend {
    pub fn advance(&mut self, layout: Layout, sent_at: f64, period: f64) {
        self.from = self.to;
        self.to = layout.layers - self.from;
        self.start = sent_at;
        self.period = period;
    }

    pub fn params(self, now: f64, mask: u32) -> [f32; 4] {
        let alpha = ((now - self.start) / self.period).clamp(0., 1.);
        [self.from as f32, self.to as f32, alpha as f32, mask as f32]
    }
}

#[derive(Default)]
pub struct Banks {
    pub fields: Blend,
    pub lighting: Blend,
    pub fog: Blend,
}

impl Banks {
    pub fn advance(&mut self, layout: Layout, schedule: &Schedule) {
        let t = schedule.sent_at;
        let slow = schedule.fields.period;
        let fast = schedule.fast.period;
        if schedule.update == Update::Full {
            self.fields.advance(layout, t, slow);
        }
        if schedule.update != Update::Fog {
            self.lighting
                .advance(layout, t, if schedule.light_changed { fast } else { slow });
        }
        // At rest mist only changes with the weather. Blend it across the
        // same interval as the lighting, instead of a short pulse every tick.
        let fog_period = if schedule.light_changed || schedule.moved {
            fast
        } else {
            slow
        };
        self.fog.advance(layout, t, fog_period);
    }

    pub fn destination(&self, layer: u32) -> u32 {
        match layer {
            0 | 1 => self.fields.to,
            4 => self.fog.to,
            _ => self.lighting.to,
        }
    }
}
