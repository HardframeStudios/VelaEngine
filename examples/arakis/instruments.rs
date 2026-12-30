use super::experiment::{DEPTH, Experiment, Layer, NAMES, Specimen, WIDTH};
use std::fmt::Write;
use vela::{diagnostics::FrameTimes, glam::Vec2, gpu::sand::Work, hud::Hud, sand::Kind};

pub const FOAM: [u8; 4] = [199, 222, 224, 255];
pub const ICE: [u8; 4] = [48, 185, 193, 255];
pub const AMBER: [u8; 4] = [251, 151, 47, 255];
pub const MUTED: [u8; 4] = [80, 116, 132, 255];
pub const INK: [u8; 4] = [1, 3, 5, 219];
pub const RULE: [u8; 4] = [32, 71, 80, 150];
pub const MODES: [(Specimen, &str); 6] = [
    (Specimen::Planet, "0 PLANET"),
    (Specimen::Dunes, "1 DUNES"),
    (Specimen::Cone, "2 CONE"),
    (Specimen::Flume, "3 CHUTE"),
    (Specimen::Static, "4 STATIC"),
    (Specimen::Compare, "5 COMPARE"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Scene(Specimen),
    Feed(Kind),
    Finer,
    Coarser,
    Natural,
    Gate,
    Readout,
}

/// Drawing and pointer hit testing share the same physical-pixel rectangles,
/// including on HiDPI displays and after interactive resizes.
#[derive(Clone, Copy)]
pub struct Layout {
    pub w: f32,
    pub h: f32,
    pub s: f32,
}
impl Layout {
    pub fn new([width, height]: [u32; 2]) -> Self {
        // Integer bitmap scale, also on Retina and 4K displays.
        let s = (width / 672).min(height / 384).max(1) as f32;
        Self {
            w: width as f32 / s,
            h: height as f32 / s,
            s,
        }
    }
    pub fn rect(self, action: Action) -> Option<[f32; 4]> {
        let toolbar = self.w > 385. && self.h >= 305.;
        let r = match action {
            Action::Scene(mode) => {
                let index = MODES.iter().position(|(m, _)| *m == mode)?;
                let x = 12. + index as f32 * 80.;
                if x + 77. > self.w || self.h < 105. {
                    return None;
                }
                [x, self.h - 30., 77., 19.]
            }
            Action::Feed(k) if toolbar => [12., 83. + k as u8 as f32 * 17., 168., 17.],
            Action::Finer if toolbar => [12., 222., 28., 18.],
            Action::Natural if toolbar => [41., 222., 110., 18.],
            Action::Coarser if toolbar => [152., 222., 28., 18.],
            Action::Gate => [12., 45., 168., 16.],
            _ => return None,
        };
        Some(r.map(|n| n * self.s))
    }
    pub fn hit(self, scene: Specimen, p: Vec2) -> Option<Action> {
        let inside =
            |[x, y, w, h]: [f32; 4]| (x..x + w).contains(&p.x) && (y..y + h).contains(&p.y);
        MODES
            .iter()
            .map(|(m, _)| Action::Scene(*m))
            .chain(Kind::ALL.map(Action::Feed))
            .chain([
                Action::Gate,
                Action::Finer,
                Action::Natural,
                Action::Coarser,
            ])
            .find(|&action| self.rect(action).is_some_and(inside))
            .or_else(|| {
                let point = p / self.s;
                let left = if self.rect(Action::Finer).is_some() {
                    if matches!(scene, Specimen::Dunes | Specimen::Compare) && self.h > 316. {
                        258.
                    } else {
                        240.
                    }
                } else {
                    61.
                };
                let on_card = (12.0..180.).contains(&point.x) && (11.0..left).contains(&point.y);
                let side = self.w > 360. && (self.w - 164.0..self.w - 12.).contains(&point.x);
                let section = self.w > 667. && self.h > 310. && point.y > self.h - 84.;
                let footer = self.w > 510.
                    && self.h > 295.
                    && (12.0..489.).contains(&point.x)
                    && (self.h - 48.0..self.h - 34.0).contains(&point.y);
                (on_card || footer || (side && (point.y < 78. || section)))
                    .then_some(Action::Readout)
            })
    }
}

pub struct Panel<'a> {
    pub times: &'a FrameTimes,
    pub layout: Layout,
    pub hover: Option<Action>,
    pub work: Work,
    pub paused: bool,
    pub contours: bool,
    pub text: &'a mut String,
}
impl Panel<'_> {
    pub fn draw(&mut self, hud: &mut Hud, sim: &Experiment) -> std::fmt::Result {
        let Layout { w, h, s } = self.layout;
        let live = matches!(sim.layer, Layer::Live(_));
        let planet = sim.scene == Specimen::Planet;
        let state = if self.paused {
            "PAUSED"
        } else if !live {
            "STATIC"
        } else if sim.manual.is_some() {
            "PROBE"
        } else if sim.feeding {
            "POURING"
        } else if sim.step.visited > 0 || self.work.grains > 0 {
            "SETTLE"
        } else {
            "ASLEEP"
        };
        let text = &mut self.text;
        // Mission plate and live gate.
        hud.rect([12. * s, 11. * s, 168. * s, 34. * s], INK);
        hud.rect([12. * s, 11. * s, 168. * s, 1.], AMBER);
        hud.text([19. * s, 17. * s], s * 2., FOAM, "ARAKIS");
        hud.text([140. * s, 22. * s], s, AMBER, "VELA");
        hud.text([20. * s, 34. * s], s, MUTED, sim.scene.name());
        if let Some(gate) = self.layout.rect(Action::Gate) {
            hud.rect(
                gate,
                if self.hover == Some(Action::Gate) {
                    RULE
                } else {
                    INK
                },
            );
            hud.rect(
                [20. * s, 50. * s, 4. * s, 5. * s],
                if sim.feeding && !self.paused {
                    ICE
                } else {
                    AMBER
                },
            );
            hud.text([30. * s, 49. * s], s, ICE, state);
            if self.contours {
                hud.text(
                    [107. * s, 49. * s],
                    s,
                    AMBER,
                    if planet { "ISO MAP" } else { "ISO 10MM" },
                );
            } else if live {
                hud.text([107. * s, 49. * s], s, MUTED, "[P] GATE");
            }
        }
        if self.layout.rect(Action::Finer).is_some() {
            let mix = sim.samples.mixture();
            let selected = sim.samples.kinds(sim.scene)[0];
            hud.rect([12. * s, 67. * s, 168. * s, 16. * s], INK);
            hud.text(
                [20. * s, 72. * s],
                s,
                ICE,
                if live { "FEED 01" } else { "SURFACE" },
            );
            hud.text([101. * s, 72. * s], s, MUTED, "SIZE / MM");
            for k in Kind::ALL {
                let action = Action::Feed(k);
                let Some(rect) = self.layout.rect(action) else {
                    continue;
                };
                let chosen = k == selected;
                let y = rect[1];
                let material = mix[k];
                let tint = material.albedo.to_array().map(|v| (v * 255.) as u8);
                let [r, g, b] = tint;
                let fill = if self.hover == Some(action) {
                    [10, 29, 36, 239]
                } else if chosen {
                    [32, 19, 9, 242]
                } else {
                    INK
                };
                hud.rect(rect, fill);
                if chosen {
                    hud.rect([rect[0], y, 2. * s, rect[3]], AMBER);
                }
                hud.rect([20. * s, y + 4. * s, 9. * s, 9. * s], [r, g, b, 255]);
                hud.rect([20. * s, y + 11. * s, 9. * s, 2. * s], [0, 0, 0, 90]);
                hud.text(
                    [36. * s, y + 5. * s],
                    s,
                    if chosen { AMBER } else { FOAM },
                    NAMES[k as usize],
                );
                text.clear();
                let [lo, hi] = material.diameter.map(|d| d * 1000.);
                if lo == hi {
                    write!(text, "{:>9.2}", lo)?;
                } else {
                    write!(text, "{lo:4.2}-{hi:4.2}")?;
                }
                hud.text(
                    [101. * s, y + 5. * s],
                    s,
                    if chosen { AMBER } else { MUTED },
                    text,
                );
            }
            for (action, label) in [
                (Action::Finer, "-"),
                (Action::Natural, "RESET SIZE"),
                (Action::Coarser, "+"),
            ] {
                if let Some(r) = self.layout.rect(action) {
                    let hot = self.hover == Some(action);
                    hud.rect(r, if hot { RULE } else { INK });
                    let x = r[0] + 0.5 * r[2] - label.len() as f32 * 4. * s;
                    hud.text([x, r[1] + 5. * s], s, if hot { FOAM } else { ICE }, label);
                }
            }
            if matches!(sim.scene, Specimen::Dunes | Specimen::Compare) && h > 316. {
                let [_, b, c] = sim.samples.kinds(sim.scene);
                hud.rect([12. * s, 242. * s, 168. * s, 16. * s], INK);
                text.clear();
                write!(text, "02 {:<6} 03 {}", NAMES[b as usize], NAMES[c as usize])?;
                hud.text([20. * s, 247. * s], s, MUTED, text);
            }
        }
        if w > 360. {
            let x = w - 164.;
            hud.rect([x * s, 11. * s, 152. * s, 67. * s], INK);
            hud.rect([x * s, 11. * s, 152. * s, 1.], ICE);
            let times = self.times.summary();
            text.clear();
            write!(text, "{:4.0} FPS", times.fps)?;
            hud.text([(x + 7.) * s, 19. * s], s, FOAM, text);
            text.clear();
            write!(text, "{:5.2}MS", sim.elapsed.as_secs_f64() * 1000.)?;
            hud.text([(x + 86.) * s, 19. * s], s, ICE, text);
            text.clear();
            if planet {
                write!(text, "RANGE {:7.1} KM", sim.range * 0.001)?;
            } else if live {
                write!(text, "{:7.1} ML", sim.volume() * 1e6)?;
            } else {
                write!(text, "{} CELLS", sim.surface().cells.len())?;
            }
            hud.text([(x + 7.) * s, 34. * s], s, AMBER, text);
            text.clear();
            if planet {
                let rate = if sim.feeding || sim.manual.is_some() {
                    sim.rate() * 1e-9
                } else {
                    0.
                };
                if rate >= 10000. {
                    write!(text, "{rate:10.3E} KM3/S")?;
                } else {
                    write!(text, "{:10.2} KM3/S", rate)?;
                }
            } else if live {
                write!(text, "{:7} GRAINS", self.work.grains)?;
            } else {
                write!(text, "{:7} B/TICK", self.work.surface_bytes)?;
            }
            hud.text([(x + 7.) * s, 47. * s], s, MUTED, text);
            for (k, ms) in self.times.history().enumerate() {
                let bar = (ms * 0.68).clamp(1., 10.) as f32;
                hud.rect(
                    [
                        (x + 144. - (self.times.count - k) as f32) * s,
                        (71. - bar) * s,
                        s,
                        bar * s,
                    ],
                    ICE,
                );
            }
        }
        if h > 310. && w > 667. {
            let x = w - 164.;
            hud.rect([x * s, (h - 84.) * s, 152. * s, 73. * s], INK);
            hud.text(
                [(x + 8.) * s, (h - 76.) * s],
                s,
                FOAM,
                if planet {
                    "EQUATOR / DEG"
                } else {
                    "X SECTION / MM"
                },
            );
            let z = match sim.scene {
                Specimen::Dunes | Specimen::Static => -DEPTH * 0.09,
                _ => 0.,
            };
            for j in 0..=4 {
                hud.rect(
                    [(x + 8. + j as f32 * 34.) * s, (h - 63.) * s, 1., 30. * s],
                    RULE,
                );
            }
            let surface = sim.surface();
            let (width, scale) = if planet {
                (
                    std::f32::consts::TAU * sim.detail.planet.radius,
                    324. / sim.detail.planet.radius,
                )
            } else {
                (WIDTH, 140.)
            };
            for i in 0..136 {
                let p = Vec2::new(width * (i as f32 / 135. - 0.5), z);
                let y = (surface.sample(p) * scale).clamp(0., 30.);
                let at = (x + 8. + i as f32) * s;
                let top = (h - 33. - y) * s;
                hud.rect([at, top, s, y * s], [89, 42, 11, 160]);
                hud.rect([at, top, s, s], AMBER);
            }
            hud.rect([(x + 8.) * s, (h - 32.) * s, 136. * s, 1.], RULE);
            hud.text(
                [(x + 8.) * s, (h - 26.) * s],
                s,
                MUTED,
                if planet {
                    "-180    0    +180"
                } else {
                    "-375    0    +375"
                },
            );
        }
        for (mode, label) in MODES {
            let action = Action::Scene(mode);
            let Some(rect) = self.layout.rect(action) else {
                continue;
            };
            let selected = sim.scene == mode;
            hud.rect(
                rect,
                if selected {
                    AMBER
                } else if self.hover == Some(action) {
                    RULE
                } else {
                    INK
                },
            );
            let x = rect[0] + 0.5 * rect[2] - label.len() as f32 * 4. * s;
            hud.text(
                [x.round(), rect[1] + 6. * s],
                s,
                if selected { [2, 5, 8, 255] } else { FOAM },
                label,
            );
        }
        if w > 510. && h > 295. {
            hud.rect([12. * s, (h - 48.) * s, 477. * s, 14. * s], INK);
            hud.text(
                [18. * s, (h - 45.) * s],
                s,
                MUTED,
                if planet {
                    "LMB POUR  RMB ORBIT  WHEEL ZOOM  D DESCEND  TAB MAP  H HUD"
                } else {
                    "LMB POUR  RMB ORBIT  WHEEL ZOOM  TAB MAP  H HUD  R RESET"
                },
            );
        }
        Ok(())
    }
}
