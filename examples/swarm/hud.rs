//! System Shock 2 style swarm survey overlay for `examples/swarm/main.rs`, built
//! from `vela::ui` elements: a species MFD (top left), a telemetry MFD with the
//! frame-time trace (top right), a specimen MFD below it, a clickable control
//! dock (bottom left) and a shortcut strip (bottom right).
#[path = "../shared/hud_kit.rs"]
pub mod hud_kit;

use super::{
    Key, Options,
    colony::{COLORS, Colony, NAMES, mind::Mind},
    planet,
};
use hud_kit::{Corner, Spark, anchor, bars, bounds, chip, fill, segments, space, spark, ss2};
use std::{
    fmt::{self, Write},
    time::Duration,
};
use vela::{
    diagnostics::FrameTimes,
    hud::Hud,
    ui::{Element, Point, Rect, Ui, UiInput, button, column, row, text},
};

/// Pointer and menu actions fed from window events in HUD space.
pub struct Mfd {
    pub dock: Ui<Key>,
    pub panels: Ui<Key>,
    pub frames: FrameTimes<90>,
    pub slots: Slots,
    /// Latest dock click, taken by the chamber after the frame.
    pub command: Option<Key>,
}

impl Default for Mfd {
    fn default() -> Self {
        Self {
            dock: ss2::ui(),
            panels: ss2::ui(),
            frames: FrameTimes::default(),
            slots: Slots::new(),
            command: None,
        }
    }
}

impl Mfd {
    /// Frame without a HUD: forget hover from the last shown frame.
    pub fn idle(&mut self) {
        self.dock.hover = None;
    }
}

/// Reused readout strings, formatted in place every frame.
pub struct Slots {
    pub counts: [String; 6],
    pub agents: String,
    pub fps: String,
    pub frame: String,
    pub ai: String,
    pub zoom: String,
    pub drawn: String,
    pub hauls: String,
    pub rate: String,
    pub species: String,
    pub activity: String,
    pub energy: String,
    pub missions: String,
    pub choices: String,
}

impl Slots {
    fn new() -> Self {
        Self {
            counts: std::array::from_fn(|_| String::with_capacity(12)),
            agents: String::with_capacity(16),
            fps: String::with_capacity(8),
            frame: String::with_capacity(28),
            ai: String::with_capacity(20),
            zoom: String::with_capacity(12),
            drawn: String::with_capacity(12),
            hauls: String::with_capacity(12),
            rate: String::with_capacity(16),
            species: String::with_capacity(20),
            activity: String::with_capacity(24),
            energy: String::with_capacity(8),
            missions: String::with_capacity(12),
            choices: String::with_capacity(12),
        }
    }

    fn clear(&mut self) {
        self.counts.iter_mut().for_each(String::clear);
        self.agents.clear();
        self.fps.clear();
        self.frame.clear();
        self.ai.clear();
        self.zoom.clear();
        self.drawn.clear();
        self.hauls.clear();
        self.rate.clear();
        self.species.clear();
        self.activity.clear();
        self.energy.clear();
        self.missions.clear();
        self.choices.clear();
    }
}

/// Physical-pixel metrics shared by every panel.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub screen: Point,
    /// Integer text scale; keeps the 8×8 bitmap font crisp on HiDPI targets.
    pub k: f32,
    pub px: f32,
    pub margin: f32,
}

impl Layout {
    pub fn new([width, height]: Point) -> Self {
        let k = if width >= 2200. && height >= 1200. {
            2.
        } else {
            1.
        };
        Self {
            screen: [width, height],
            k,
            px: k,
            margin: 14. * k,
        }
    }
}

/// Borrowed swarm state the overlay reads each frame.
pub struct Frame<'a> {
    pub colony: &'a Colony,
    pub opts: &'a Options,
    pub size: Point,
    pub zoom: f32,
    pub visible: usize,
    pub selection: Option<(usize, Mind)>,
    pub dt: Duration,
}

/// Paint a passive panel and frame it with the SS2 bevel.
pub fn panel(hud: &mut Hud, ui: &mut Ui<Key>, at: Point, root: Element<'_, Key>, px: f32) -> Rect {
    ui.show(hud, at, UiInput::default(), root);
    let rect = bounds(at, root.size);
    ss2::bevel(hud, rect, px);
    rect
}

/// Toggle state as button ink: lit when on, dim when off.
pub fn lit(on: bool) -> vela::ui::Color {
    if on { ss2::LIT } else { ss2::DIM }
}

impl Mfd {
    /// Lay out the whole overlay for this frame.
    pub fn draw(&mut self, hud: &mut Hud, f: &Frame<'_>, input: UiInput) -> fmt::Result {
        self.frames.record(f.dt);
        let summary = self.frames.summary();
        let l = Layout::new(f.size);
        let Layout { k, px, .. } = l;
        let colony = f.colony;
        let agents = f.opts.agents;
        let selected_kind = f.selection.map(|(kind, _)| kind);
        let lure_empty = colony.map.sites[planet::LURE].is_empty();
        self.slots.clear();
        let s = &mut self.slots;
        for (out, n) in s.counts.iter_mut().zip(colony.counts) {
            write!(out, "{n}")?;
        }
        write!(s.agents, "{agents}")?;
        if summary.samples == 0 {
            s.fps.push_str("  --");
            s.frame.push_str("--.-- MS");
        } else {
            write!(s.fps, "{:>4.0}", summary.fps)?;
            write!(
                s.frame,
                "{:5.2} MS  P95 {:5.2}",
                summary.mean_ms, summary.p95_ms
            )?;
        }
        write!(s.ai, "AI {:5.2} MS", colony.elapsed.as_secs_f64() * 1000.)?;
        write!(s.zoom, "X{:.2}", f.zoom)?;
        write!(s.drawn, "{}", f.visible)?;
        write!(s.hauls, "{}", colony.stats.deliveries)?;
        write!(s.rate, "TIME {:5.1}%", colony.rate * 100.)?;
        if let Some((kind, mind)) = f.selection {
            write!(s.species, "{} {:06}", NAMES[kind], f.opts.tracked)?;
            s.activity.push_str(mind.activity.label());
            write!(s.energy, "{:>3.0}%", mind.energy * 100.)?;
            write!(s.missions, "{}", mind.missions)?;
            write!(s.choices, "{}", mind.decisions)?;
        } else {
            s.species.push_str("NO CONTACT");
            s.activity.push_str("CLICK A SPECIMEN");
            s.energy.push_str("--");
            s.missions.push_str("--");
            s.choices.push_str("--");
        }

        // Species MFD: population share and the selected subject.
        let species_bars: [[Element<'_, Key>; 12]; 6] = std::array::from_fn(|i| {
            segments(
                colony.counts[i] as f32 / agents.max(1) as f32,
                [160. * k, 3. * k],
                2. * k,
                COLORS[i],
                ss2::OFF,
            )
        });
        let rows: [[Element<'_, Key>; 3]; 6] = std::array::from_fn(|i| {
            [
                fill(6. * k, 8. * k, COLORS[i]),
                ss2::label(NAMES[i], k)
                    .width(48. * k)
                    .color(if selected_kind == Some(i) {
                        ss2::LIT
                    } else {
                        ss2::INK
                    }),
                ss2::value(&self.slots.counts[i], k),
            ]
        });
        let species_rows: [[Element<'_, Key>; 2]; 6] =
            std::array::from_fn(|i| [row(&rows[i]).gap(4. * k), row(&species_bars[i]).gap(2. * k)]);
        let species: [Element<'_, Key>; 6] =
            std::array::from_fn(|i| column(&species_rows[i]).gap(3. * k));
        let header =
            [
                text("ELYTRA").scale(2. * k).color(ss2::LIT),
                ss2::label(if colony.paused { "HOLD" } else { "LIVE" }, k)
                    .color(if colony.paused { ss2::AMBER } else { ss2::DIM }),
            ];
        let agents_row = [
            ss2::label("AGENTS", k).width(56. * k),
            text(&self.slots.agents).scale(2.5 * k).color(ss2::LIT),
        ];
        let [sp0, sp1, sp2, sp3, sp4, sp5] = species;
        let survey = [
            row(&header).gap(12. * k),
            ss2::label("PLANETARY SWARM", k),
            ss2::divider(168. * k, px),
            row(&agents_row).gap(0.),
            ss2::label("SPECIES", k),
            sp0,
            sp1,
            sp2,
            sp3,
            sp4,
            sp5,
        ];
        let survey = column(&survey)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let at = anchor(survey.size, l.screen, Corner::TopLeft, l.margin);
        panel(hud, &mut self.panels, at, survey, px);

        // Telemetry MFD: frame pacing, camera scale and delivered pollen.
        let cells = spark::<Key, 90>(
            &self.frames,
            Spark {
                size: [200. * k, 24. * k],
                ceiling: 33.3,
                alarm: 16.7,
                color: ss2::INK,
                hot: ss2::AMBER,
                track: ss2::WELL,
            },
        );
        let graph = bars(&cells);
        let header = [
            ss2::label("FPS", k),
            text(&self.slots.fps).scale(3. * k).color(ss2::LIT),
        ];
        let line = |caption, reading| {
            [
                ss2::label(caption, k).width(44. * k),
                ss2::value(reading, k),
            ]
        };
        let [r_zoom, r_drawn, r_hauls] = [
            line("SCALE", &self.slots.zoom),
            line("DRAWN", &self.slots.drawn),
            line("HAULS", &self.slots.hauls),
        ];
        let rate_tint = if colony.rate < 1. {
            ss2::AMBER
        } else {
            ss2::DIM
        };
        let telemetry = [
            row(&header).gap(8. * k),
            row(&graph).gap(0.),
            ss2::value(&self.slots.frame, k),
            ss2::value(&self.slots.ai, k),
            ss2::label(&self.slots.rate, k).color(rate_tint),
            row(&r_zoom),
            row(&r_drawn),
            row(&r_hauls),
        ];
        let telemetry = column(&telemetry)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let at = anchor(telemetry.size, l.screen, Corner::TopRight, l.margin);
        let telemetry = panel(hud, &mut self.panels, at, telemetry, px);

        // Specimen MFD: the tracked beetle's mind and energy reserve.
        let tint = selected_kind.map_or(ss2::DIM, |kind| COLORS[kind]);
        let specimen_head = [
            ss2::label("SPECIMEN", k),
            text(&self.slots.species).scale(2. * k).color(tint),
        ];
        let energy_bar = segments::<Key, 18>(
            f.selection.map_or(0., |(_, mind)| mind.energy),
            [168. * k, 4. * k],
            2. * k,
            selected_kind.map_or(ss2::OFF, |kind| COLORS[kind]),
            ss2::OFF,
        );
        let [r_act, r_energy, r_tasks, r_choice] = [
            line("ACT", &self.slots.activity),
            line("ENERGY", &self.slots.energy),
            line("TASKS", &self.slots.missions),
            line("CHOICE", &self.slots.choices),
        ];
        let specimen = [
            row(&specimen_head).gap(8. * k),
            ss2::divider(168. * k, px),
            row(&r_act),
            row(&r_energy),
            row(&energy_bar).gap(2. * k),
            row(&r_tasks),
            row(&r_choice),
        ];
        let specimen = column(&specimen)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let [x, _] = anchor(specimen.size, l.screen, Corner::TopRight, l.margin);
        panel(
            hud,
            &mut self.panels,
            [x, telemetry[1] + telemetry[3] + 6. * k],
            specimen,
            px,
        );

        // Control dock: the same commands as Space, F, Tab, RMB and R.
        let tab = |label, command| button(label, command).scale(k).padding(5. * k);
        let dock_items = [
            tab(if colony.paused { "RESUME" } else { "HOLD" }, Key::Pause)
                .color(if colony.paused { ss2::AMBER } else { ss2::INK }),
            tab(if f.opts.follow { "ORBIT" } else { "TRACK" }, Key::Follow)
                .color(lit(f.opts.follow)),
            tab("SPECIES", Key::Species),
            tab(if lure_empty { "LURE" } else { "CLEAR" }, Key::Beacon).color(lit(!lure_empty)),
            tab("RESET", Key::Reset),
            space(4. * k, 1.),
            ss2::label("H", k).padding(5. * k),
            ss2::label("HUD", k).padding(5. * k),
        ];
        let dock = row(&dock_items)
            .gap(6. * k)
            .padding(6. * k)
            .background(ss2::GLASS);
        let dock_at = anchor(dock.size, l.screen, Corner::BottomLeft, l.margin);
        self.command = self.dock.show(hud, dock_at, input, dock).or(self.command);
        ss2::bevel(hud, bounds(dock_at, dock.size), px);

        // Shortcut strip, stacked above the dock when there is no room beside it.
        let hint = |key, caption| {
            [
                chip(key, k, ss2::INK, ss2::WELL).padding(4. * k),
                ss2::label(caption, k).padding(4. * k),
            ]
        };
        let [[a0, a1], [b0, b1], [c0, c1], [d0, d1], [e0, e1]] = [
            hint("DRAG", "ORBIT"),
            hint("WHEEL", "ZOOM"),
            hint("CLICK", "TRACK"),
            hint("RMB", "LURE"),
            hint("TAB", "SPECIES"),
        ];
        let keys = [a0, a1, b0, b1, c0, c1, d0, d1, e0, e1];
        let keys = row(&keys)
            .gap(5. * k)
            .padding(5. * k)
            .background(ss2::GLASS);
        let keys_at = if dock.size[0] + keys.size[0] + 3. * l.margin <= l.screen[0] {
            Some(anchor(keys.size, l.screen, Corner::BottomRight, l.margin))
        } else {
            (keys.size[0] + 2. * l.margin <= l.screen[0])
                .then(|| [l.margin, (dock_at[1] - keys.size[1] - 6. * k).max(0.)])
        };
        if let Some(at) = keys_at {
            self.panels.show(hud, at, UiInput::default(), keys);
            ss2::bevel(hud, bounds(at, keys.size), px);
        }
        Ok(())
    }
}
