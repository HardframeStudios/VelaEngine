//! System Shock 2 style tactical display for `examples/gameplay.rs`, built
//! from `vela::ui` elements: the deck automap (left), relay, pursuit and
//! system MFDs stacked along the right edge, a context prompt strip (bottom
//! left) and a clickable command dock (bottom right).
#[path = "../shared/hud_kit.rs"]
pub mod hud_kit;

use super::{Game, MAP, Message};
use anyhow::{Context, Result};
use hud_kit::{
    Corner, Spark, anchor, bars, bounds, brackets, chip, segments, spark, ss2, text_width, ticks,
};
use std::fmt::Write;
use vela::{
    diagnostics::FrameTimes,
    hud::Hud,
    prelude::Scene,
    ui::{Element, Point, Ui, UiInput, button, column, row, text},
};

/// HUD state owned by the demo: dock focus, passive panels, frame history
/// and reusable readout strings (never formatted with `format!` per frame).
pub struct Mfd {
    pub dock: Ui<Message>,
    pub panels: Ui<Message>,
    pub frames: FrameTimes<96>,
    /// link, distance, path, nodes, fps, frame time, budget.
    pub slots: [String; 7],
}

impl Default for Mfd {
    fn default() -> Self {
        Self {
            dock: ss2::ui(),
            panels: ss2::ui(),
            frames: FrameTimes::default(),
            slots: std::array::from_fn(|_| String::with_capacity(24)),
        }
    }
}

/// Everything the display reads for one frame.
pub struct Frame<'a> {
    pub game: &'a Game,
    pub scene: &'a Scene,
    pub screen: Point,
    pub show_route: bool,
    pub rebound: bool,
}

/// Physical layout derived from the screen size.
#[derive(Clone, Copy)]
pub struct Layout {
    /// Integer text scale; keeps the 8×8 bitmap font crisp on HiDPI.
    pub k: f32,
    pub margin: f32,
    /// Map origin (top left of cell 0,0) and cell side.
    pub origin: Point,
    pub side: f32,
}

/// Inner content width of the right-hand MFD column.
const COLUMN: f32 = 176.;

impl Layout {
    pub fn new([sw, sh]: Point) -> Self {
        let k = if sw >= 2000. && sh >= 1200. { 2. } else { 1. };
        let margin = 14. * k;
        let frame = 4. * k;
        let ruler = 10. * k;
        let strip = 26. * k;
        let column = (COLUMN + 18.) * k;
        let avail_w = sw - 3. * margin - column - 2. * frame;
        let avail_h = sh - 3. * margin - strip - 2. * frame - ruler;
        let side = (avail_w / MAP[0] as f32)
            .min(avail_h / MAP[1] as f32)
            .max(1.)
            .floor();
        // Centre the map in the space left of the MFD column.
        let slack = (avail_w - side * MAP[0] as f32).max(0.) * 0.5;
        Self {
            k,
            margin,
            origin: [margin + frame + slack.floor(), margin + ruler + frame],
            side,
        }
    }
}

impl Mfd {
    /// Paint the whole display; returns the dock command clicked this frame.
    pub fn draw(&mut self, hud: &mut Hud, f: &Frame, input: UiInput) -> Result<Option<Message>> {
        let l = Layout::new(f.screen);
        board(hud, f, l)?;
        self.panels(hud, f, l)?;
        Ok(self.dock(hud, f, l, input))
    }

    fn panels(&mut self, hud: &mut Hud, f: &Frame, l: Layout) -> Result<()> {
        let Layout { k, margin, .. } = l;
        let px = k;
        let w = COLUMN * k;
        let g = f.game;
        let online = g.active.iter().filter(|&&on| on).count();
        let player = g.player.body.center;
        let scout = f.scene.transform(g.npc)?.position;
        let range = (scout.x - player.x).hypot(scout.z - player.z);
        let remaining = g.route.cells.len().saturating_sub(g.route.next);
        let s = self.frames.summary();
        self.slots.iter_mut().for_each(String::clear);
        let [link, dist, path, nodes, fps, ft, budget] = &mut self.slots;
        write!(link, "{online}/{}", g.active.len())?;
        write!(dist, "{range:5.1} M")?;
        write!(path, "{remaining:>5} CELLS")?;
        write!(nodes, "{:>5} NODES", g.search.expanded)?;
        write!(fps, "{:>4.0}", s.fps)?;
        write!(ft, "{:5.2} MS", s.mean_ms)?;
        write!(budget, "P95 {:5.2}", s.p95_ms)?;
        let [link, dist, path, nodes, fps, ft, budget] = self.slots.each_ref().map(String::as_str);

        // Relay MFD: the objective, two switches feeding one link.
        let (state, tone) = if g.paused {
            ("HOLD", ss2::AMBER)
        } else {
            ("LIVE", ss2::DIM)
        };
        let head = [
            ss2::label("RELAY STN", k).width(w - text_width(state, k)),
            ss2::label(state, k).color(tone),
        ];
        let big = [
            ss2::label("LINK", k).width(48. * k),
            text(link).scale(3. * k).color(ss2::LIT),
        ];
        let link_bar = segments::<Message, 12>(
            online as f32 / g.active.len() as f32,
            [w, 4. * k],
            2. * k,
            ss2::BLUE,
            ss2::OFF,
        );
        let relay_a = relay_line("RLY-A", g.active[0], k);
        let relay_b = relay_line("RLY-B", g.active[1], k);
        let station = [
            row(&head).gap(0.),
            ss2::divider(w, px),
            row(&big).gap(0.),
            row(&link_bar).gap(2. * k),
            row(&relay_a).gap(0.),
            row(&relay_b).gap(0.),
        ];
        let station = mfd(&station, k);

        // Pursuit MFD: the scout hunting the operator via A*.
        let alert = range < 3.;
        let threat =
            segments::<Message, 12>(1. - range / 12., [w, 4. * k], 2. * k, ss2::RED, ss2::OFF);
        let head = [
            ss2::label("SCOUT", k).width(w - text_width("CLOSE", k)),
            ss2::label(if alert { "CLOSE" } else { "TRACK" }, k).color(if alert {
                ss2::AMBER
            } else {
                ss2::DIM
            }),
        ];
        let rows = [
            line("DIST", dist, k),
            line("PATH", path, k),
            line("A*", nodes, k),
        ];
        let [r0, r1, r2] = &rows;
        let pursuit = [
            row(&head).gap(0.),
            ss2::divider(w, px),
            row(r0).gap(0.),
            row(&threat).gap(2. * k),
            row(r1).gap(0.),
            row(r2).gap(0.),
        ];
        let pursuit = mfd(&pursuit, k);

        // System MFD: frame pacing.
        let cells = spark::<Message, 96>(
            &self.frames,
            Spark {
                size: [w, 22. * k],
                ceiling: 33.3,
                alarm: 16.7,
                color: ss2::INK,
                hot: ss2::AMBER,
                track: ss2::WELL,
            },
        );
        let graph = bars(&cells);
        let head = [
            ss2::label("FPS", k).width(48. * k),
            ss2::value(fps, k),
            ss2::label(ft, k),
        ];
        let system = [
            row(&head).gap(8. * k),
            row(&graph).gap(0.),
            ss2::label(budget, k),
        ];
        let system = mfd(&system, k);

        let mut y = margin;
        for panel in [station, pursuit, system] {
            let at = [f.screen[0] - panel.size[0] - margin, y];
            self.panels.show(hud, at, UiInput::default(), panel);
            ss2::bevel(hud, bounds(at, panel.size), px);
            y += panel.size[1] + 8. * k;
        }

        // Context strip: what the keys do right now.
        let key = if f.rebound { "F" } else { "E" };
        let near = g.sensor.focus.is_some();
        let prompt = [
            cap("HOLD", k).color(ss2::AMBER),
            chip("WASD", k, ss2::INK, ss2::WELL),
            cap("MOVE", k),
            if near {
                chip(key, k, ss2::WELL, ss2::LIT)
            } else {
                chip(key, k, ss2::INK, ss2::WELL)
            },
            cap(if near { "TOGGLE RELAY" } else { "USE" }, k).color(if near {
                ss2::LIT
            } else {
                ss2::DIM
            }),
            chip("ARROWS", k, ss2::INK, ss2::WELL),
            cap("MENU", k),
            chip("ESC", k, ss2::INK, ss2::WELL),
            cap("EXIT", k),
        ];
        let prompt = row(&prompt[usize::from(!g.paused)..])
            .gap(6. * k)
            .padding(6. * k)
            .background(ss2::GLASS);
        let at = anchor(prompt.size, f.screen, Corner::BottomLeft, margin);
        self.panels.show(hud, at, UiInput::default(), prompt);
        ss2::bevel(hud, bounds(at, prompt.size), px);
        Ok(())
    }

    fn dock(&mut self, hud: &mut Hud, f: &Frame, l: Layout, input: UiInput) -> Option<Message> {
        let k = l.k;
        let g = f.game;
        let pause = [
            chip("P", k, ss2::INK, ss2::WELL).padding(5. * k),
            tab(if g.paused { "RESUME" } else { "PAUSE" }, Message::Pause, k),
            state(if g.paused { "HOLD" } else { "LIVE" }, g.paused, k),
        ];
        let trail = [
            chip("T", k, ss2::INK, ss2::WELL).padding(5. * k),
            tab("TRAIL", Message::Route, k),
            state(if f.show_route { "ON" } else { "OFF" }, false, k),
        ];
        let remap = [
            chip("B", k, ss2::INK, ss2::WELL).padding(5. * k),
            tab("REMAP", Message::Rebind, k),
            state(if f.rebound { "KEY F" } else { "KEY E" }, false, k),
        ];
        let rows = [
            row(&pause).gap(6. * k),
            row(&trail).gap(6. * k),
            row(&remap).gap(6. * k),
        ];
        let dock = column(&rows)
            .gap(4. * k)
            .padding(6. * k)
            .background(ss2::GLASS);
        let at = anchor(dock.size, f.screen, Corner::BottomRight, l.margin);
        let message = self.dock.show(hud, at, input, dock);
        ss2::bevel(hud, bounds(at, dock.size), k);
        message
    }
}

/// Deck automap: floor cells, wall mass, the scout's route, relays and the
/// operator, framed like an SS2 map MFD with a ruler along the top.
pub fn board(hud: &mut Hud, f: &Frame, l: Layout) -> Result<()> {
    let Layout {
        k, origin, side, ..
    } = l;
    let [ox, oy] = origin;
    let [cols, rows] = MAP.map(|n| n as f32);
    let frame = [
        ox - 4. * k,
        oy - 4. * k,
        cols * side + 8. * k,
        rows * side + 8. * k,
    ];
    hud.rect(frame, ss2::GLASS);
    ticks(
        hud,
        [ox + side * 0.5, frame[1] - 8. * k],
        MAP[0] as usize,
        side,
        [k, 5. * k],
        ss2::DIM,
    );
    let square = |[x, y]: Point, s: f32| {
        [
            ox + (x - s * 0.5) * side,
            oy + (y - s * 0.5) * side,
            s * side,
            s * side,
        ]
    };
    let g = f.game;
    let wall = hud_kit::alpha(ss2::EDGE, 44);
    let width = MAP[0] as usize;
    for (i, &cost) in g.grid.costs.iter().enumerate() {
        let cell = [(i % width) as f32 + 0.5, (i / width) as f32 + 0.5];
        if cost == 0 {
            hud.rect(square(cell, 1.), wall);
        } else {
            hud.rect(square(cell, 0.92), ss2::OFF);
        }
    }
    if f.show_route {
        for &[x, y] in g.route.cells.iter().skip(g.route.next) {
            hud.rect(square([x as f32 + 0.5, y as f32 + 0.5], 0.14), ss2::RED);
        }
    }
    for (&id, &on) in g.relays.iter().zip(&g.active) {
        let p = f.scene.world_matrix(id).context("relay")?.translation;
        let at = [p.x, p.z];
        hud.rect(square(at, 0.7), if on { ss2::INK } else { ss2::AMBER });
        hud.rect(square(at, 0.42), ss2::WELL);
        if on {
            hud.rect(square(at, 0.16), ss2::LIT);
        }
        if g.sensor.focus == Some(id) {
            brackets(hud, square(at, 1.1), side * 0.3, k, ss2::LIT);
        }
    }
    let p = f.scene.transform(g.npc)?.position;
    hud.rect(
        square([p.x, p.z], if g.pulse { 0.56 } else { 0.44 }),
        ss2::RED,
    );
    let p = g.player.body.center;
    hud.rect(square([p.x, p.z], 0.5), ss2::LIT);
    brackets(hud, square([p.x, p.z], 0.95), side * 0.25, k, ss2::INK);
    ss2::bevel(hud, frame, k);
    Ok(())
}

fn mfd<'a>(body: &'a [Element<'a, Message>], k: f32) -> Element<'a, Message> {
    column(body)
        .gap(5. * k)
        .padding(9. * k)
        .background(ss2::GLASS)
}

fn line<'a>(caption: &'a str, reading: &'a str, k: f32) -> [Element<'a, Message>; 2] {
    [
        ss2::label(caption, k).width(48. * k),
        ss2::value(reading, k),
    ]
}

fn relay_line(caption: &str, on: bool, k: f32) -> [Element<'_, Message>; 2] {
    [
        ss2::label(caption, k).width(48. * k),
        if on {
            ss2::value("ONLINE", k)
        } else {
            ss2::label("OFFLINE", k).color(ss2::AMBER)
        },
    ]
}

/// Hint label padded to sit level with a key chip.
fn cap(caption: &str, k: f32) -> Element<'_, Message> {
    ss2::label(caption, k).padding(3. * k)
}

fn tab(label: &'static str, message: Message, k: f32) -> Element<'static, Message> {
    button(label, message)
        .scale(k)
        .padding(5. * k)
        .width(66. * k)
}

fn state(reading: &'static str, warn: bool, k: f32) -> Element<'static, Message> {
    ss2::label(reading, k)
        .color(if warn { ss2::AMBER } else { ss2::INK })
        .padding(5. * k)
        .width(50. * k)
}
