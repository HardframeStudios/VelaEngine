//! Instrument overlay for the spectral orrery, built from
//! `vela::ui` elements: an observatory catalog MFD (top left), a telemetry MFD
//! with the frame-time trace (top right), a clickable bench dock (bottom left)
//! and a shortcut strip (bottom right). Dock tabs emit the same `KeyCode` the
//! keyboard sends, so clicks and keys share `Chamber::key`.
use super::{Chamber, horizon, orbit_input};
use std::fmt::Write;
use vela::{
    hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, segments, space, spark},
    input::Actions,
    ui::{Ui, UiInput, button, column, row, text},
    winit::{
        event::{MouseButton, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::KeyCode,
    },
};

/// Pointer and menu actions fed from window events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

/// Overlay state owned by the demo: input bridge, UI focus and text slots.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<KeyCode>,
    pub panels: Ui<KeyCode>,
    /// Reused readout strings, formatted in place every frame.
    pub slots: [String; 8],
    /// Dock click waiting to be applied through `Chamber::key`.
    pub command: Option<KeyCode>,
}

impl Default for Overlay {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, KeyCode::PageUp)
            .bind(Pointer::Next, KeyCode::PageDown);
        Self {
            actions,
            feedback: Default::default(),
            dock: chrome::ui(),
            panels: chrome::ui(),
            slots: std::array::from_fn(|_| String::with_capacity(48)),
            command: None,
        }
    }
}

/// Window input for `afterlight/window.rs`: feeds the UI bridge, then the
/// shared orbit controller unless the press landed on a dock tab.
#[derive(Default)]
pub struct Input {
    pub orbit: orbit_input::Input,
}

impl Input {
    pub fn handle(
        &mut self,
        demo: &mut Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        height: u32,
    ) -> anyhow::Result<()> {
        demo.overlay.actions.window_event(&event);
        if let WindowEvent::MouseInput { state, .. } = event
            && state.is_pressed()
            && demo.opts.hud
            && let Some(p) = demo.overlay.actions.cursor
            && vela::ui::hit_test(&demo.overlay.dock.buttons, p.to_array()).is_some()
        {
            return Ok(());
        }
        self.orbit.handle(demo, events, event, height)
    }
}

impl Chamber {
    /// Lay out the overlay into the HUD batch; always closes the input frame.
    pub fn update_hud(
        &mut self,
        width: u32,
        height: u32,
        summary: vela::diagnostics::Summary,
    ) -> std::fmt::Result {
        let o = &mut self.overlay;
        let input = o.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        if !self.opts.hud {
            o.dock.buttons.clear();
            o.dock.capture = None;
            o.actions.end_frame();
            return Ok(());
        }
        // Integer text scales keep the 8×8 bitmap font crisp on HiDPI.
        let k = (height as f32 / 720.).clamp(1., 3.).floor();
        let px = k;
        let margin = 14. * k;
        let screen = [width as f32, height as f32];
        let r = &mut self.renderer;
        let optics = &r.pipe.optics;
        let paused = self.inspector.paused;
        let hud = &mut r.hud;
        hud.begin(width, height);

        // Catalog MFD: lenses, photon flux, plasma, Hawking detector.
        let [lens, phot, knot, hawk, time, rate, frame, _] = &mut o.slots;
        let lenses = optics.lenses.len();
        let visible = optics.visible.len();
        let photons = optics.photons.len();
        write!(lens, "{visible:>5} / {lenses}")?;
        write!(phot, "{photons:>5}")?;
        write!(knot, "{:>5}", horizon::DUST)?;
        if r.horizon.hawking {
            write!(hawk, "{:.2E} K", horizon::HAWKING_K)?;
        } else {
            hawk.push_str("  OFF");
        }
        write!(time, "{:>7.2} S", self.clock.elapsed.as_secs_f32())?;
        let lens_bar = segments::<KeyCode, 16>(
            visible as f32 / lenses.max(1) as f32,
            [160. * k, 4. * k],
            2. * k,
            chrome::INK,
            chrome::OFF,
        );
        // Aperture fill: traced photons over the samples reserved for them.
        let flux_bar = segments::<KeyCode, 16>(
            photons as f32 / optics.photons.capacity().max(1) as f32,
            [160. * k, 4. * k],
            2. * k,
            chrome::BLUE,
            chrome::OFF,
        );
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(48. * k),
                chrome::value(reading, k),
            ]
        };
        let [hawk_caption, hawk_value] = line("HAWK", hawk);
        let rows = [
            line("LENS", lens),
            line("PHOT", phot),
            line("KNOTS", knot),
            [
                hawk_caption,
                hawk_value.color(if r.horizon.hawking {
                    chrome::INK
                } else {
                    chrome::DIM
                }),
            ],
            line("EPOCH", time),
        ];
        let [r0, r1, r2, r3, r4] = &rows;
        let head = [
            text("HORIZON").scale(2. * k).color(chrome::LIT),
            chrome::label(if paused { "HOLD" } else { "LIVE" }, k).color(if paused {
                chrome::AMBER
            } else {
                chrome::DIM
            }),
        ];
        let catalog = [
            row(&head).gap(12. * k),
            chrome::label("BINARY SCHWARZSCHILD", k),
            chrome::divider(160. * k, px),
            row(r0),
            row(&lens_bar).gap(2. * k),
            row(r1),
            row(&flux_bar).gap(2. * k),
            row(r2),
            row(r3),
            row(r4),
        ];
        let catalog = column(&catalog)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(catalog.size, screen, Corner::TopLeft, margin);
        o.panels.show(hud, at, UiInput::default(), catalog);
        chrome::bevel(hud, bounds(at, catalog.size), px);

        // Telemetry MFD.
        write!(rate, "{:>4.0}", summary.fps)?;
        write!(
            frame,
            "{:>5.2} MS  P95 {:>5.2}",
            summary.mean_ms, summary.p95_ms
        )?;
        let cells = spark::<KeyCode, 90>(
            &self.timing,
            Spark {
                size: [180. * k, 24. * k],
                ceiling: 33.3,
                alarm: 16.7,
                color: chrome::INK,
                hot: chrome::AMBER,
                track: chrome::WELL,
            },
        );
        let graph = bars(&cells);
        let head = [
            chrome::label("FPS", k),
            text(rate).scale(3. * k).color(chrome::LIT),
            chrome::label(if optics.enabled { "OPTICS" } else { "BASE" }, k),
        ];
        let telemetry = [
            row(&head).gap(8. * k),
            row(&graph).gap(0.),
            chrome::value(frame, k),
        ];
        let telemetry = column(&telemetry)
            .gap(6. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(telemetry.size, screen, Corner::TopRight, margin);
        o.panels.show(hud, at, UiInput::default(), telemetry);
        chrome::bevel(hud, bounds(at, telemetry.size), px);

        // Bench dock: the same codes as Space, B, Tab, P and R.
        let tab = |label, code, on| {
            button(label, code)
                .scale(k)
                .padding(5. * k)
                .color(chrome::lit(on))
        };
        let dock = [
            button(if paused { "RESUME" } else { "PAUSE" }, KeyCode::Space)
                .scale(k)
                .padding(5. * k)
                .color(if paused { chrome::AMBER } else { chrome::INK }),
            space(4. * k, 1.),
            tab("BENCH", KeyCode::KeyB, !self.opts.sky_only),
            tab("GLASS", KeyCode::Tab, optics.enabled),
            tab("CAUST", KeyCode::KeyP, optics.receiver.is_some()),
            tab("HAWK", KeyCode::KeyR, r.horizon.hawking),
        ];
        let dock = row(&dock)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(dock.size, screen, Corner::BottomLeft, margin);
        o.command = o.dock.show(hud, at, input, dock).or(o.command);
        chrome::bevel(hud, bounds(at, dock.size), px);

        // Shortcut strip, dropped when it would collide with the dock.
        let hint = |key, caption| {
            [
                chip(key, k, chrome::INK, chrome::WELL),
                chrome::label(caption, k).padding(3. * k),
            ]
        };
        let [[a0, a1], [b0, b1], [c0, c1], [d0, d1]] = [
            hint("DRAG", "ORBIT"),
            hint("WHEEL", "ZOOM"),
            hint("L/R", "TURN"),
            hint("H", "HUD"),
        ];
        let keys = [a0, a1, b0, b1, c0, c1, d0, d1];
        let keys = row(&keys)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        if dock.size[0] + keys.size[0] + 3. * margin <= screen[0] {
            let at = anchor(keys.size, screen, Corner::BottomRight, margin);
            o.panels.show(hud, at, UiInput::default(), keys);
            chrome::bevel(hud, bounds(at, keys.size), px);
        }
        o.actions.end_frame();
        o.slots.iter_mut().for_each(String::clear);
        Ok(())
    }
}
