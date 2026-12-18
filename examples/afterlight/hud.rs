//! Instrument overlay for the Afterlight bubble chamber,
//! built from `vela::ui` elements: a chamber MFD with field, pulse and track
//! gauges (top left), a telemetry MFD with the frame-time trace (top right),
//! a film/shot dock (bottom left), a shortcut strip (bottom right) and a split
//! seam when the linear comparison is on. Dock tabs emit the same `KeyCode`
//! the keyboard sends, so clicks and keys share `Chamber::key`.
use super::{Chamber, Look, orbit_input, renderer};
use std::fmt::Write;
use vela::{
    hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, fill, segments, space, spark},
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
    pub slots: [String; 6],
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

/// Window input for `window.rs`: feeds the UI bridge, then the shared orbit
/// controller unless the press landed on a dock tab.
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

/// Film tabs in key order: label, key, look.
const FILMS: [(&str, KeyCode, Look); 5] = [
    ("RAW", KeyCode::Digit0, Look::Raw),
    ("SPEC", KeyCode::Digit1, Look::Spectral),
    ("GLASS", KeyCode::Digit2, Look::Glass),
    ("BATH", KeyCode::Digit3, Look::Bath),
    ("NEG", KeyCode::Digit4, Look::Negative),
];

impl Chamber {
    /// Lay out the overlay into the HUD batch; always closes the input frame.
    pub fn update_hud(
        &mut self,
        [width, height]: [u32; 2],
        summary: vela::diagnostics::Summary,
        time: f32,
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
        let paused = self.inspector.paused;
        let opts = &self.opts;
        let post = &self.renderer.post.settings;
        let hud = &mut self.renderer.hud;
        hud.begin(width, height);

        // Chamber MFD: field, beam pulse, track load and film legend.
        let [field, pulse, tracks, rate, frame, _] = &mut o.slots;
        let age = time % 8.;
        let energy = renderer::pulse(age);
        write!(field, "{:>6.2} T", opts.field)?;
        write!(pulse, "T+{age:05.2} S")?;
        write!(tracks, "{:>6}", opts.tracks)?;
        let gauge = |value: f32, on| {
            segments::<KeyCode, 16>(value, [160. * k, 4. * k], 2. * k, on, chrome::OFF)
        };
        let field_bar = gauge(opts.field / 5., chrome::BLUE);
        // The pulse peaks near 5.5 at the collision and decays to 0.12.
        let pulse_bar = gauge(energy / 5.5, chrome::RED);
        let track_bar = gauge(opts.tracks as f32 / 4096., chrome::INK);
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(48. * k),
                chrome::value(reading, k),
            ]
        };
        let [r0, r1, r2] = [
            line("FIELD", field),
            line("PULSE", pulse),
            line("TRACK", tracks),
        ];
        let swatch = [6. * k, 8. * k];
        let legend = [
            chrome::label("FILM", k).width(48. * k),
            chrome::value(opts.look.label(), k),
        ];
        let charge = [
            chrome::label("CHG", k).width(48. * k),
            fill(swatch[0], swatch[1], chrome::RED),
            chrome::label("POS", k),
            space(4. * k, 1.),
            fill(swatch[0], swatch[1], chrome::BLUE),
            chrome::label("NEG", k),
        ];
        let status = if paused {
            "HOLD"
        } else if opts.tour {
            "TOUR"
        } else {
            "LIVE"
        };
        let head = [
            text("CHAMBER").scale(2. * k).color(chrome::LIT),
            chrome::label(status, k).color(if paused { chrome::AMBER } else { chrome::DIM }),
        ];
        let chamber = [
            row(&head).gap(12. * k),
            chrome::label("MAGNETIC BUBBLE / H2", k),
            chrome::divider(160. * k, px),
            row(&r0),
            row(&field_bar).gap(2. * k),
            row(&r1),
            row(&pulse_bar).gap(2. * k),
            row(&r2),
            row(&track_bar).gap(2. * k),
            chrome::divider(160. * k, px),
            row(&legend),
            row(&charge).gap(4. * k),
        ];
        let chamber = column(&chamber)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(chamber.size, screen, Corner::TopLeft, margin);
        o.panels.show(hud, at, UiInput::default(), chamber);
        chrome::bevel(hud, bounds(at, chamber.size), px);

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

        // Dock: films 0-4 and A, then shot and post toggles.
        let tab = |label, code, ink| button(label, code).scale(k).padding(5. * k).color(ink);
        let [f0, f1, f2, f3, f4] =
            FILMS.map(|(label, code, look)| tab(label, code, chrome::lit(opts.look == look)));
        let dock = [
            chrome::label("FILM", k),
            f0,
            f1,
            f2,
            f3,
            f4,
            tab("TOUR", KeyCode::KeyA, chrome::lit(opts.tour)),
            space(6. * k, 1.),
            tab("FIRE", KeyCode::Enter, chrome::INK),
            tab(
                if paused { "RESUME" } else { "HOLD" },
                KeyCode::Space,
                if paused { chrome::AMBER } else { chrome::INK },
            ),
            tab("SPLIT", KeyCode::Tab, chrome::lit(opts.split)),
            tab("FLYBY", KeyCode::KeyR, chrome::lit(self.guided)),
            space(6. * k, 1.),
            tab(
                "BLOOM",
                KeyCode::KeyB,
                chrome::lit(post.bloom.strength > 0.),
            ),
            tab(
                "SHUTR",
                KeyCode::KeyM,
                chrome::lit(post.temporal.shutter_degrees > 0.),
            ),
            tab(
                "TAA",
                KeyCode::KeyT,
                chrome::lit(post.temporal.feedback > 0.),
            ),
        ];
        let dock = row(&dock)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(dock.size, screen, Corner::BottomLeft, margin);
        o.command = o.dock.show(hud, at, input, dock).or(o.command);
        chrome::bevel(hud, bounds(at, dock.size), px);

        // Shortcut strip.
        let hint = |key, caption| {
            [
                chip(key, k, chrome::INK, chrome::WELL),
                chrome::label(caption, k).padding(3. * k),
            ]
        };
        let [[a0, a1], [b0, b1], [c0, c1], [d0, d1], [e0, e1], [g0, g1]] = [
            hint("DRAG", "TURN"),
            hint("RDRAG", "ROLL"),
            hint("WHEEL", "ZOOM"),
            hint("UP/DN", "FIELD"),
            hint("+/-", "TRACK"),
            hint("H", "HUD"),
        ];
        let keys = [a0, a1, b0, b1, c0, c1, d0, d1, e0, e1, g0, g1];
        let keys = row(&keys)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        // Beside the dock when there is room, stacked above it otherwise.
        let keys_at = if dock.size[0] + keys.size[0] + 3. * margin <= screen[0] {
            Some(anchor(keys.size, screen, Corner::BottomRight, margin))
        } else {
            (keys.size[0] + 2. * margin <= screen[0])
                .then(|| [margin, (at[1] - keys.size[1] - 6. * k).max(0.)])
        };
        if let Some(at) = keys_at {
            o.panels.show(hud, at, UiInput::default(), keys);
            chrome::bevel(hud, bounds(at, keys.size), px);
        }

        // Split seam: linear radiance on the left, the graded film on the right.
        if opts.split {
            let mid = (screen[0] * 0.5).floor();
            hud.rect([mid, 0., px, screen[1]], chrome::EDGE);
            let left = chip("LINEAR", k, chrome::INK, chrome::GLASS);
            let right = chip(opts.look.label(), k, chrome::LIT, chrome::GLASS);
            let y = margin;
            let gap = 6. * k;
            let left_at = [mid - gap - left.size[0], y];
            o.panels.show(hud, left_at, UiInput::default(), left);
            chrome::bevel(hud, bounds(left_at, left.size), px);
            let right_at = [mid + px + gap, y];
            o.panels.show(hud, right_at, UiInput::default(), right);
            chrome::bevel(hud, bounds(right_at, right.size), px);
        }
        o.actions.end_frame();
        o.slots.iter_mut().for_each(String::clear);
        Ok(())
    }
}
