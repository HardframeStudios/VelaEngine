//! System Shock 2 style EVA suit overlay for `examples/animation/live.rs`,
//! built from `vela::ui` elements: a suit MFD (top left), a telemetry MFD with
//! the frame-time trace (top right), a clickable control dock (bottom left)
//! and a shortcut strip (bottom right). Dock tabs emit the same `KeyCode` the
//! keyboard sends, so clicks and keys share `Chamber::key`.
use super::{
    Chamber,
    hud_kit::{Corner, Spark, anchor, bars, bounds, chip, segments, space, spark, ss2},
    orbit_input,
};
use std::fmt::{self, Write};
use vela::{
    input::Actions,
    ui::{Rect, Ui, UiInput, button, column, row, text},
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
    pub actions: Actions<Pointer>,
    pub dock: Ui<KeyCode>,
    pub panels: Ui<KeyCode>,
    pub slots: [String; 12],
    /// Dock click waiting to be applied through `Chamber::key`.
    pub command: Option<KeyCode>,
    /// The pointer rests on a dock tab; presses there do not turn the camera.
    pub hover: bool,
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
            dock: ss2::ui(),
            panels: ss2::ui(),
            slots: std::array::from_fn(|_| String::with_capacity(40)),
            command: None,
            hover: false,
        }
    }
}

/// Window input: feeds the UI bridge, then the shared orbit controller unless
/// the press landed on a dock tab.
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
        let on_dock = demo.opts.hud && demo.overlay.hover;
        if on_dock
            && let WindowEvent::MouseInput { state, .. } = event
            && state.is_pressed()
        {
            return Ok(());
        }
        self.orbit.handle(demo, events, event, height)
    }
}

/// Lit ink for an engaged toggle, dim for a disengaged one.
fn lamp(on: bool) -> [u8; 4] {
    if on { ss2::LIT } else { ss2::DIM }
}

/// Paint a passive panel and frame it with the SS2 bevel.
pub fn panel(
    hud: &mut vela::hud::Hud,
    ui: &mut Ui<KeyCode>,
    at: [f32; 2],
    root: vela::ui::Element<'_, KeyCode>,
    px: f32,
) -> Rect {
    ui.show(hud, at, UiInput::default(), root);
    let rect = bounds(at, root.size);
    ss2::bevel(hud, rect, px);
    rect
}

impl Chamber {
    /// Lay out the overlay into the HUD batch; always closes the input frame.
    pub fn update_hud(&mut self, [width, height]: [u32; 2], fps: f64) -> fmt::Result {
        let o = &mut self.overlay;
        let input = o.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        if !self.opts.hud {
            o.hover = false;
            o.actions.end_frame();
            return Ok(());
        }
        // Integer text scales keep the 8×8 bitmap font crisp on HiDPI.
        let k = (height as f32 / 720.).clamp(1., 3.).floor();
        let px = k;
        let margin = 14. * k;
        let screen = [width as f32, height as f32];
        let summary = self.timing.summary();
        let paused = self.inspector.paused;
        let intent = self.intent;
        let feet = self.runner.controller.feet();
        let clip = self.runner.graph.mixer.clip.name.as_str();
        let speed = self.runner.speed;
        let distance = self.runner.distance;
        let parts = self.runner.parts.len();
        let particles = self.renderer.dust_emitters[0].count + self.renderer.dust_emitters[1].count;
        let tick = self.tick;
        let hud = &mut self.renderer.hud;
        hud.begin(width, height);
        o.slots.iter_mut().for_each(String::clear);
        let [
            mode,
            clip_slot,
            speed_slot,
            dist,
            alt,
            fps_slot,
            frame,
            dust,
            parts_slot,
            tick_slot,
            grav,
            _extra,
        ] = &mut o.slots;
        mode.push_str(if paused {
            "PAUSED"
        } else if intent.is_some() {
            "MANUAL"
        } else {
            "AUTO"
        });
        for ch in clip.chars() {
            clip_slot.push(ch.to_ascii_uppercase());
        }
        write!(speed_slot, "{speed:4.1} M/S")?;
        write!(dist, "{distance:05.1} M")?;
        write!(alt, "{:.2} M", feet.y.max(0.))?;
        write!(fps_slot, "{fps:>4.0}")?;
        write!(
            frame,
            "{:5.2} MS  P95 {:5.2}",
            summary.mean_ms, summary.p95_ms
        )?;
        write!(dust, "{particles} DUST")?;
        write!(parts_slot, "{parts} PARTS")?;
        write!(tick_slot, "T {:06}", tick % 1_000_000)?;
        grav.push_str("1.62 M/S2");

        // Suit MFD: gait state, speed, distance, altitude and gravity.
        let line = |caption, reading| {
            [
                ss2::label(caption, k).width(44. * k),
                ss2::value(reading, k),
            ]
        };
        let rows = [
            line("GAIT", clip_slot),
            line("SPEED", speed_slot),
            line("DIST", dist),
            line("ALT", alt),
            line("GRAV", grav),
        ];
        let [r0, r1, r2, r3, r4] = &rows;
        let speed_bar =
            segments::<KeyCode, 18>(speed / 4.5, [200. * k, 4. * k], 2. * k, ss2::INK, ss2::OFF);
        let header = [
            text("LUNA").scale(2. * k).color(ss2::LIT),
            ss2::label(mode, k).color(if paused { ss2::AMBER } else { ss2::DIM }),
        ];
        let suit = [
            row(&header).gap(12. * k),
            ss2::label("MARE IMBRIUM / EVA", k),
            ss2::divider(200. * k, px),
            row(r0),
            row(r1),
            row(&speed_bar).gap(2. * k),
            row(r2),
            row(r3),
            row(r4),
        ];
        let suit = column(&suit)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let at = anchor(suit.size, screen, Corner::TopLeft, margin);
        panel(hud, &mut o.panels, at, suit, px);

        // Telemetry MFD: frame pacing and dust particle count.
        let cells = spark::<KeyCode, 90>(
            &self.timing,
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
            text(fps_slot).scale(3. * k).color(ss2::LIT),
        ];
        let telemetry = [
            row(&header).gap(8. * k),
            row(&graph).gap(0.),
            ss2::value(frame, k),
            ss2::value(dust, k),
            ss2::label(parts_slot, k),
            ss2::label(tick_slot, k),
        ];
        let telemetry = column(&telemetry)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let at = anchor(telemetry.size, screen, Corner::TopRight, margin);
        panel(hud, &mut o.panels, at, telemetry, px);

        // Dock: gait presets, jump, auto cycle and pause.
        let tab = |label, code, ink| button(label, code).scale(k).padding(5. * k).color(ink);
        let idle = intent == Some(0.);
        let walk = intent == Some(1.44);
        let run = intent == Some(4.5);
        let dock_items = [
            tab("IDLE", KeyCode::Digit1, lamp(idle)),
            tab("WALK", KeyCode::Digit2, lamp(walk)),
            tab("RUN", KeyCode::Digit3, lamp(run)),
            space(4. * k, 1.),
            tab("JUMP", KeyCode::Space, ss2::INK),
            tab("AUTO", KeyCode::KeyA, lamp(intent.is_none())),
            tab(
                if paused { "RESUME" } else { "PAUSE" },
                KeyCode::KeyP,
                if paused { ss2::AMBER } else { ss2::INK },
            ),
        ];
        let dock = row(&dock_items)
            .gap(6. * k)
            .padding(6. * k)
            .background(ss2::GLASS);
        let at = anchor(dock.size, screen, Corner::BottomLeft, margin);
        o.command = o.dock.show(hud, at, input, dock).or(o.command);
        o.hover = o.dock.hover.is_some();
        ss2::bevel(hud, bounds(at, dock.size), px);

        // Shortcut strip, beside the dock when there is room.
        let hint = |key, caption| {
            [
                chip(key, k, ss2::INK, ss2::WELL).padding(4. * k),
                ss2::label(caption, k).padding(4. * k),
            ]
        };
        let [[a0, a1], [b0, b1], [c0, c1], [d0, d1], [e0, e1]] = [
            hint("DRAG", "ORBIT"),
            hint("WHEEL", "ZOOM"),
            hint("1-3", "GAIT"),
            hint("SPACE", "JUMP"),
            hint("H", "HUD"),
        ];
        let keys = [a0, a1, b0, b1, c0, c1, d0, d1, e0, e1];
        let keys = row(&keys)
            .gap(5. * k)
            .padding(5. * k)
            .background(ss2::GLASS);
        let keys_at = if dock.size[0] + keys.size[0] + 3. * margin <= screen[0] {
            Some(anchor(keys.size, screen, Corner::BottomRight, margin))
        } else {
            (keys.size[0] + 2. * margin <= screen[0])
                .then(|| [margin, (at[1] - keys.size[1] - 6. * k).max(0.)])
        };
        if let Some(at) = keys_at {
            o.panels.show(hud, at, UiInput::default(), keys);
            ss2::bevel(hud, bounds(at, keys.size), px);
        }
        o.actions.end_frame();
        Ok(())
    }
}
