//! Atmospheric survey overlay for `examples/volumetrics.rs`,
//! built from `vela::ui` elements: a sanctuary MFD (top left), a telemetry MFD
//! with the frame-time trace (top right), a per-pass timing MFD below it and a
//! clickable control dock (bottom left). Clicks and keys share one command path.

use crate::scene::{PRESET_COUNT, PRESETS};
use std::fmt::{self, Write};
use vela::hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, segments, space, spark};
use vela::{
    diagnostics::FrameTimes,
    hud::Hud,
    input::Actions,
    lighting::PassTimings,
    ui::{Element, Point, Ui, button, column, row, text},
    winit::{event::MouseButton, keyboard::KeyCode},
};

/// Pass rows of the timing MFD.
pub const PASSES: [&str; 8] = [
    "SHDW", "PRE", "GRID", "RAYS", "FROX", "LIT", "TONE", "TOTAL",
];
/// GPU milliseconds that fill one ordinary pass meter.
pub const PASS_BUDGET_MS: f64 = 4.;
/// Frame-time budget for the trace, the GPU readout and the total meter.
pub const FRAME_BUDGET_MS: f64 = 16.7;

/// Pointer and menu actions fed from window events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

/// Volumetric commands shared by keyboard shortcuts and dock buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Preset(usize),
    /// Change the Mie droplet diameter by this many 2 µm steps.
    Droplet(i8),
    View,
    Post,
    Pause,
}

/// Overlay state: input bridge, UI focus, text slots and the latest click.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<Command>,
    pub panels: Ui<Command>,
    pub slots: [String; 14],
    pub passes: [String; 8],
    /// Latest dock click, applied by the app before the next frame advances.
    pub command: Option<Command>,
}

impl Default for Overlay {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, KeyCode::PageUp)
            .bind(Pointer::Next, KeyCode::PageDown)
            .bind(Pointer::Accept, KeyCode::Enter);
        Self {
            actions,
            feedback: Default::default(),
            dock: chrome::ui(),
            panels: chrome::ui(),
            slots: std::array::from_fn(|_| String::with_capacity(32)),
            passes: std::array::from_fn(|_| String::with_capacity(12)),
            command: None,
        }
    }
}

impl Overlay {
    /// Frame without a HUD: drop input edges and stop claiming hover.
    pub fn idle(&mut self) {
        self.actions.end_frame();
        self.dock.hover = None;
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
    pub fn new(width: u32, height: u32) -> Self {
        let k = if width >= 2200 && height >= 1200 {
            2.
        } else {
            1.
        };
        Self {
            screen: [width as f32, height as f32],
            k,
            px: k,
            margin: 14. * k,
        }
    }
}

/// Borrowed state the overlay reads each frame.
pub struct Frame<'a> {
    pub frames: &'a FrameTimes<120>,
    pub summary: vela::diagnostics::Summary,
    pub cpu_ms: f64,
    pub timings: PassTimings,
    pub preset: usize,
    pub post: &'a str,
    pub droplet_um: f32,
    pub debug_view: &'a str,
    pub paused: bool,
    /// Surface size in physical pixels; the HUD coordinate space.
    pub size: [u32; 2],
    /// Internal render target size, shown as a readout.
    pub render: [u32; 2],
    pub simd: &'a str,
    pub motion_rows: usize,
    pub fog_volumes: u32,
    /// Pre-post or dynamic-resolution feedback timing label and value.
    pub timing: (&'static str, f64),
}

/// Milliseconds or `--` when the timer has no sample yet.
pub fn millis(out: &mut String, ms: Option<f64>) -> fmt::Result {
    match ms {
        Some(ms) => write!(out, "{ms:5.2}"),
        None => out.write_str("   --"),
    }
}

impl Overlay {
    /// Lay out the whole overlay for this frame into `hud`.
    pub fn show(&mut self, hud: &mut Hud, f: &Frame<'_>) -> fmt::Result {
        let input = self.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        let l = Layout::new(f.size[0], f.size[1]);
        let Layout { k, px, .. } = l;
        let summary = f.summary;
        hud.begin(f.size[0], f.size[1]);
        self.slots.iter_mut().for_each(String::clear);
        self.passes.iter_mut().for_each(String::clear);
        let [
            preset_id,
            preset_name,
            post,
            view,
            droplet,
            fog,
            fps,
            frame,
            cpu,
            gpu,
            simd,
            motion,
            screen,
            timing,
        ] = &mut self.slots;
        let idx = f.preset.min(PRESET_COUNT - 1);
        write!(preset_id, "{} / {PRESET_COUNT}", idx + 1)?;
        let short = PRESETS[idx]
            .short_name
            .split_once(':')
            .map_or(PRESETS[idx].short_name, |(_, rest)| rest.trim_start());
        preset_name.push_str(short);
        post.push_str(f.post);
        view.push_str(f.debug_view);
        write!(droplet, "{:4.1} UM", f.droplet_um)?;
        write!(fog, "{}", f.fog_volumes)?;
        write!(fps, "{:>4.0}", summary.fps)?;
        write!(
            frame,
            "{:5.2} MS  P95 {:5.2}",
            summary.mean_ms, summary.p95_ms
        )?;
        write!(cpu, "CPU {:5.2}", f.cpu_ms)?;
        gpu.push_str("GPU ");
        millis(gpu, f.timings.total_ms())?;
        write!(simd, "SIMD {}", f.simd)?;
        write!(motion, "{} ROWS", f.motion_rows)?;
        write!(screen, "{}x{}", f.render[0], f.render[1])?;
        write!(timing, "{} {:5.2}", f.timing.0, f.timing.1)?;
        let times = [
            f.timings.shadows_ms,
            f.timings.prepass_ms,
            f.timings.light_grid_ms,
            f.timings.god_rays_ms,
            f.timings.froxel_fog_ms,
            f.timings.lighting_ms,
            f.timings.tonemap_ms,
            f.timings.total_ms(),
        ];
        for (out, ms) in self.passes.iter_mut().zip(times) {
            millis(out, ms)?;
        }

        // Sanctuary MFD: preset, post stack, Mie diameter and debug view.
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(44. * k),
                chrome::value(reading, k),
            ]
        };
        let row_preset = line("PRESET", preset_id);
        let row_post = line("POST", post);
        let row_view = line("VIEW", view);
        let row_mie = line("MIE", droplet);
        let row_fog = line("LFV", fog);
        let header = [
            text("SANCTUARY").scale(2. * k).color(chrome::LIT),
            chrome::label(if f.paused { "HOLD" } else { "LIVE" }, k).color(if f.paused {
                chrome::AMBER
            } else {
                chrome::DIM
            }),
        ];
        let droplet_bar = segments::<Command, 18>(
            (f.droplet_um - 1.5) / (50. - 1.5),
            [240. * k, 4. * k],
            2. * k,
            chrome::BLUE,
            chrome::OFF,
        );
        let survey = [
            row(&header).gap(12. * k),
            chrome::label("TEMPLE CANYON / VOLUMETRICS", k),
            chrome::divider(240. * k, px),
            row(&row_preset),
            chrome::value(preset_name, k),
            chrome::divider(240. * k, px),
            row(&row_post),
            row(&row_view),
            row(&row_mie),
            row(&droplet_bar).gap(2. * k),
            row(&row_fog),
        ];
        let survey = column(&survey)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(survey.size, l.screen, Corner::TopLeft, l.margin);
        chrome::panel(hud, &mut self.panels, at, survey, px);

        // Telemetry MFD: frame pacing, CPU/GPU and SIMD.
        let cells = spark::<Command, 120>(
            f.frames,
            Spark {
                size: [240. * k, 26. * k],
                ceiling: 2. * FRAME_BUDGET_MS as f32,
                alarm: FRAME_BUDGET_MS as f32,
                color: chrome::INK,
                hot: chrome::AMBER,
                track: chrome::WELL,
            },
        );
        let graph = bars(&cells);
        let header = [
            chrome::label("FPS", k),
            text(fps).scale(3. * k).color(chrome::LIT),
        ];
        let over = f.timings.total_ms().is_some_and(|ms| ms > FRAME_BUDGET_MS);
        let body = [
            row(&header).gap(8. * k),
            row(&graph).gap(0.),
            chrome::value(frame, k),
            chrome::value(cpu, k),
            chrome::value(gpu, k).color(if over { chrome::AMBER } else { chrome::INK }),
            chrome::value(simd, k),
            chrome::value(motion, k),
            chrome::value(timing, k),
            chrome::label(screen, k),
        ];
        let telemetry = column(&body)
            .gap(6. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(telemetry.size, l.screen, Corner::TopRight, l.margin);
        let telemetry = chrome::panel(hud, &mut self.panels, at, telemetry, px);

        // Pass MFD: GPU milliseconds per stage, then the total meter.
        let meters: [[Element<'_, Command>; 10]; 8] = std::array::from_fn(|i| {
            let ms = times[i].unwrap_or(0.);
            let budget = if i == 7 {
                FRAME_BUDGET_MS
            } else {
                PASS_BUDGET_MS
            };
            segments(
                (ms / budget) as f32,
                [80. * k, 4. * k],
                2. * k,
                if ms > budget {
                    chrome::AMBER
                } else {
                    chrome::INK
                },
                chrome::OFF,
            )
        });
        let cells: [[Element<'_, Command>; 3]; 8] = std::array::from_fn(|i| {
            [
                chrome::label(PASSES[i], k).width(40. * k),
                chrome::value(&self.passes[i], k).width(48. * k),
                row(&meters[i]).gap(2. * k),
            ]
        });
        let passes: [Element<'_, Command>; 8] =
            std::array::from_fn(|i| row(&cells[i]).gap(4. * k).height(8. * k));
        let header = [
            chrome::label("PASS", k).width(88. * k),
            chrome::label("GPU MS", k),
        ];
        let [p0, p1, p2, p3, p4, p5, p6, p7] = passes;
        let body = [row(&header).gap(4. * k), p0, p1, p2, p3, p4, p5, p6, p7];
        let root = column(&body)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let [x, _] = anchor(root.size, l.screen, Corner::TopRight, l.margin);
        chrome::panel(
            hud,
            &mut self.panels,
            [x, telemetry[1] + telemetry[3] + 6. * k],
            root,
            px,
        );

        // Control dock: presets 1–6, droplet pair, post, view and pause.
        let tab = |label, command| button(label, command).scale(k).padding(5. * k);
        let hint = |key, caption| {
            [
                chip(key, k, chrome::INK, chrome::WELL).padding(5. * k),
                chrome::label(caption, k).padding(5. * k),
            ]
        };
        let presets: [Element<'_, Command>; 6] = std::array::from_fn(|i| {
            tab(PRESET_KEYS[i], Command::Preset(i)).color(chrome::lit(i == idx))
        });
        let [b1, b2, b3, b4, b5, b6] = presets;
        let [w0, w1] = hint("WASD", "MOVE");
        let main = [
            tab(if f.paused { "RESUME" } else { "PAUSE" }, Command::Pause).color(if f.paused {
                chrome::AMBER
            } else {
                chrome::INK
            }),
            tab("POST", Command::Post).color(chrome::lit(f.post != "Off")),
            tab("VIEW", Command::View),
            space(6. * k, 1.),
            chrome::label("PRESET", k).padding(5. * k),
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            space(6. * k, 1.),
            chrome::label("MIE", k).padding(5. * k),
            tab("-", Command::Droplet(-1)),
            chrome::value(droplet, k).padding(5. * k),
            tab("+", Command::Droplet(1)),
            space(6. * k, 1.),
            w0,
            w1,
        ];
        let dock = row(&main)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(dock.size, l.screen, Corner::BottomLeft, l.margin);
        self.command = self.dock.show(hud, at, input, dock).or(self.command);
        chrome::bevel(hud, bounds(at, dock.size), px);
        self.actions.end_frame();
        Ok(())
    }
}

const PRESET_KEYS: [&str; 6] = ["1", "2", "3", "4", "5", "6"];
