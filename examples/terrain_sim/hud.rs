//! Terrain survey overlay for `examples/terrain.rs`, built
//! from `vela::ui` elements: a survey MFD (top left), a telemetry MFD with the
//! frame-time trace (top right), a per-pass timing MFD below it and a clickable
//! control dock (bottom left). Dock clicks and keys share one command path.

use super::TerrainDemo;
use std::fmt::{self, Write};
use vela::hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, segments, space, spark};
use vela::{
    input::Actions,
    lighting::{OcclusionStats, PassTimings},
    ui::{Element, Point, Ui, button, column, row, text},
    view::ViewStats,
    winit::{event::MouseButton, keyboard::KeyCode},
};

/// Pass rows of the timing MFD.
pub const PASSES: [&str; 8] = ["SHDW", "PRE", "PYR", "OCC", "LATE", "LIT", "TONE", "TOTAL"];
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

/// Terrain commands shared by keyboard shortcuts and dock buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Pause,
    Clusters,
    Occlusion,
    Vsync,
}

/// Overlay state owned by the demo: input bridge, UI focus and text slots.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<Command>,
    pub panels: Ui<Command>,
    pub slots: [String; 13],
    pub passes: [String; 8],
    /// Latest dock click, applied by the window through the key path.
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

/// Borrowed frame statistics the overlay reads each frame.
#[derive(Clone, Copy, Debug)]
pub struct Readout {
    pub summary: vela::diagnostics::Summary,
    pub stats: ViewStats,
    pub timings: PassTimings,
    pub occlusion: OcclusionStats,
    pub dag_groups: u32,
    pub dag_levels: u32,
    pub resident_groups: u32,
    /// Triangles in the whole terrain mesh.
    pub triangles: usize,
    /// Cluster index ranges of the current view.
    pub ranges: usize,
    pub cpu_ms: f64,
}

/// Append `label` in uppercase without allocating.
pub fn upper(out: &mut String, label: &str) {
    out.extend(label.chars().map(|c| c.to_ascii_uppercase()));
}

/// Compact count: `950`, `24.3K`, `4.61M`.
pub fn count(out: &mut String, n: u64) -> fmt::Result {
    match n {
        0..1_000 => write!(out, "{n}"),
        1_000..1_000_000 => write!(out, "{:.1}K", n as f64 / 1e3),
        _ => write!(out, "{:.2}M", n as f64 / 1e6),
    }
}

/// Milliseconds or `--` when the timer has no sample yet.
pub fn millis(out: &mut String, ms: Option<f64>) -> fmt::Result {
    match ms {
        Some(ms) => write!(out, "{ms:5.2}"),
        None => out.write_str("   --"),
    }
}

impl TerrainDemo {
    /// Lay out the whole overlay for this frame.
    pub fn build_hud(&mut self, width: u32, height: u32, r: Readout) -> fmt::Result {
        let l = Layout::new(width, height);
        let Layout { k, px, .. } = l;
        let summary = r.summary;
        let paused = self.paused;
        let clustered = self.clustered;
        let hiz = self.pipeline.renderer.occlusion.is_some();
        let vsync = self.opts.vsync;
        let simd = vela::simd::level().name();
        self.hud.begin(width, height);
        let o = &mut self.overlay;
        o.slots.iter_mut().for_each(String::clear);
        o.passes.iter_mut().for_each(String::clear);
        let [
            mode,
            occl,
            fps,
            frame,
            gpu,
            cpu,
            tris,
            total,
            clus,
            range,
            kernel,
            dag,
            skip,
        ] = &mut o.slots;
        mode.push_str(if !clustered {
            "WHOLE"
        } else if r.dag_groups > 0 {
            "DAG"
        } else {
            "CLUSTERS"
        });
        occl.push_str(if hiz { "ON" } else { "OFF" });
        write!(fps, "{:>4.0}", summary.fps)?;
        write!(
            frame,
            "{:5.2} MS  P95 {:5.2}",
            summary.mean_ms, summary.p95_ms
        )?;
        gpu.push_str("GPU ");
        millis(gpu, r.timings.total_ms())?;
        write!(cpu, "CPU {:5.2}", r.cpu_ms)?;
        count(tris, r.stats.triangles)?;
        count(total, r.triangles as u64)?;
        write!(clus, "{}/{}", r.stats.clusters_visible, r.stats.clusters)?;
        write!(range, "{}", r.ranges)?;
        upper(kernel, simd);
        if r.dag_groups > 0 {
            write!(
                dag,
                "{}/{}G {}L",
                r.resident_groups, r.dag_groups, r.dag_levels
            )?;
        } else {
            dag.push_str("--");
        }
        write!(
            skip,
            "{}/{} E{} L{}",
            r.occlusion.skipped,
            r.occlusion.candidates,
            r.occlusion.early_drawn,
            r.occlusion.late_drawn
        )?;
        let times = [
            r.timings.shadows_ms,
            r.timings.prepass_ms,
            r.timings.pyramid_ms,
            r.timings.occlusion_ms(),
            r.timings.prepass_late_ms,
            r.timings.lighting_ms,
            r.timings.tonemap_ms,
            r.timings.total_ms(),
        ];
        for (out, ms) in o.passes.iter_mut().zip(times) {
            millis(out, ms)?;
        }

        // Survey MFD: what the renderer draws and how.
        let clipped = tris;
        let total_reading = total;
        let ratio = r.stats.triangles as f32 / r.triangles.max(1) as f32;
        let tri_bar =
            segments::<Command, 18>(ratio, [168. * k, 4. * k], 2. * k, chrome::INK, chrome::OFF);
        let clu_bar = segments::<Command, 18>(
            r.stats.clusters_visible as f32 / r.stats.clusters.max(1) as f32,
            [168. * k, 4. * k],
            2. * k,
            chrome::BLUE,
            chrome::OFF,
        );
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(44. * k),
                chrome::value(reading, k),
            ]
        };
        let row_mode = line("MODE", mode);
        let row_tris = line("TRI", clipped);
        let row_clus = line("CLUST", clus);
        let row_range = line("RANGE", range);
        let row_simd = line("SIMD", kernel);
        let row_occl = line("OCCL", occl);
        let row_dag = line("DAG", dag);
        let row_skip = line("SKIP", skip);
        let total_row = line("TOTAL", total_reading);
        let header = [
            text("TERRAIN").scale(2. * k).color(chrome::LIT),
            chrome::label(if paused { "HOLD" } else { "LIVE" }, k).color(if paused {
                chrome::AMBER
            } else {
                chrome::DIM
            }),
        ];
        let survey = [
            row(&header).gap(12. * k),
            chrome::label("ALPINE RANGE / 1600 M", k),
            chrome::divider(168. * k, px),
            row(&row_mode),
            row(&row_tris),
            row(&tri_bar).gap(2. * k),
            row(&row_clus),
            row(&clu_bar).gap(2. * k),
            row(&row_range),
            row(&row_simd),
            chrome::divider(168. * k, px),
            row(&row_occl),
            row(&row_dag),
            row(&row_skip),
        ];
        let survey = column(&survey)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(survey.size, l.screen, Corner::TopLeft, l.margin);
        chrome::panel(&mut self.hud, &mut o.panels, at, survey, px);

        // Telemetry MFD: frame pacing and the drawn triangle count.
        let cells = spark::<Command, 120>(
            &self.frames,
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
        let over = r.timings.total_ms().is_some_and(|ms| ms > FRAME_BUDGET_MS);
        let total_meter = segments::<Command, 20>(
            r.timings.total_ms().unwrap_or(0.) as f32 / FRAME_BUDGET_MS as f32,
            [240. * k, 4. * k],
            2. * k,
            if over { chrome::AMBER } else { chrome::INK },
            chrome::OFF,
        );
        let body = [
            row(&header).gap(8. * k),
            row(&graph).gap(0.),
            chrome::value(frame, k),
            chrome::value(gpu, k).color(if over { chrome::AMBER } else { chrome::INK }),
            row(&total_meter).gap(2. * k),
            chrome::value(cpu, k),
            row(&total_row),
        ];
        let telemetry = column(&body)
            .gap(6. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(telemetry.size, l.screen, Corner::TopRight, l.margin);
        let telemetry = chrome::panel(&mut self.hud, &mut o.panels, at, telemetry, px);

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
                chrome::value(&o.passes[i], k).width(48. * k),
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
        let body = [
            row(&header).gap(4. * k),
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            chrome::divider(220. * k, px),
            row(&row_occl),
            row(&row_dag),
            row(&row_skip),
        ];
        let root = column(&body)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let [x, _] = anchor(root.size, l.screen, Corner::TopRight, l.margin);
        chrome::panel(
            &mut self.hud,
            &mut o.panels,
            [x, telemetry[1] + telemetry[3] + 6. * k],
            root,
            px,
        );

        // Control dock: the same commands as Space, C, O and V.
        let tab = |label, command| button(label, command).scale(k).padding(5. * k);
        let hint = |key, caption| {
            [
                chip(key, k, chrome::INK, chrome::WELL).padding(5. * k),
                chrome::label(caption, k).padding(5. * k),
            ]
        };
        let [w0, w1] = hint("WASD", "MOVE");
        let [a0, a1] = hint("ARROW", "LOOK");
        let [h0, h1] = hint("H", "HUD");
        let main = [
            tab(if paused { "RESUME" } else { "PAUSE" }, Command::Pause).color(if paused {
                chrome::AMBER
            } else {
                chrome::INK
            }),
            tab("CLUSTERS", Command::Clusters).color(chrome::lit(clustered)),
            tab("OCCL", Command::Occlusion).color(chrome::lit(hiz)),
            tab("VSYNC", Command::Vsync).color(chrome::lit(vsync)),
            space(6. * k, 1.),
            w0,
            w1,
            a0,
            a1,
            space(6. * k, 1.),
            h0,
            h1,
        ];
        let dock = row(&main)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(dock.size, l.screen, Corner::BottomLeft, l.margin);
        let input = o.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        o.command = o.dock.show(&mut self.hud, at, input, dock).or(o.command);
        chrome::bevel(&mut self.hud, bounds(at, dock.size), px);
        o.actions.end_frame();
        Ok(())
    }
}
