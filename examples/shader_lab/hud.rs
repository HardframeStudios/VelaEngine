//! System Shock 2 style MFD overlay for `examples/shaders.rs`, composed from
//! `vela::ui` elements: a specimen readout (top left) with the band selector,
//! a telemetry MFD with the frame-time trace (top right), a compiler/parity
//! instrument (bottom right) and a clickable mode dock along the bottom edge.
#[path = "../shared/hud_kit.rs"]
pub mod hud_kit;

use crate::{
    ShaderLab, ViewMode,
    controls::{Action, Pointer},
    scene,
};
use hud_kit::{Corner, Spark, anchor, bars, bounds, chip, segments, space, spark, ss2};
use std::fmt::Write;
use vela::ui::{Element, Rect, Ui, UiInput, button, column, row, text};

/// Terse uppercase tag for a view mode, SS2 MFD style.
pub const fn mode_tag(mode: ViewMode) -> &'static str {
    match mode {
        ViewMode::Split => "SPLIT",
        ViewMode::Glsl => "GLSL",
        ViewMode::Tsl => "TSL",
        ViewMode::Diff => "DIFF",
        #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
        ViewMode::Textures => "TEX",
        #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
        ViewMode::Pbr => "PBR",
    }
}

impl ShaderLab {
    /// Lay out the overlay for this frame and apply any clicked command.
    pub fn draw_controls(&mut self, width: u32, height: u32) -> std::fmt::Result {
        if !self.opts.hud {
            self.controls.actions.end_frame();
            return Ok(());
        }
        let (w, h) = (width as f32, height as f32);
        let screen = [w, h];
        // Integer text scales keep the 8×8 bitmap font crisp on HiDPI.
        let k = if width >= 2200 && height >= 1200 {
            2.
        } else {
            1.
        };
        let px = k;
        let margin = 14. * k;
        let mode = self.opts.mode;
        let paused = self.paused;
        let summary = self.frames.summary();
        let c = &mut self.controls;
        let input = c.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        let hud = &mut self.hud;
        hud.begin(width, height);

        // Split divider: hairline, grip and the two sides' tags.
        if mode == ViewMode::Split {
            let x = (w * c.split).round();
            let mid = (h * 0.5).round();
            hud.rect([x, 0., px, h], hud_kit::alpha(ss2::EDGE, 150));
            let grip = [x - 11. * k, mid - 10. * k, 22. * k + px, 20. * k];
            hud.rect(grip, ss2::GLASS);
            ss2::bevel(hud, grip, px);
            hud.text([x - 8. * k + px * 0.5, mid - 4. * k], k, ss2::INK, "<>");
            hud.text([x - 40. * k, mid - 24. * k], k, ss2::DIM, "GLSL");
            hud.text([x + 8. * k + px, mid - 24. * k], k, ss2::DIM, "TSL");
        }

        c.slots.iter_mut().for_each(String::clear);
        let [
            time,
            pitch,
            zoom,
            fps,
            frame,
            gpu,
            glsl,
            tsl,
            gain,
            psnr,
            delta,
            present,
        ] = &mut c.slots;
        write!(time, "{:>7.2} S", self.anim_time)?;
        write!(pitch, "{:>+7.0} DEG", self.gallery.pitch.to_degrees())?;
        write!(zoom, "{:>7.2} X", scene::DEFAULT_ZOOM / self.gallery.zoom)?;
        if self.time.frame > 1 {
            write!(fps, "{:>4.0}", summary.fps)?;
        } else {
            fps.push_str("----");
        }
        write!(
            frame,
            "{:>5.2} MS  P95 {:>5.2}",
            summary.mean_ms, summary.p95_ms
        )?;
        match self.gpu_ms {
            Some(ms) => write!(gpu, "{ms:>5.2} MS")?,
            None => gpu.push_str("  --"),
        }
        write!(
            glsl,
            "{:>7.0} US {:>6} B",
            self.compiled_glsl_us, self.glsl_wgsl_bytes
        )?;
        write!(
            tsl,
            "{:>7.0} US {:>6} B",
            self.compiled_tsl_us, self.tsl_wgsl_bytes
        )?;
        write!(gain, "{:.1}X", self.compile_speedup)?;
        match self.parity {
            Some(p) => {
                write!(psnr, "{}", p.psnr())?;
                write!(delta, "{:.3}  MAX {}", p.mean_abs_diff, p.max_channel_diff)?;
            }
            None => {
                psnr.push_str("----");
                delta.push_str("----");
            }
        }
        present.push_str(&self.present_label);
        psnr.make_ascii_uppercase();
        present.make_ascii_uppercase();
        let [
            time,
            pitch,
            zoom,
            fps,
            frame,
            gpu,
            glsl,
            tsl,
            gain,
            psnr,
            delta,
            present,
        ] = c.slots.each_ref().map(String::as_str);

        // Specimen MFD.
        let rows = [
            line("MODE", mode_tag(mode), k),
            line("TIME", time, k),
            line("PITCH", pitch, k),
            line("ZOOM", zoom, k),
        ];
        let [r0, r1, r2, r3] = &rows;
        let head = [
            text("AURELIA").scale(2. * k).color(ss2::LIT),
            ss2::label(if paused { "HOLD" } else { "LIVE" }, k).color(if paused {
                ss2::AMBER
            } else {
                ss2::DIM
            }),
        ];
        let specimen = [
            row(&head).gap(12. * k),
            ss2::label("GAS GIANT  03 MOONS", k),
            ss2::divider(152. * k, px),
            row(r0),
            row(r1),
            row(r2),
            row(r3),
        ];
        let specimen = column(&specimen)
            .gap(5. * k)
            .padding(9. * k)
            .background(ss2::GLASS);
        let spec_at = anchor(specimen.size, screen, Corner::TopLeft, margin);
        c.panels.show(hud, spec_at, UiInput::default(), specimen);
        ss2::bevel(hud, bounds(spec_at, specimen.size), px);
        let mut command = None;

        // Band selector for the generated gas-giant maps.
        #[cfg(feature = "texture-rgba8")]
        let banded = mode == ViewMode::Textures && self.opts.map_file.is_none();
        #[cfg(not(feature = "texture-rgba8"))]
        let banded = false;
        #[cfg(feature = "texture-rgba8")]
        if banded {
            let current = self
                .gallery
                .scene
                .get::<vela::prelude::Mesh>(self.gallery.planet)
                .and_then(|mesh| mesh.base_map)
                .map(Action::Palette);
            let maps = [
                ss2::label("BAND", k).padding(5. * k),
                tab("STORM", Action::Palette(0), current, k),
                tab("FROST", Action::Palette(3), current, k),
                tab("EMBER", Action::Palette(4), current, k),
            ];
            let maps = row(&maps)
                .gap(4. * k)
                .padding(6. * k)
                .background(ss2::GLASS);
            let at = [spec_at[0], spec_at[1] + specimen.size[1] + 6. * k];
            c.maps.focus = c.maps.focus.or(current);
            command = c.maps.show(hud, at, input, maps);
            ss2::bevel(hud, bounds(at, maps.size), px);
            mark(hud, &c.maps, current, k);
        }
        if !banded {
            c.maps.hover = None;
            c.maps.capture = None;
        }

        if w >= 540. {
            // Telemetry MFD.
            let cells = spark::<Action, 120>(
                &self.frames,
                Spark {
                    size: [240. * k, 26. * k],
                    ceiling: 8.33,
                    alarm: 16.7,
                    color: ss2::INK,
                    hot: ss2::AMBER,
                    track: ss2::WELL,
                },
            );
            let graph = bars(&cells);
            let head = [
                ss2::label("FPS", k),
                text(fps).scale(3. * k).color(ss2::LIT),
                ss2::label(present, k),
            ];
            let gpu_row = line("GPU", gpu, k);
            let telemetry = [
                row(&head).gap(8. * k),
                row(&graph).gap(0.),
                ss2::value(frame, k),
                row(&gpu_row),
            ];
            let telemetry = column(&telemetry)
                .gap(6. * k)
                .padding(9. * k)
                .background(ss2::GLASS);
            let at = anchor(telemetry.size, screen, Corner::TopRight, margin);
            c.panels.show(hud, at, UiInput::default(), telemetry);
            ss2::bevel(hud, bounds(at, telemetry.size), px);
        }

        // Mode dock: the same commands as 1-5, D, Space/P and R.
        #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
        let textured = self.renderer_textured.is_some();
        let selected = Some(Action::Mode(mode));
        let pick = |label, m| tab(label, Action::Mode(m), selected, k);
        let tabs =
            [
                #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
                pick("TEX", ViewMode::Textures).disabled(!textured),
                #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
                pick("PBR", ViewMode::Pbr),
                pick("SPLIT", ViewMode::Split),
                pick("GLSL", ViewMode::Glsl),
                pick("TSL", ViewMode::Tsl),
                pick("DIFF", ViewMode::Diff),
                space(8. * k, 1.),
                tab(if paused { "RUN" } else { "PAUSE" }, Action::Pause, None, k)
                    .color(if paused { ss2::AMBER } else { ss2::INK }),
                tab("RESET", Action::Reset, None, k),
            ];
        let hint = match mode {
            ViewMode::Diff => "X16  BLACK = MATCH",
            ViewMode::Split => "DRAG DIVIDER",
            _ => "",
        };
        let hints = [
            chip("DRAG", k, ss2::INK, ss2::WELL),
            ss2::label("ORBIT", k),
            chip("WHEEL", k, ss2::INK, ss2::WELL),
            ss2::label("ZOOM", k),
            chip("1-5", k, ss2::INK, ss2::WELL),
            ss2::label("MODE", k),
            chip("H", k, ss2::INK, ss2::WELL),
            ss2::label("HUD", k),
            space(4. * k, 1.),
            ss2::label(hint, k).color(ss2::INK),
        ];
        let dock = [row(&tabs).gap(4. * k), row(&hints).gap(6. * k)];
        let dock = column(&dock)
            .gap(6. * k)
            .padding(6. * k)
            .background(ss2::GLASS);
        let at = anchor(dock.size, screen, Corner::Bottom, margin);
        c.dock.focus = c.dock.focus.or(selected);
        command = c.dock.show(hud, at, input, dock).or(command);
        ss2::bevel(hud, bounds(at, dock.size), px);
        mark(hud, &c.dock, selected, k);

        // Compiler and parity instrument.
        if w >= 800. && h >= 420. {
            let speed = 1. - (self.compiled_tsl_us / self.compiled_glsl_us.max(1e-6)) as f32;
            let gain_bar =
                segments::<Action, 12>(speed, [96. * k, 5. * k], 2. * k, ss2::BLUE, ss2::OFF);
            let quality = self.parity.map_or(0., |p| (p.psnr_db / 60.) as f32);
            let critical = self.parity.is_some_and(|p| p.psnr_db < 30.);
            let match_bar = segments::<Action, 12>(
                quality,
                [96. * k, 5. * k],
                2. * k,
                if critical { ss2::RED } else { ss2::INK },
                ss2::OFF,
            );
            let compile = [line("GLSL", glsl, k), line("TSL", tsl, k)];
            let [glsl_row, tsl_row] = &compile;
            let gain_row = [
                ss2::label("GAIN", k).width(48. * k),
                row(&gain_bar).gap(2. * k),
                ss2::value(gain, k),
            ];
            let parity = [line("PSNR", psnr, k), line("DELTA", delta, k)];
            let [psnr_row, delta_row] = &parity;
            let match_row = [
                ss2::label("MATCH", k).width(48. * k),
                row(&match_bar).gap(2. * k),
            ];
            let body = [
                ss2::label("WGSL COMPILE", k),
                row(glsl_row),
                row(tsl_row),
                row(&gain_row).gap(8. * k),
                ss2::divider(200. * k, px),
                ss2::label("PARITY GLSL/TSL", k),
                row(psnr_row),
                row(delta_row),
                row(&match_row).gap(8. * k),
            ];
            let body = column(&body)
                .gap(5. * k)
                .padding(9. * k)
                .background(ss2::GLASS);
            let mut at = anchor(body.size, screen, Corner::BottomRight, margin);
            // Lift above the dock when they would overlap on narrow screens.
            let dock_box = bounds(anchor(dock.size, screen, Corner::Bottom, margin), dock.size);
            if at[0] < dock_box[0] + dock_box[2] + margin {
                at[1] = (dock_box[1] - body.size[1] - margin).max(0.);
            }
            c.panels.show(hud, at, UiInput::default(), body);
            ss2::bevel(hud, bounds(at, body.size), px);
        }

        c.actions.end_frame();
        if let Some(action) = command {
            self.activate(action);
        }
        Ok(())
    }
}

/// Label column of fixed width followed by an INK reading.
fn line<'a>(caption: &'a str, reading: &'a str, k: f32) -> [Element<'a, Action>; 2] {
    [
        ss2::label(caption, k).width(48. * k),
        ss2::value(reading, k),
    ]
}

/// Compact MFD tab; the selected one reads LIT.
fn tab(
    label: &'static str,
    action: Action,
    selected: Option<Action>,
    k: f32,
) -> Element<'static, Action> {
    button(label, action)
        .scale(k)
        .padding(5. * k)
        .color(if selected == Some(action) {
            ss2::LIT
        } else {
            ss2::INK
        })
}

/// Underline the selected tab using the rectangle the `Ui` just laid out.
fn mark(hud: &mut vela::hud::Hud, ui: &Ui<Action>, selected: Option<Action>, k: f32) {
    let found = ui.buttons.iter().find(|(id, _)| Some(*id) == selected);
    if let Some(&(_, [x, y, w, h])) = found {
        let bar: Rect = [x, y + h - 2. * k, w, 2. * k];
        hud.rect(bar, ss2::LIT);
    }
}
