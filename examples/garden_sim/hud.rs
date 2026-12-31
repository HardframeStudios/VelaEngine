//! Flight overlay for `examples/garden.rs`, built from
//! `vela::ui` elements: a survey MFD (top left), a telemetry MFD with the
//! frame-time trace (top right), a per-pass timing MFD in the detailed view
//! and a clickable control dock (bottom left). Clicks and keys share
//! [`Command`], applied by the window through one code path.

use super::{GardenDemo, bench, shader_bench::ShaderMode, world::PRESETS};
use std::fmt::{self, Write};
use vela::hud_kit::{
    Corner, MfdLayout as Layout, Spark, anchor, bars, bounds, brackets, chip, chrome, segments,
    space, spark,
};
use vela::{
    input::Actions,
    lighting::{
        STAGE_CLUSTERED_LIGHTS, STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GOD_RAYS, STAGE_GTAO,
        STAGE_HDR, STAGE_SHADOW_CACHE,
    },
    ui::{Element, Rect, Ui, UiInput, button, column, row, text},
    winit::{event::MouseButton, keyboard::KeyCode},
};

/// Pointer and menu actions fed from window events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

/// Every toggle the dock offers; keys map onto the same values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// P: hold or release the wind.
    Pause,
    /// T: orbit the sun.
    Orbit,
    /// Tab: next debug view.
    View,
    /// C: whole meshes or virtualized clusters.
    Geometry,
    /// G: geometry cluster debug view.
    Clusters,
    /// O: GPU Hi-Z occlusion.
    Occlusion,
    /// M: lighting, GLSL or TSL woodland shader.
    Shader,
    /// L: bypass the SCI low-light pass.
    #[cfg(feature = "neural-outdoors")]
    Exposure,
    /// V: present mode.
    Vsync,
    /// I: detailed telemetry.
    Stats,
    /// 1–8: lighting stage toggles (8 is edge AA).
    Stage(u8),
}

/// Lighting stages behind keys 1–7; key 8 toggles edge AA.
pub const STAGES: [(u32, &str); 7] = [
    (STAGE_CSM, "1 CSM"),
    (STAGE_SHADOW_CACHE, "2 CACHE"),
    (STAGE_HDR, "3 HDR"),
    (STAGE_GTAO, "4 GTAO"),
    (STAGE_CONTACT_SHADOWS, "5 CNT"),
    (STAGE_CLUSTERED_LIGHTS, "6 F+"),
    (STAGE_GOD_RAYS, "7 RAYS"),
];

/// Pass rows of the detailed timing MFD.
pub const PASSES: [&str; 8] = ["SHD", "GEO", "GRID", "GTAO", "CNT", "RAYS", "LIT", "AA"];

/// GPU milliseconds that fill one pass meter; fuller passes turn amber.
pub const PASS_BUDGET_MS: f64 = 4.;

/// Frame-time budget for the trace and the GPU readout.
pub const FRAME_BUDGET_MS: f64 = 16.7;

/// What the active renderer measured this frame.
#[derive(Clone, Copy, Debug)]
pub struct Readout {
    pub summary: vela::diagnostics::Summary,
    pub cpu_ms: f64,
    pub gpu_ms: Option<f64>,
    /// Shader lab compile time (µs) and WGSL size when GLSL/TSL is active.
    pub shader: Option<(f64, usize)>,
}

/// Overlay state owned by the demo: input bridge, UI focus and text slots.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<Command>,
    pub panels: Ui<Command>,
    pub nav: [String; 6],
    pub telemetry: [String; 7],
    pub stats: [String; 8],
    pub passes: [String; 8],
    pub shader_tab: String,
    /// Latest dock click, taken by the window after the frame.
    pub command: Option<Command>,
    /// Mouse look owns the pointer; the dock ignores it meanwhile.
    pub captured: bool,
}

impl Default for Overlay {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, KeyCode::PageUp)
            .bind(Pointer::Next, KeyCode::PageDown)
            .bind(Pointer::Accept, KeyCode::Enter);
        fn slots<const N: usize>() -> [String; N] {
            std::array::from_fn(|_| String::with_capacity(32))
        }
        Self {
            actions,
            feedback: Default::default(),
            dock: chrome::ui(),
            panels: chrome::ui(),
            nav: slots(),
            telemetry: slots(),
            stats: slots(),
            passes: slots(),
            shader_tab: String::with_capacity(16),
            command: None,
            captured: false,
        }
    }
}

impl Overlay {
    /// Frame without a HUD: drop input edges and stop claiming the pointer.
    pub fn idle(&mut self) {
        self.actions.end_frame();
        self.dock.hover = None;
    }
}

pub fn shader_tag(mode: ShaderMode) -> &'static str {
    match mode {
        ShaderMode::Lighting => "LIT",
        ShaderMode::Glsl => "GLSL",
        ShaderMode::Tsl => "TSL",
    }
}

impl GardenDemo {
    /// Lay out the whole overlay for this frame.
    pub fn build_hud(&mut self, width: u32, height: u32, readout: Readout) -> fmt::Result {
        let l = Layout::for_viewport(width, height);
        self.hud.begin(width, height);
        self.nav_panel(l)?;
        let telemetry = self.telemetry_panel(l, readout)?;
        if self.detailed_hud && readout.shader.is_none() {
            self.pass_panel(l, telemetry[1] + telemetry[3] + 6. * l.k)?;
        }
        if self.overlay.captured {
            // Walk-to-sight reticle while the mouse steers the view.
            let [sw, sh] = l.screen;
            let side = 22. * l.k;
            let r = [(sw - side) * 0.5, (sh - side) * 0.5, side, side];
            brackets(&mut self.hud, r, 6. * l.k, l.px, chrome::EDGE);
            self.hud.rect(
                [sw * 0.5 - l.px, sh * 0.5 - l.px, 2. * l.px, 2. * l.px],
                chrome::INK,
            );
        }
        self.dock(l);
        Ok(())
    }

    /// Survey MFD: biome, wind state, altitude, sun, position and view.
    pub fn nav_panel(&mut self, l: Layout) -> fmt::Result {
        let Layout { k, px, .. } = l;
        let o = &mut self.overlay;
        o.nav.iter_mut().for_each(String::clear);
        let [head, alt, sun, pos, view, geom] = &mut o.nav;
        chrome::fmt_upper(head, PRESETS[self.world.preset_index].name);
        write!(alt, "{:5.1} M", self.altitude)?;
        write!(sun, "{:5.0} DEG", self.world.sun_azimuth.to_degrees())?;
        if self.opts.sun_move {
            sun.push_str(" ORBIT");
        }
        write!(pos, "{:+6.0} {:+6.0}", self.cam_pos.x, self.cam_pos.z)?;
        chrome::fmt_upper(view, self.settings.debug_view.label());
        geom.push_str(if !self.world.virtualized {
            "WHOLE"
        } else if self.view.gpu_clusters {
            "GPU DAG"
        } else {
            "CPU CLUSTERS"
        });
        let lift = segments::<Command, 18>(
            self.altitude / 36.,
            [168. * k, 4. * k],
            2. * k,
            chrome::BLUE,
            chrome::OFF,
        );
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(40. * k),
                chrome::value(reading, k),
            ]
        };
        let rows = [
            line("ALT", alt),
            line("SUN", sun),
            line("POS", pos),
            line("VIEW", view),
            line("GEOM", geom),
        ];
        let [r0, r1, r2, r3, r4] = &rows;
        let (state, tint) = if self.paused {
            ("HOLD", chrome::AMBER)
        } else {
            ("WIND", chrome::DIM)
        };
        let header = [
            text(head).scale(2. * k).color(chrome::LIT),
            chrome::label(state, k).color(tint),
        ];
        let body = [
            row(&header).gap(12. * k),
            chrome::divider(168. * k, px),
            row(r0),
            row(&lift).gap(2. * k),
            row(r1),
            row(r2),
            row(r3),
            row(r4),
        ];
        let root = column(&body)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(root.size, l.screen, Corner::TopLeft, l.margin);
        chrome::panel(&mut self.hud, &mut o.panels, at, root, px);
        Ok(())
    }

    /// Telemetry MFD: FPS, frame trace, timings and visibility.
    pub fn telemetry_panel(&mut self, l: Layout, readout: Readout) -> Result<Rect, fmt::Error> {
        let Layout { k, px, .. } = l;
        let sum = readout.summary;
        let st = self.view.stats();
        let o = &mut self.overlay;
        o.telemetry.iter_mut().for_each(String::clear);
        let [fps, present, ms, gpu, resources, vis, shader] = &mut o.telemetry;
        write!(fps, "{:>4.0}", sum.fps)?;
        chrome::fmt_upper(present, &self.present_label);
        let height = self.pipeline.renderer.screen.height;
        if readout.shader.is_none() && height < l.screen[1] as u32 {
            write!(present, " {height}P")?;
        }
        write!(ms, "MS  {:5.2}  P95 {:5.2}", sum.mean_ms, sum.p95_ms)?;
        gpu.push_str("GPU ");
        chrome::fmt_millis(gpu, readout.gpu_ms)?;
        write!(gpu, "  CPU {:5.2}", readout.cpu_ms)?;
        let diagnostics = &self.dt_bridge.inspector.diagnostics;
        if let Some(game) = diagnostics.hardware.latest.as_ref().and_then(|s| s.process) {
            write!(resources, "RAM {} MIB", game.resident_bytes / (1024 * 1024))?;
            if let Some(cpu) = game.cpu_percent {
                write!(resources, "  CPU {cpu:.0}%")?;
            }
        } else {
            resources.push_str("RAM --  CPU --");
        }
        write!(
            vis,
            "VIS {}/{}  LOD {}",
            st.considered.saturating_sub(st.culled),
            st.considered,
            self.world.crown_levels(&self.view)
        )?;
        if let Some((us, bytes)) = readout.shader {
            write!(shader, "CMPL {us:.0} US  WGSL {bytes} B")?;
        }
        #[cfg(feature = "neural-outdoors")]
        if shader.is_empty()
            && let Some(weather) = &self.weather
        {
            shader.push_str(weather.readout());
        }
        #[cfg(feature = "npu")]
        if shader.is_empty()
            && let Some(pass) = &self.pipeline.neural
        {
            crate::neural_lighting::readout(shader, pass)?;
        }
        let shown = if shader.is_empty() { 6 } else { 7 };
        let cells = spark::<Command, 120>(
            &diagnostics.frames,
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
            chrome::label(present, k),
        ];
        let over = readout.gpu_ms.is_some_and(|ms| ms > FRAME_BUDGET_MS);
        let body = [
            row(&header).gap(8. * k),
            row(&graph).gap(0.),
            chrome::value(ms, k),
            chrome::value(gpu, k).color(if over { chrome::AMBER } else { chrome::INK }),
            chrome::label(resources, k),
            chrome::label(vis, k),
            chrome::value(shader, k),
        ];
        let root = column(&body[..shown])
            .gap(6. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(root.size, l.screen, Corner::TopRight, l.margin);
        Ok(chrome::panel(&mut self.hud, &mut o.panels, at, root, px))
    }

    /// Detailed MFD: per-pass GPU meters, then scene and streaming counters.
    pub fn pass_panel(&mut self, l: Layout, top: f32) -> fmt::Result {
        let Layout { k, px, .. } = l;
        let st = self.view.stats();
        let t = self.extractor.telemetry;
        let tm = t.timings;
        let pages = vela::gpu::lock_scene(&self.pipeline.scene_gpu)
            .pool
            .streamer
            .latest_stats;
        let hiz = self.view.gpu_clusters
            && self.pipeline.renderer.occlusion.is_some()
            && self.settings.stage_enabled(STAGE_HDR);
        let o = &mut self.overlay;
        o.passes.iter_mut().for_each(String::clear);
        o.stats.iter_mut().for_each(String::clear);
        let times = [
            tm.shadows_ms,
            bench::geometry_ms(&tm),
            tm.light_grid_ms,
            tm.gtao_ms,
            tm.contact_ms,
            tm.god_rays_ms,
            tm.lighting_ms,
            tm.tonemap_ms,
        ];
        for (out, ms) in o.passes.iter_mut().zip(times) {
            chrome::fmt_millis(out, ms)?;
        }
        let [mesh, tris, shdw, lite, strm, occl, csm, simd] = &mut o.stats;
        write!(
            mesh,
            "{}/{}",
            st.considered.saturating_sub(st.culled),
            st.considered
        )?;
        chrome::fmt_count(tris, st.triangles)?;
        write!(
            shdw,
            "{}S {}M  CACHE {}/{}",
            t.static_shadow_instances,
            t.movable_shadow_instances,
            t.cache_hits_frame,
            t.active_cascades
        )?;
        write!(
            lite,
            "{}/{}  UP {}K",
            t.visible_local_lights,
            self.world.stats.local_lights,
            self.pipeline.uploaded_bytes / 1024
        )?;
        write!(
            strm,
            "{}/{}G +{}K -{}",
            pages.resident_groups,
            pages.total_groups,
            pages.uploaded_bytes_frame / 1024,
            pages.evicted_groups_frame
        )?;
        write!(
            occl,
            "{} {}/{}  FADE {}",
            if hiz { "ON" } else { "OFF" },
            t.occlusion.skipped,
            t.occlusion.candidates,
            st.fading
        )?;
        match &self.extractor.cascades {
            Some(set) => {
                for slice in &set.slices[..set.count] {
                    write!(csm, "{:.0} ", slice.raw_far)?;
                }
                write!(
                    csm,
                    "UPD {}/{}",
                    self.pipeline.movable_update_mask.count_ones(),
                    set.count
                )?;
            }
            None => csm.push_str("--"),
        }
        chrome::fmt_upper(simd, vela::simd::level().name());
        write!(simd, "  SYNC {}", st.refreshed)?;

        let meters: [[Element<'_, Command>; 10]; 8] = std::array::from_fn(|i| {
            let ms = times[i].unwrap_or(0.);
            segments(
                (ms / PASS_BUDGET_MS) as f32,
                [80. * k, 4. * k],
                2. * k,
                if ms > PASS_BUDGET_MS {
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
        let line = |caption, reading| {
            [
                chrome::label(caption, k).width(40. * k),
                chrome::value(reading, k),
            ]
        };
        let lines = [
            line("MESH", mesh),
            line("TRIS", tris),
            line("SHDW", shdw),
            line("LITE", lite),
            line("STRM", strm),
            line("HI-Z", occl),
            line("CSM", csm),
            line("CULL", simd),
        ];
        let stats: [Element<'_, Command>; 8] = std::array::from_fn(|i| row(&lines[i]));
        let header = [
            chrome::label("PASS", k).width(88. * k),
            chrome::label("GPU MS", k),
        ];
        let [p0, p1, p2, p3, p4, p5, p6, p7] = passes;
        let [s0, s1, s2, s3, s4, s5, s6, s7] = stats;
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
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
        ];
        let root = column(&body)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let [x, _] = anchor(root.size, l.screen, Corner::TopRight, l.margin);
        chrome::panel(&mut self.hud, &mut o.panels, [x, top], root, px);
        Ok(())
    }

    /// Control dock: the same commands as P, T, Tab, C, G, O, M, V, I and 1–8.
    pub fn dock(&mut self, l: Layout) {
        let Layout { k, px, .. } = l;
        let o = &mut self.overlay;
        o.shader_tab.clear();
        o.shader_tab.push_str("SHDR ");
        o.shader_tab.push_str(shader_tag(self.opts.shader_mode));
        let tab = |label, command| button(label, command).scale(k).padding(5. * k);
        // Labels and chips share the buttons' padding so the row stays aligned.
        let hint = |key, caption| {
            [
                chip(key, k, chrome::INK, chrome::WELL).padding(5. * k),
                chrome::label(caption, k).padding(5. * k),
            ]
        };
        let [m0, m1] = hint("WASD", "MOVE");
        let [f0, f1] = hint("SPC", "FLY");
        let [q0, q1] = hint("Q/E", "SUN");
        let [h0, h1] = hint("H", "HUD");
        let shader = tab(&o.shader_tab, Command::Shader);
        #[cfg(feature = "neural-outdoors")]
        let shader = match &self.exposure {
            Some(effect) if self.opts.shader_mode == ShaderMode::Lighting => tab(
                match (effect.mode(), effect.enabled) {
                    ("lut", true) => "L LUT ON",
                    ("lut", false) => "L LUT OFF",
                    (_, true) => "L SCI ON",
                    (_, false) => "L SCI OFF",
                },
                Command::Exposure,
            )
            .color(chrome::lit(effect.enabled)),
            _ => shader,
        };
        let main = [
            tab(if self.paused { "RESUME" } else { "PAUSE" }, Command::Pause).color(
                if self.paused {
                    chrome::AMBER
                } else {
                    chrome::INK
                },
            ),
            tab("ORBIT", Command::Orbit).color(chrome::lit(self.opts.sun_move)),
            tab("VIEW", Command::View),
            tab("GEOM", Command::Geometry).color(chrome::lit(self.world.virtualized)),
            tab("CLST", Command::Clusters).color(chrome::lit(
                self.settings.debug_view == vela::lighting::DebugView::GeometryClusters,
            )),
            tab("HI-Z", Command::Occlusion)
                .color(chrome::lit(self.pipeline.renderer.occlusion.is_some())),
            shader,
            tab("VSYNC", Command::Vsync).color(chrome::lit(self.opts.vsync)),
            tab("STATS", Command::Stats).color(chrome::lit(self.detailed_hud)),
            space(6. * k, 1.),
            m0,
            m1,
            f0,
            f1,
            q0,
            q1,
            h0,
            h1,
        ];
        let toggles: [Element<'_, Command>; 7] = std::array::from_fn(|i| {
            let (stage, label) = STAGES[i];
            let enabled = self.settings.stage_enabled(stage);
            #[cfg(feature = "neural-outdoors")]
            if stage == STAGE_GTAO
                && !enabled
                && self.opts.weather.ambient
                && self.pipeline.renderer.surface.is_some()
            {
                return tab("4 WX AO", Command::Stage(4)).color(chrome::LIT);
            }
            tab(label, Command::Stage(i as u8 + 1)).color(chrome::lit(enabled))
        });
        let [t0, t1, t2, t3, t4, t5, t6] = toggles;
        let [l0, l1] = hint("[ ]", "LIGHTS");
        let [z0, z1] = hint("-/=", "SCALE");
        let [b0, b1] = hint("B", "LOG");
        let stages = [
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            tab("8 AA", Command::Stage(8)).color(chrome::lit(self.settings.hdr.edge_aa)),
            space(6. * k, 1.),
            l0,
            l1,
            z0,
            z1,
            b0,
            b1,
        ];
        let rows = [row(&main).gap(6. * k), row(&stages).gap(6. * k)];
        let shown = if self.detailed_hud { 2 } else { 1 };
        let root = column(&rows[..shown])
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(root.size, l.screen, Corner::BottomLeft, l.margin);
        let input = if o.captured {
            UiInput::default()
        } else {
            o.actions.ui_input(
                Pointer::Click,
                Pointer::Previous,
                Pointer::Next,
                Pointer::Accept,
            )
        };
        o.command = o.dock.show(&mut self.hud, at, input, root).or(o.command);
        chrome::bevel(&mut self.hud, bounds(at, root.size), px);
        o.actions.end_frame();
    }
}
