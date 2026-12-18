//! Instrument overlay for `examples/atom.rs`, built from
//! `vela::ui` elements: a specimen MFD (top left), a telemetry MFD with the
//! frame-time trace (top right) and a clickable control dock (bottom left).

use super::{AtomDemo, lattice::STEP_PS};
use std::fmt::Write;
use vela::hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, segments, space, spark};
use vela::{
    input::Actions,
    ui::{Element, Ui, UiInput, button, column, row, text},
    winit::event::MouseButton,
};

/// Pointer and menu actions fed from window events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

/// Dock commands; the window applies them through the same path as keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Pause,
    Cloud,
    Atoms(usize),
}

/// Overlay state owned by the demo: input bridge, UI focus and text slots.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<Command>,
    pub panels: Ui<Command>,
    /// Reused value strings: isotope header, then one per readout row.
    pub slots: [String; 10],
    pub command: Option<Command>,
}

impl Default for Overlay {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, vela::winit::keyboard::KeyCode::PageUp)
            .bind(Pointer::Next, vela::winit::keyboard::KeyCode::PageDown)
            .bind(Pointer::Accept, vela::winit::keyboard::KeyCode::Enter);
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

const PRESETS: [(&str, usize); 4] = [("1", 1), ("64", 64), ("1K", 1024), ("4K", 4096)];

impl AtomDemo {
    /// Refresh the printed status line and, when enabled, lay out the HUD.
    pub fn update_hud(
        &mut self,
        width: u32,
        height: u32,
        s: vela::diagnostics::Summary,
    ) -> std::fmt::Result {
        let st = self.last_stats;
        let element = self.opts.element;
        let atoms = self.opts.atoms;
        let ps = self.crystal.steps as f64 * STEP_PS as f64;
        let kelvin = self.crystal.temperature();
        let energy = self.crystal.energy_mev_per_atom();
        self.status.clear();
        write!(
            self.status,
            "{} | {atoms} {} | {ps:.2} ps | {kelvin:.1} K{}\nE {energy:+.2} meV/atom   MD #{}   Cloud #{}\n{:.0} FPS   {:.2} ms   P95 {:.2}",
            element.isotope,
            if atoms == 1 { "atom" } else { "atoms" },
            if self.paused { "  PAUSED" } else { "" },
            self.crystal.steps,
            self.physics_step,
            s.fps,
            s.mean_ms,
            s.p95_ms
        )?;
        if let Some(ms) = self.gpu_ms {
            write!(self.status, "   GPU {ms:.2} ms")?;
        }
        write!(
            self.status,
            "\n{} visible   {} samples   {}",
            st.instances_visible, st.particles_scheduled, self.present_label
        )?;

        let o = &mut self.overlay;
        let input = o.actions.ui_input(
            Pointer::Click,
            Pointer::Previous,
            Pointer::Next,
            Pointer::Accept,
        );
        if !self.opts.hud {
            o.actions.end_frame();
            return Ok(());
        }
        // Integer text scales keep the 8×8 bitmap font crisp on HiDPI.
        let k = if width >= 2200 && height >= 1200 {
            2.
        } else {
            1.
        };
        let px = k;
        let margin = 14. * k;
        let screen = [width as f32, height as f32];
        let hud = &mut self.hud;
        hud.begin(width, height);

        // Specimen MFD.
        o.slots.iter_mut().for_each(String::clear);
        let [head, sub, temp, enrg, md, time, cloud, fps, gpu, vis] = &mut o.slots;
        let lattice = if atoms == 1 { "ISOLATED" } else { "FCC 12-6" };
        write!(head, "{}", element.isotope.to_ascii_uppercase())?;
        write!(
            sub,
            "Z{:<3} A{:<3} {lattice}",
            element.protons, element.nucleons
        )?;
        write!(temp, "{kelvin:7.2} K")?;
        write!(enrg, "{energy:+7.2} MEV")?;
        write!(md, "{:>9}", self.crystal.steps)?;
        write!(time, "{ps:>7.2} PS")?;
        write!(cloud, "{:>9}", self.physics_step)?;
        // Reduced temperature T/ε; the LJ solid melts near 0.7.
        let reduced = kelvin / element.epsilon_kelvin.max(f32::EPSILON);
        let heat = segments::<Command, 16>(
            reduced / 0.7,
            [168. * k, 4. * k],
            2. * k,
            if reduced > 0.7 {
                chrome::RED
            } else {
                chrome::INK
            },
            chrome::OFF,
        );
        match self.gpu_ms {
            Some(ms) => write!(
                gpu,
                "{:>5.2} MS  P95 {:>5.2}  GPU {ms:>5.2}",
                s.mean_ms, s.p95_ms
            )?,
            None => write!(gpu, "{:>5.2} MS  P95 {:>5.2}", s.mean_ms, s.p95_ms)?,
        }
        write!(fps, "{:>4.0}", s.fps)?;
        write!(
            vis,
            "VIS {:<6} SMPL {}",
            st.instances_visible, st.particles_scheduled
        )?;
        let [head, sub, temp, enrg, md, time, cloud, fps, gpu, vis] =
            o.slots.each_ref().map(String::as_str);
        let rows = [
            line("TEMP", temp, k),
            line("ENRG", enrg, k),
            line("STEP", md, k),
            line("TIME", time, k),
            line("CLOUD", cloud, k),
        ];
        let [r0, r1, r2, r3, r4] = &rows;
        let title = [
            text(head).scale(2. * k).color(chrome::LIT),
            chrome::label(if self.paused { "HOLD" } else { "LIVE" }, k).color(if self.paused {
                chrome::AMBER
            } else {
                chrome::DIM
            }),
        ];
        let specimen = [
            row(&title).gap(12. * k),
            chrome::label(sub, k),
            chrome::divider(168. * k, px),
            row(r0),
            row(&heat).gap(2. * k),
            row(r1),
            row(r2),
            row(r3),
            row(r4),
        ];
        let specimen = column(&specimen)
            .gap(5. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(specimen.size, screen, Corner::TopLeft, margin);
        o.panels.show(hud, at, UiInput::default(), specimen);
        chrome::bevel(hud, bounds(at, specimen.size), px);

        // Telemetry MFD.
        let cells = spark::<Command, 120>(
            &self.frames,
            Spark {
                size: [240. * k, 26. * k],
                ceiling: 33.3,
                alarm: 16.7,
                color: chrome::INK,
                hot: chrome::AMBER,
                track: chrome::WELL,
            },
        );
        let graph = bars(&cells);
        let rate = [
            chrome::label("FPS", k),
            text(fps).scale(3. * k).color(chrome::LIT),
            chrome::label(&self.present_label, k),
        ];
        let telemetry = [
            row(&rate).gap(8. * k),
            row(&graph).gap(0.),
            chrome::value(gpu, k),
            chrome::label(vis, k),
        ];
        let telemetry = column(&telemetry)
            .gap(6. * k)
            .padding(9. * k)
            .background(chrome::GLASS);
        let at = anchor(telemetry.size, screen, Corner::TopRight, margin);
        o.panels.show(hud, at, UiInput::default(), telemetry);
        chrome::bevel(hud, bounds(at, telemetry.size), px);

        // Control dock: same commands as Space, C and 1–4.
        let presets =
            PRESETS.map(|(label, n)| tab(label, Command::Atoms(n), k).disabled(n == atoms));
        let [p1, p2, p3, p4] = presets;
        let dock = [
            tab(
                if self.paused { "RESUME" } else { "PAUSE" },
                Command::Pause,
                k,
            ),
            tab(
                if self.opts.density_only {
                    "CLOUD"
                } else {
                    "SURFACE"
                },
                Command::Cloud,
                k,
            )
            .disabled(atoms == 1),
            space(6. * k, 1.),
            chrome::label("ATOMS", k).padding(5. * k),
            p1,
            p2,
            p3,
            p4,
            space(6. * k, 1.),
            chip("ARROWS", k, chrome::INK, chrome::WELL).padding(5. * k),
            chrome::label("VIEW", k).padding(5. * k),
            chip("H", k, chrome::INK, chrome::WELL).padding(5. * k),
            chrome::label("HUD", k).padding(5. * k),
        ];
        let dock = row(&dock)
            .gap(6. * k)
            .padding(6. * k)
            .background(chrome::GLASS);
        let at = anchor(dock.size, screen, Corner::BottomLeft, margin);
        o.command = o.dock.show(hud, at, input, dock).or(o.command);
        chrome::bevel(hud, bounds(at, dock.size), px);
        o.actions.end_frame();
        Ok(())
    }
}

fn line<'a>(caption: &'a str, reading: &'a str, k: f32) -> [Element<'a, Command>; 2] {
    [
        chrome::label(caption, k).width(48. * k),
        chrome::value(reading, k),
    ]
}

fn tab(label: &'static str, command: Command, k: f32) -> Element<'static, Command> {
    button(label, command).scale(k).padding(5. * k)
}
