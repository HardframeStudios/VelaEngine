//! A single physical-pixel layout drives both HUD drawing and pointer hit tests.
use crate::{ShaderLab, ViewMode, scene};
use std::{f32::consts::TAU, fmt::Write};
use vela::winit::window::CursorIcon;

#[derive(Clone, Copy, PartialEq)]
pub enum Action {
    Mode(ViewMode),
    #[cfg(feature = "texture-rgba8")]
    Palette(u32),
    Pause,
    Reset,
}

#[derive(Clone, Copy)]
pub enum Drag {
    Orbit,
    Divider,
}

pub struct Controls {
    pub pointer: Option<[f32; 2]>,
    pub drag: Option<Drag>,
    pub split: f32,
    pub telemetry: String,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            pointer: None,
            drag: None,
            split: 0.5,
            telemetry: String::with_capacity(96),
        }
    }
}

pub struct Button {
    pub action: Action,
    pub label: &'static str,
    pub rect: [f32; 4],
}

impl Button {
    pub fn contains(&self, [px, py]: [f32; 2]) -> bool {
        let [x, y, w, h] = self.rect;
        (x..x + w).contains(&px) && (y..y + h).contains(&py)
    }
}

impl ShaderLab {
    pub fn buttons(&self) -> impl Iterator<Item = Button> + use<> {
        use Action::*;
        let w = self.offscreen.width as f32;
        let h = self.offscreen.height as f32;
        let actions = [
            #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
            self.renderer_textured
                .as_ref()
                .map(|_| (Mode(ViewMode::Textures), "TEXTURES")),
            #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
            Some((Mode(ViewMode::Pbr), "PBR")),
            Some((Mode(ViewMode::Split), "SPLIT")),
            Some((Mode(ViewMode::Glsl), "GLSL")),
            Some((Mode(ViewMode::Tsl), "TSL")),
            Some((Mode(ViewMode::Diff), "DIFF")),
            Some((Pause, if self.paused { "PLAY" } else { "PAUSE" })),
            Some((Reset, "RESET")),
        ];
        let count = actions.iter().flatten().count();
        let columns = if w < 540.0 { count.div_ceil(2) } else { count };
        let rows = count.div_ceil(columns);
        let step = ((w - 16.0) / columns as f32).clamp(1.0, 104.0);
        let dock = actions
            .into_iter()
            .flatten()
            .enumerate()
            .map(move |(i, (action, label))| {
                let row = i / columns;
                let n = (count - row * columns).min(columns);
                let x = (w - step * n as f32) * 0.5 + step * (i % columns) as f32;
                let y = h - 16.0 - 40.0 * (rows - row) as f32;
                Button {
                    action,
                    label,
                    rect: [x + 2.0, y, step - 4.0, 36.0],
                }
            });
        #[cfg(feature = "texture-rgba8")]
        let dock = {
            let show = self.opts.mode == ViewMode::Textures
                && self.opts.map_file.is_none()
                && w >= 270.0
                && h >= 320.0;
            let palettes = [(0, "STORM"), (3, "FROST"), (4, "EMBER")]
                .into_iter()
                .enumerate()
                .filter_map(move |(i, (layer, label))| {
                    show.then_some(Button {
                        action: Palette(layer),
                        label,
                        rect: [24.0 + 72.0 * i as f32, 90.0, 68.0, 28.0],
                    })
                });
            dock.chain(palettes)
        };
        dock
    }

    pub fn hit(&self) -> Option<Action> {
        let point = self.controls.pointer?;
        if !self.opts.hud {
            return None;
        }
        self.buttons().find(|b| b.contains(point)).map(|b| b.action)
    }

    pub fn over_divider(&self) -> bool {
        self.opts.hud
            && self.opts.mode == ViewMode::Split
            && self.controls.pointer.is_some_and(|[x, _]| {
                (x - self.controls.split * self.offscreen.width as f32).abs() < 12.0
            })
    }

    pub fn cursor(&self) -> CursorIcon {
        match self.controls.drag {
            Some(Drag::Orbit) => CursorIcon::Grabbing,
            Some(Drag::Divider) => CursorIcon::EwResize,
            None if self.hit().is_some() => CursorIcon::Pointer,
            None if self.over_divider() => CursorIcon::EwResize,
            None => CursorIcon::Grab,
        }
    }

    pub fn activate(&mut self, action: Action) {
        self.controls.drag = None;
        match action {
            Action::Mode(mode) => {
                self.opts.mode = mode;
                self.parity_dirty |= mode == ViewMode::Diff;
            }
            #[cfg(feature = "texture-rgba8")]
            Action::Palette(layer) => {
                if let Some(mesh) = self
                    .gallery
                    .scene
                    .get_mut::<vela::prelude::Mesh>(self.gallery.planet)
                {
                    mesh.base_map = Some(layer);
                }
            }
            Action::Pause => self.paused = !self.paused,
            Action::Reset => {
                self.camera_override = false;
                self.gallery.orbit = scene::DEFAULT_ORBIT;
                self.gallery.pitch = scene::DEFAULT_PITCH;
                self.gallery.zoom = scene::DEFAULT_ZOOM;
                self.controls.split = 0.5;
            }
        }
    }

    pub fn press(&mut self) {
        if let Some(action) = self.hit() {
            self.activate(action);
        } else if self.controls.pointer.is_some() {
            self.controls.drag = Some(if self.over_divider() {
                Drag::Divider
            } else {
                Drag::Orbit
            });
        }
    }

    pub fn move_pointer(&mut self, x: f32, y: f32) {
        let Some([px, py]) = self.controls.pointer.replace([x, y]) else {
            return;
        };
        match self.controls.drag {
            Some(Drag::Orbit) => {
                self.camera_override = false;
                let sensitivity = 4.0 / self.offscreen.height as f32;
                self.gallery.orbit = (self.gallery.orbit - (x - px) * sensitivity).rem_euclid(TAU);
                self.gallery.pitch =
                    (self.gallery.pitch + (y - py) * sensitivity).clamp(-1.54, 1.54);
            }
            Some(Drag::Divider) => {
                self.controls.split = (x / self.offscreen.width as f32).clamp(0.04, 0.96)
            }
            None => {}
        }
    }

    pub fn zoom(&mut self, steps: f32) {
        self.camera_override = false;
        self.gallery.zoom = (self.gallery.zoom * (-steps * 0.105).exp())
            .clamp(*scene::ZOOM_RANGE.start(), *scene::ZOOM_RANGE.end());
    }

    pub fn draw_controls(&mut self, width: u32, height: u32) -> std::fmt::Result {
        let (w, h) = (width as f32, height as f32);
        let accent = [90, 219, 206, 255];
        let muted = [96, 132, 157, 255];
        let white = [231, 239, 247, 255];
        let hover = self.hit();
        let buttons = self.buttons();
        let hud = &mut self.hud;
        hud.begin(width, height);
        if self.opts.mode == ViewMode::Split {
            let x = (w * self.controls.split).round();
            hud.rect([x, 0.0, 1.0, h], [130, 235, 224, 160]);
            hud.rect([x - 12.0, h * 0.5 - 13.0, 25.0, 26.0], [3, 7, 13, 240]);
            hud.text([x - 8.0, h * 0.5 - 4.0], 1.0, accent, "<>");
            hud.text([x - 44.0, 88.0], 1.0, white, "GLSL");
            hud.text([x + 12.0, 88.0], 1.0, white, "TSL");
        }
        if h > 200.0 {
            hud.rect([24.0, 24.0, 24.0, 2.0], accent);
            hud.text([56.0, 21.0], 1.0, accent, "VELA  /  SHADER LAB");
            hud.text([24.0, 40.0], 2.0, white, "AURELIA");
            hud.text([24.0, 66.0], 1.0, muted, "GAS GIANT   /   03 MOONS");
            let info = &mut self.controls.telemetry;
            info.clear();
            if self.time.frame > 1 {
                write!(info, "{:.0} FPS", self.frames.summary().fps)?;
            }
            if let Some(ms) = self.gpu_ms {
                write!(info, "  /  GPU {ms:.2} ms")?;
            }
            if w >= 540.0 {
                hud.text([w - 24.0 - info.len() as f32 * 8.0, 24.0], 1.0, white, info);
                info.clear();
                write!(
                    info,
                    "{:+.0} DEG  /  {:.2}x",
                    self.gallery.pitch.to_degrees(),
                    scene::DEFAULT_ZOOM / self.gallery.zoom
                )?;
                hud.text(
                    [w - 24.0 - info.len() as f32 * 8.0, 42.0],
                    1.0,
                    accent,
                    info,
                );
            }
            if w >= 600.0 {
                let hint = match self.opts.mode {
                    ViewMode::Diff => "|GLSL - TSL| x16    /    BLACK = MATCH",
                    ViewMode::Split => "DRAG DIVIDER TO COMPARE    /    DRAG SCENE TO ORBIT",
                    _ => "DRAG TO ORBIT    /    SCROLL TO ZOOM    /    H  HIDE UI",
                };
                hud.text(
                    [(w - hint.len() as f32 * 8.0) * 0.5, h - 78.0],
                    1.0,
                    muted,
                    hint,
                );
            }
            if matches!(self.opts.mode, ViewMode::Diff | ViewMode::Split)
                && w >= 800.0
                && let Some(p) = self.parity
            {
                info.clear();
                write!(
                    info,
                    "SAMPLE PSNR {}   /   MAX DELTA {}",
                    p.psnr(),
                    p.max_channel_diff
                )?;
                hud.text(
                    [(w - info.len() as f32 * 8.0) * 0.5, 24.0],
                    1.0,
                    white,
                    info,
                );
            }
        }
        for b in buttons {
            let active = match b.action {
                Action::Mode(mode) => mode == self.opts.mode,
                #[cfg(feature = "texture-rgba8")]
                Action::Palette(layer) => self
                    .gallery
                    .scene
                    .get::<vela::prelude::Mesh>(self.gallery.planet)
                    .is_some_and(|mesh| mesh.base_map == Some(layer)),
                _ => false,
            };
            let hot = hover == Some(b.action);
            let [x, y, bw, bh] = b.rect;
            hud.rect(
                b.rect,
                if active {
                    accent
                } else if hot {
                    [14, 35, 46, 255]
                } else {
                    [2, 5, 10, 236]
                },
            );
            if hot {
                hud.rect([x, y, bw, 2.0], white);
            }
            let scale = ((bw - 4.0) / (8.0 * b.label.len() as f32)).clamp(0.5, 1.0);
            hud.text(
                [
                    (x + bw * 0.5 - b.label.len() as f32 * 4.0 * scale).round(),
                    y + bh * 0.5 - 4.0,
                ],
                scale,
                if active { [1, 6, 11, 255] } else { white },
                b.label,
            );
        }
        Ok(())
    }
}
