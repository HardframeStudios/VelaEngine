//! Pointer routing for the shader lab: the `vela::ui` dock (see `hud.rs`)
//! owns button hit tests, everything else orbits the camera or drags the
//! split divider. Keys and clicks both end in [`ShaderLab::activate`].
use crate::{ShaderLab, ViewMode, scene};
use std::f32::consts::TAU;
use vela::{
    input::Actions,
    ui::Ui,
    winit::{event::MouseButton, keyboard::KeyCode, window::CursorIcon},
};

/// Lab commands shared by keyboard shortcuts and dock buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Mode(ViewMode),
    #[cfg(feature = "texture-rgba8")]
    Palette(u32),
    Pause,
    Reset,
}

/// Pointer and menu actions fed from window events into `Actions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

#[derive(Clone, Copy, Debug)]
pub enum Drag {
    Orbit,
    Divider,
}

pub struct Controls {
    pub feedback: crate::feedback::Feedback,
    pub pointer: Option<[f32; 2]>,
    pub drag: Option<Drag>,
    pub split: f32,
    /// Native winit → UI bridge; consumed once per frame by the HUD.
    pub actions: Actions<Pointer>,
    /// Bottom mode dock.
    pub dock: Ui<Action>,
    /// Planet band selector shown in texture mode.
    pub maps: Ui<Action>,
    /// Passive readouts; kept apart so they never clear dock focus.
    pub panels: Ui<Action>,
    /// Reused readout strings, formatted in place every frame.
    pub slots: [String; 12],
}

impl Default for Controls {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, KeyCode::PageUp)
            .bind(Pointer::Next, KeyCode::PageDown)
            .bind(Pointer::Accept, KeyCode::Enter);
        let themed = vela::hud_kit::chrome::ui::<Action>;
        Self {
            pointer: None,
            drag: None,
            split: 0.5,
            actions,
            feedback: Default::default(),
            dock: themed(),
            maps: themed(),
            panels: themed(),
            slots: std::array::from_fn(|_| String::with_capacity(48)),
        }
    }
}

impl ShaderLab {
    /// True while the pointer rests on a HUD button (from the last layout).
    pub fn over_hud(&self) -> bool {
        self.opts.hud
            && self.controls.pointer.is_some_and(|p| {
                vela::ui::hit_test(&self.controls.dock.buttons, p).is_some()
                    || vela::ui::hit_test(&self.controls.maps.buttons, p).is_some()
            })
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
            None if self.over_hud() => CursorIcon::Pointer,
            None if self.over_divider() => CursorIcon::EwResize,
            None => CursorIcon::Grab,
        }
    }

    pub fn activate(&mut self, action: Action) {
        self.controls.feedback.click();
        self.controls.drag = None;
        match action {
            Action::Mode(mode) => {
                self.opts.mode = mode;
                self.parity_dirty |= mode == ViewMode::Diff;
                // Keyboard focus follows the selected tab, whichever input chose it.
                self.controls.dock.focus = Some(action);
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
                self.controls.maps.focus = Some(action);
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

    /// Left press: buttons are resolved by the dock `Ui` on release, so a
    /// press over the HUD never starts an orbit or divider drag.
    pub fn press(&mut self) {
        if self.over_hud() || self.controls.pointer.is_none() {
            return;
        }
        self.controls.drag = Some(if self.over_divider() {
            Drag::Divider
        } else {
            Drag::Orbit
        });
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
}
