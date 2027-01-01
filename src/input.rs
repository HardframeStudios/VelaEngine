//! Per-player actions. Feed events as they arrive, read actions in the simulation,
//! then call `end_frame` once after all consumers (not once per fixed substep).
#[cfg(feature = "ui")]
use crate::ui::PointerTransition;
use glam::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Key(u32),
    Mouse(u32),
    MotionX,
    MotionY,
    WheelX,
    WheelY,
    PadButton(usize, u16),
    PadAxis(usize, u16),
}
impl Control {
    pub fn relative(self) -> bool {
        matches!(
            self,
            Self::MotionX | Self::MotionY | Self::WheelX | Self::WheelY
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub control: Control,
    pub scale: f32,
    pub dead_zone: f32,
    pub raw: f32,
}
impl Binding {
    #[inline]
    pub fn value(self) -> f32 {
        if self.control.relative() {
            return (self.raw * self.scale).clamp(f32::MIN, f32::MAX);
        }
        if self.dead_zone == 0. {
            return self.raw.clamp(-1., 1.) * self.scale;
        }
        let magnitude = (self.raw.abs().min(1.) - self.dead_zone).max(0.) / (1. - self.dead_zone);
        magnitude.copysign(self.raw) * self.scale
    }
}
#[derive(Default, Clone, Copy, Debug)]
pub struct State {
    pub value: f32,
    /// Both edges may be true for a quick tap between simulation ticks.
    pub pressed: bool,
    pub released: bool,
    /// Pointer edges exclude relative motion and synthetic state changes.
    #[cfg(feature = "ui")]
    pub pointer_pressed: bool,
    #[cfg(feature = "ui")]
    pub pointer_released: bool,
    #[cfg(feature = "ui")]
    pub pressed_at: Option<Vec2>,
    #[cfg(feature = "ui")]
    pub released_at: Option<Vec2>,
}
impl State {
    pub fn down(self) -> bool {
        self.value != 0.
    }
}

pub struct Action<A> {
    pub id: A,
    pub bindings: Vec<Binding>,
    pub state: State,
    #[cfg(feature = "ui")]
    pub pointer_down: bool,
    #[cfg(feature = "ui")]
    pub transitions: Vec<PointerTransition>,
}
impl<A> Action<A> {
    /// Recompose after a binding change or device removal, not a physical edge.
    pub fn refresh(&mut self) {
        self.update(None, false);
    }
    pub fn refresh_at(&mut self, cursor: Option<Vec2>) {
        self.update(cursor, true);
    }
    /// Strongest positive and negative sources cancel. Pointer gestures use
    /// only persistent controls, even on actions also bound to wheel or motion.
    #[inline]
    pub fn update(&mut self, _cursor: Option<Vec2>, physical: bool) {
        let was = self.state.down();
        let (value, _held) = if let [binding] = self.bindings.as_slice() {
            let v = binding.value();
            (v, v != 0. && !binding.control.relative())
        } else {
            let (mut lo, mut hi) = (0_f32, 0_f32);
            let (mut button_lo, mut button_hi) = (0_f32, 0_f32);
            for b in &self.bindings {
                let v = b.value();
                lo = lo.min(v);
                hi = hi.max(v);
                if cfg!(feature = "ui") && !b.control.relative() {
                    button_lo = button_lo.min(v);
                    button_hi = button_hi.max(v);
                }
            }
            (lo + hi, button_lo + button_hi != 0.)
        };
        self.state.value = value;
        self.state.pressed |= physical && !was && self.state.down();
        self.state.released |= was && !self.state.down();
        #[cfg(feature = "ui")]
        if self.pointer_down != _held {
            self.pointer_down = _held;
            let point = _cursor.map(|p| p.to_array());
            self.transitions.push(if !physical {
                PointerTransition::Cancel
            } else if _held {
                self.state.pointer_pressed = true;
                self.state.pressed_at = _cursor;
                PointerTransition::Press(point)
            } else {
                self.state.pointer_released = true;
                self.state.released_at = _cursor;
                PointerTransition::Release(point)
            });
        }
    }
}

pub struct Actions<A> {
    pub actions: Vec<Action<A>>,
    pub cursor: Option<Vec2>,
    pub cancelled: bool,
    /// Accumulated line-detent scroll delta for the current frame (`positive y` = up).
    pub wheel_lines: Vec2,
    /// Accumulated physical-pixel scroll delta for the current frame (`positive y` = up).
    pub wheel_pixels: Vec2,
}
impl<A> Default for Actions<A> {
    fn default() -> Self {
        Self {
            actions: Vec::with_capacity(16),
            cursor: None,
            cancelled: false,
            wheel_lines: Vec2::ZERO,
            wheel_pixels: Vec2::ZERO,
        }
    }
}
impl<A: Copy + Eq> Actions<A> {
    pub fn bind(&mut self, id: A, control: impl Into<Control>) -> &mut Self {
        self.axis(id, control, 1., 0.)
    }
    /// Use a negative scale to invert an axis or bind a negative direction.
    pub fn axis(
        &mut self,
        id: A,
        control: impl Into<Control>,
        scale: f32,
        dead_zone: f32,
    ) -> &mut Self {
        if !scale.is_finite() || !(0. ..1.).contains(&dead_zone) {
            return self;
        }
        let control = control.into();
        let action = match self.actions.iter_mut().find(|a| a.id == id) {
            Some(a) => a,
            None => self.actions.push_mut(Action {
                id,
                bindings: Vec::with_capacity(3),
                state: State::default(),
                #[cfg(feature = "ui")]
                pointer_down: false,
                #[cfg(feature = "ui")]
                transitions: Vec::with_capacity(2),
            }),
        };
        if let Some(b) = action.bindings.iter_mut().find(|b| b.control == control) {
            b.scale = scale;
            b.dead_zone = dead_zone;
            action.refresh();
        } else {
            action.bindings.push(Binding {
                control,
                scale,
                dead_zone,
                raw: 0.,
            });
        }
        self
    }
    pub fn unbind(&mut self, id: A, control: impl Into<Control>) -> &mut Self {
        let control = control.into();
        if let Some(a) = self.actions.iter_mut().find(|a| a.id == id) {
            a.bindings.retain(|b| b.control != control);
            a.refresh();
        }
        self
    }
    /// Replace all sources. A newly mapped control waits for its next sample.
    pub fn remap(&mut self, id: A, control: impl Into<Control>) -> &mut Self {
        if let Some(a) = self.actions.iter_mut().find(|a| a.id == id) {
            a.bindings.clear();
            a.refresh();
        }
        self.bind(id, control)
    }
    pub fn state(&self, id: A) -> State {
        self.actions
            .iter()
            .find(|a| a.id == id)
            .map(|a| a.state)
            .unwrap_or_default()
    }
    pub fn direction(&self, x: A, y: A) -> Vec2 {
        let v = Vec2::new(self.state(x).value, self.state(y).value);
        let squared = v.length_squared();
        if squared <= 1. {
            v
        } else if squared.is_finite() {
            v * squared.sqrt().recip()
        } else {
            // Even finite components can overflow when squared.
            (v / v.abs().max_element()).normalize_or_zero()
        }
    }
    /// Map the menu's four actions once per frame. Focus loss cancels capture.
    #[cfg(feature = "ui")]
    #[inline]
    pub fn ui_input(&self, pointer: A, previous: A, next: A, accept: A) -> crate::ui::UiInput<'_> {
        let action = self.actions.iter().find(|a| a.id == pointer);
        let click = action.map(|a| a.state).unwrap_or_default();
        crate::ui::UiInput {
            pointer: self.cursor.map(|p| p.to_array()),
            transitions: action.map_or(&[], |a| &a.transitions),
            pressed: click.pointer_pressed,
            released: click.pointer_released,
            pressed_at: click.pressed_at.map(|p| p.to_array()),
            released_at: click.released_at.map(|p| p.to_array()),
            navigate: i32::from(self.state(next).pressed) - i32::from(self.state(previous).pressed),
            accept: self.state(accept).pressed,
            cancel: self.cancelled,
            scroll_lines: self.wheel_lines.to_array(),
            scroll_pixels: self.wheel_pixels.to_array(),
        }
    }
    /// Accumulate a line-detent wheel scroll delta (e.g. mouse wheel) for the current frame.
    #[inline]
    pub fn feed_wheel_lines(&mut self, delta: Vec2) {
        if delta.x.is_finite() && delta.y.is_finite() {
            self.wheel_lines += delta;
        }
    }
    /// Accumulate a physical-pixel wheel scroll delta (e.g. trackpad) for the current frame.
    #[inline]
    pub fn feed_wheel_pixels(&mut self, delta: Vec2) {
        if delta.x.is_finite() && delta.y.is_finite() {
            self.wheel_pixels += delta;
        }
    }
    #[inline]
    pub fn feed(&mut self, control: impl Into<Control>, value: f32) {
        let control = control.into();
        if !value.is_finite() {
            return;
        }
        for a in &mut self.actions {
            if let Some(b) = a.bindings.iter_mut().find(|b| b.control == control) {
                b.raw = if control.relative() {
                    (b.raw + value).clamp(f32::MIN, f32::MAX)
                } else {
                    value
                };
                a.refresh_at(self.cursor);
            }
        }
    }
    pub fn disconnect(&mut self, pad: usize) {
        for a in &mut self.actions {
            for b in &mut a.bindings {
                if matches!(b.control, Control::PadButton(p, _) | Control::PadAxis(p, _) if p == pad)
                {
                    b.raw = 0.;
                }
            }
            a.refresh();
        }
    }
    /// Focus loss cancels gestures; don't turn it into a click on release.
    pub fn cancel(&mut self) {
        self.cancelled = true;
        self.cursor = None;
        self.wheel_lines = Vec2::ZERO;
        self.wheel_pixels = Vec2::ZERO;
        for a in &mut self.actions {
            for b in &mut a.bindings {
                b.raw = 0.;
            }
            a.state = State::default();
            #[cfg(feature = "ui")]
            {
                a.pointer_down = false;
                a.transitions.clear();
            }
        }
    }
    pub fn end_frame(&mut self) {
        self.cancelled = false;
        self.wheel_lines = Vec2::ZERO;
        self.wheel_pixels = Vec2::ZERO;
        for a in &mut self.actions {
            // Held buttons and absolute axes keep their composed value.
            let mut changed = false;
            for b in &mut a.bindings {
                if b.control.relative() && b.raw != 0. {
                    b.raw = 0.;
                    changed = true;
                }
            }
            if changed {
                a.refresh();
            }
            #[cfg(feature = "ui")]
            a.transitions.clear();
            a.state = State {
                value: a.state.value,
                ..State::default()
            };
        }
    }
}

#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
pub mod desktop {
    use super::*;
    use crate::winit::{
        event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
        keyboard::{KeyCode, PhysicalKey},
    };
    impl From<KeyCode> for Control {
        fn from(key: KeyCode) -> Self {
            Self::Key(key as u32)
        }
    }
    impl From<MouseButton> for Control {
        fn from(button: MouseButton) -> Self {
            Self::Mouse(match button {
                MouseButton::Left => 0,
                MouseButton::Right => 1,
                MouseButton::Middle => 2,
                MouseButton::Back => 3,
                MouseButton::Forward => 4,
                MouseButton::Other(id) => u32::from(id) + 5,
            })
        }
    }
    impl<A: Copy + Eq> Actions<A> {
        /// Focus restoration replays held keys on some platforms. Neither
        /// those presses nor synthetic focus-loss releases are user gestures.
        pub fn keyboard_input(
            &mut self,
            key: PhysicalKey,
            state: ElementState,
            repeat: bool,
            is_synthetic: bool,
        ) {
            if !is_synthetic
                && !repeat
                && let PhysicalKey::Code(code) = key
            {
                self.feed(code, u8::from(state.is_pressed()) as f32);
            }
        }

        pub fn window_event(&mut self, event: &WindowEvent) {
            match event {
                WindowEvent::KeyboardInput {
                    event,
                    is_synthetic,
                    ..
                } => {
                    self.keyboard_input(
                        event.physical_key,
                        event.state,
                        event.repeat,
                        *is_synthetic,
                    );
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    self.feed(*button, u8::from(state.is_pressed()) as f32)
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let p = Vec2::new(position.x as f32, position.y as f32);
                    if let Some(old) = self.cursor.replace(p) {
                        self.feed(Control::MotionX, p.x - old.x);
                        self.feed(Control::MotionY, p.y - old.y);
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let (x, y) = match delta {
                        MouseScrollDelta::LineDelta(x, y) => {
                            self.feed_wheel_lines(Vec2::new(*x, *y));
                            (*x, *y)
                        }
                        MouseScrollDelta::PixelDelta(p) => {
                            let (px, py) = (p.x as f32, p.y as f32);
                            self.feed_wheel_pixels(Vec2::new(px, py));
                            (px, py)
                        }
                    };
                    self.feed(Control::WheelX, x);
                    self.feed(Control::WheelY, y);
                }
                WindowEvent::CursorLeft { .. } => self.cursor = None,
                WindowEvent::Focused(false) => self.cancel(),
                _ => (),
            }
        }
    }
}

#[cfg(all(
    feature = "gamepad",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
pub mod gamepad {
    use super::*;
    pub use gilrs::{Axis, Button, Event, EventType, Gilrs};
    impl From<(usize, Button)> for Control {
        fn from((id, button): (usize, Button)) -> Self {
            Self::PadButton(id, button as u16)
        }
    }
    impl From<(usize, Axis)> for Control {
        fn from((id, axis): (usize, Axis)) -> Self {
            Self::PadAxis(id, axis as u16)
        }
    }
    impl<A: Copy + Eq> Actions<A> {
        pub fn gamepad_event(&mut self, event: Event) {
            self.gamepad_input(usize::from(event.id), event.event);
        }
        /// Both digital and analog buttons emit values. Threshold edges
        /// would inject a spurious zero while a trigger is still held.
        pub fn gamepad_input(&mut self, id: usize, event: EventType) {
            match event {
                EventType::ButtonChanged(b, value, _) => self.feed((id, b), value),
                EventType::AxisChanged(axis, value, _) => self.feed((id, axis), value),
                EventType::Disconnected => self.disconnect(id),
                _ => (),
            }
        }
    }
}

/// Axis-free trackball/arcball orbit camera helper (no world-up pole).
pub struct OrbitRig;
impl OrbitRig {
    /// Convert screen-space pixel drag to local Euler rotation angles.
    /// One viewport height equals a half-turn (`PI` radians).
    #[inline]
    pub fn drag(delta: glam::Vec2, height: u32, roll: bool) -> glam::Vec3 {
        let d = delta * (std::f32::consts::PI / height.max(1) as f32);
        if roll {
            glam::Vec3::Z * d.x
        } else {
            glam::Vec3::new(-d.y, -d.x, 0.)
        }
    }

    /// Rotate `camera` and its offset together around `pivot`, clamping radius to `[min_dist, max_dist]`.
    #[inline]
    pub fn apply(
        camera: &mut crate::scene::Transform,
        pivot: glam::Vec3,
        angles: glam::Vec3,
        zoom: f32,
        min_dist: f32,
        max_dist: f32,
    ) {
        let offset = camera.position - pivot;
        let distance = (offset.length() * zoom.exp()).clamp(min_dist, max_dist);
        let rotation = glam::Quat::from_scaled_axis(camera.rotation * angles);
        camera.position = pivot + (rotation * offset).normalize_or_zero() * distance;
        camera.rotation = (rotation * camera.rotation).normalize();
    }
}

/// Reusable mouse-orbit + wheel-zoom + keyboard router for desktop previews.
#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
#[derive(Default)]
pub struct OrbitInput {
    pub cursor: Option<glam::Vec2>,
    pub drag: Option<crate::winit::event::MouseButton>,
}

#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
#[derive(Clone, Copy, Debug)]
pub enum OrbitEvent {
    Orbit { angles: glam::Vec3, zoom: f32 },
    Key(crate::winit::keyboard::KeyCode),
    Exit,
}

#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
impl OrbitInput {
    /// Consume a `winit::event::WindowEvent` and emit at most one high-level [`OrbitEvent`].
    pub fn handle(
        &mut self,
        event: &crate::winit::event::WindowEvent,
        height: u32,
    ) -> Option<OrbitEvent> {
        use crate::winit::{
            event::{MouseButton, MouseScrollDelta, WindowEvent},
            keyboard::{KeyCode, PhysicalKey},
        };
        match event {
            WindowEvent::MouseInput {
                state,
                button: button @ (MouseButton::Left | MouseButton::Right),
                ..
            } => {
                if state.is_pressed() {
                    self.drag = Some(*button);
                } else if self.drag == Some(*button) {
                    self.drag = None;
                }
                None
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = glam::Vec2::new(position.x as f32, position.y as f32);
                if let (Some(last), Some(button)) = (self.cursor.replace(pos), self.drag) {
                    let angles = OrbitRig::drag(pos - last, height, button == MouseButton::Right);
                    return Some(OrbitEvent::Orbit { angles, zoom: 0. });
                }
                None
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                self.cursor = None;
                self.drag = None;
                None
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.002,
                };
                Some(OrbitEvent::Orbit {
                    angles: glam::Vec3::ZERO,
                    zoom: -amount,
                })
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if code == KeyCode::Escape {
                        return Some(OrbitEvent::Exit);
                    }
                    if !event.repeat
                        || matches!(
                            code,
                            KeyCode::ArrowUp
                                | KeyCode::ArrowDown
                                | KeyCode::ArrowLeft
                                | KeyCode::ArrowRight
                                | KeyCode::Equal
                                | KeyCode::Minus
                        )
                    {
                        return Some(OrbitEvent::Key(code));
                    }
                }
                None
            }
            _ => None,
        }
    }
}
