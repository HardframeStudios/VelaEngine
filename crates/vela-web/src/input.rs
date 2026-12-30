//! Keys, mouse, fingers and the focus of a canvas, as [`Event`]s in the order they came.
//!
//! Listeners only queue. The host hands the queue to [`crate::WebApp::input`] right before
//! the frame, so an application never runs outside of it, and nothing is lost in between.
use crate::{
    Result, WebError,
    dom::{self, Listener},
    error::js_text,
    rest::Waker,
    touch::{TouchOptions, Touches},
};
use js_sys::{Function, Promise, Reflect};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
use vela::{
    glam::Vec2,
    input::{Actions, Control},
};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    Document, Element, Event as PageEvent, HtmlCanvasElement, KeyboardEvent, PointerEvent,
    WheelEvent, Window,
};

/// The on-screen stick as a gamepad, for [`Actions::axis`].
pub const TOUCH: usize = usize::MAX;
/// To the right.
pub const STICK_X: Control = Control::PadAxis(TOUCH, 0);
/// Forward.
pub const STICK_Y: Control = Control::PadAxis(TOUCH, 1);

macro_rules! keys {
    ($($name:ident)*) => {
        /// A place on the keyboard, whatever letter the layout puts there. The names are
        /// those of `KeyboardEvent.code` and of `winit::keyboard::KeyCode`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u32)]
        pub enum Key { $($name),* }
        impl Key {
            pub const ALL: &'static [Self] = &[$(Self::$name),*];
            pub fn from_code(code: &str) -> Option<Self> {
                match code { $(stringify!($name) => Some(Self::$name),)* _ => None }
            }
        }
    };
}
keys! {
    KeyA KeyB KeyC KeyD KeyE KeyF KeyG KeyH KeyI KeyJ KeyK KeyL KeyM KeyN KeyO KeyP KeyQ KeyR
    KeyS KeyT KeyU KeyV KeyW KeyX KeyY KeyZ
    Digit0 Digit1 Digit2 Digit3 Digit4 Digit5 Digit6 Digit7 Digit8 Digit9
    ArrowUp ArrowDown ArrowLeft ArrowRight Home End PageUp PageDown Insert Delete
    Space Enter Tab Escape Backspace CapsLock
    ShiftLeft ShiftRight ControlLeft ControlRight AltLeft AltRight MetaLeft MetaRight ContextMenu
    Minus Equal BracketLeft BracketRight Backslash Semicolon Quote Backquote Comma Period Slash
    IntlBackslash
    F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12
    Numpad0 Numpad1 Numpad2 Numpad3 Numpad4 Numpad5 Numpad6 Numpad7 Numpad8 Numpad9
    NumpadAdd NumpadSubtract NumpadMultiply NumpadDivide NumpadDecimal NumpadEnter
}
impl From<Key> for Control {
    fn from(key: Key) -> Self {
        Self::Key(key as u32)
    }
}
impl Key {
    /// Keys that scroll the page.
    pub fn scrolls(self) -> bool {
        use Key::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp, End, Home, PageDown, PageUp, Space};
        matches!(
            self,
            Space | ArrowUp | ArrowDown | ArrowLeft | ArrowRight | PageUp | PageDown | Home | End
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    Key {
        key: Key,
        down: bool,
    },
    /// 0 left, 1 right, 2 middle, 3 back, 4 forward. A tap of a finger is a quick 0.
    Button {
        button: u32,
        down: bool,
    },
    /// Where the mouse, or the finger that taps, is in the picture, in its pixels. `None`:
    /// it left the canvas, or is locked.
    Cursor(Option<Vec2>),
    /// Something looks around, in CSS pixels, `y` down: the locked mouse, the mouse with a
    /// button held, or a finger. A mouse that only passes by has [`Self::Cursor`] alone.
    Motion(Vec2),
    /// `y` up. Some wheels tell lines, others and trackpads pixels.
    WheelLines(Vec2),
    WheelPixels(Vec2),
    /// The on-screen stick: `x` to the right, `y` forward, at most 1 long.
    Stick(Vec2),
    /// The mouse was locked to the canvas, or let go: by Escape, by the page, by the browser.
    Locked(bool),
    /// The focus is gone. Everything held is up, and no release follows.
    Cancel,
}

impl Event {
    /// Pass the event on to bound actions. Call [`Actions::end_frame`] at the end of `update`.
    pub fn feed<A: Copy + Eq>(self, actions: &mut Actions<A>) {
        match self {
            Self::Key { key, down } => actions.feed(key, f32::from(u8::from(down))),
            Self::Button { button, down } => {
                actions.feed(Control::Mouse(button), f32::from(u8::from(down)));
            }
            Self::Cursor(at) => actions.cursor = at,
            Self::Motion(by) => {
                actions.feed(Control::MotionX, by.x);
                actions.feed(Control::MotionY, by.y);
            }
            Self::WheelLines(by) => {
                actions.feed_wheel_lines(by);
                actions.feed(Control::WheelX, by.x);
                actions.feed(Control::WheelY, by.y);
            }
            Self::WheelPixels(by) => {
                actions.feed_wheel_pixels(by);
                actions.feed(Control::WheelX, by.x);
                actions.feed(Control::WheelY, by.y);
            }
            Self::Stick(push) => {
                actions.feed(STICK_X, push.x);
                actions.feed(STICK_Y, push.y);
            }
            Self::Locked(_) => {}
            Self::Cancel => actions.cancel(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputOptions {
    /// A click of the mouse locks it to the canvas until Escape.
    pub lock_on_click: bool,
    /// Hear keys wherever the focus is, except in a text field. Otherwise only on the canvas.
    pub page_keys: bool,
    /// Take the wheel over the canvas away from the page.
    pub take_wheel: bool,
    pub touch: TouchOptions,
}

impl Default for InputOptions {
    fn default() -> Self {
        Self {
            lock_on_click: false,
            page_keys: true,
            take_wheel: true,
            touch: TouchOptions::default(),
        }
    }
}

/// Events queued at most: a page can stay without frames for long.
pub const MAX_QUEUE: usize = 1024;

/// What the listeners share.
pub struct Queue {
    pub canvas: HtmlCanvasElement,
    pub options: InputOptions,
    pub events: RefCell<Vec<Event>>,
    pub touches: RefCell<Touches>,
    pub keys: RefCell<Vec<Key>>,
    /// Bits of `PointerEvent.buttons` that are down.
    pub buttons: Cell<u16>,
    /// The mouse in CSS pixels, to tell how far it moves.
    pub mouse: Cell<Option<Vec2>>,
    pub locked: Cell<bool>,
    /// The page was hidden or without focus since the last frame.
    pub away: Cell<bool>,
    /// Has the host draw, for every event.
    pub waker: Waker,
}

impl Queue {
    pub fn push(&self, event: Event) {
        let mut events = self.events.borrow_mut();
        if let (Some(Event::Motion(sum)), Event::Motion(by)) = (events.last_mut(), event) {
            *sum += by;
        } else if events.len() < MAX_QUEUE {
            events.push(event);
        } else {
            // Too long without a frame to still mean anything. Leave nothing held.
            events.clear();
            events.push(Event::Cancel);
        }
        drop(events);
        self.waker.wake();
    }

    /// Let go of everything.
    pub fn cancel(&self) {
        self.events.borrow_mut().clear();
        self.touches.borrow_mut().fingers.clear();
        self.keys.borrow_mut().clear();
        self.buttons.set(0);
        self.mouse.set(None);
        self.away.set(true);
        self.push(Event::Cancel);
    }

    /// From CSS pixels to those of the picture.
    pub fn in_picture(&self, at: Vec2) -> Vec2 {
        let css = Vec2::new(
            self.canvas.client_width() as f32,
            self.canvas.client_height() as f32,
        );
        let picture = Vec2::new(self.canvas.width() as f32, self.canvas.height() as f32);
        at * picture / css.max(Vec2::ONE)
    }

    pub fn key(&self, event: &KeyboardEvent, down: bool) {
        let Some(key) = Key::from_code(&event.code()) else {
            return;
        };
        let held = self.keys.borrow().contains(&key);
        if !down {
            // macOS keeps the release of a key to itself while Command is held.
            if matches!(key, Key::MetaLeft | Key::MetaRight) {
                for key in self.keys.take() {
                    self.push(Event::Key { key, down: false });
                }
            } else if held {
                self.keys.borrow_mut().retain(|other| *other != key);
                self.push(Event::Key { key, down: false });
            }
            return;
        }
        let on_canvas = self.has_focus();
        if event.is_composing()
            || !(on_canvas || self.options.page_keys)
            || takes_key(event.target().as_ref(), key)
        {
            return;
        }
        if on_canvas && key.scrolls() && !(event.ctrl_key() || event.alt_key() || event.meta_key())
        {
            event.prevent_default();
        }
        if !held && !event.repeat() {
            self.keys.borrow_mut().push(key);
            self.push(Event::Key { key, down: true });
        }
    }

    pub fn has_focus(&self) -> bool {
        self.locked.get()
            || self.canvas.owner_document().is_some_and(|document| {
                document.active_element().as_ref() == Some(self.canvas.as_ref())
            })
    }

    /// Where the pointer is on the canvas, in CSS pixels.
    pub fn point(&self, event: &PointerEvent) -> Vec2 {
        let corner = self.canvas.get_bounding_client_rect();
        Vec2::new(
            (f64::from(event.client_x()) - corner.left()) as f32,
            (f64::from(event.client_y()) - corner.top()) as f32,
        )
    }

    pub fn pointer(&self, event: &PointerEvent, phase: Phase) {
        if event.pointer_type() == "touch" {
            self.finger(event, phase);
        } else {
            self.mouse(event, phase);
        }
    }

    pub fn finger(&self, event: &PointerEvent, phase: Phase) {
        let (id, at, time) = (event.pointer_id(), self.point(event), event.time_stamp());
        let mut touches = self.touches.borrow_mut();
        match phase {
            Phase::Down => touches.down(id, at, self.canvas.client_width() as f32, time),
            Phase::Move => {
                if let Some(event) = touches.moved(id, at) {
                    self.push(event);
                }
            }
            Phase::Up => {
                let (event, tap) = touches.up(id, time);
                if let Some(event) = event {
                    self.push(event);
                }
                if let Some(at) = tap {
                    self.push(Event::Cursor(Some(self.in_picture(at))));
                    for down in [true, false] {
                        self.push(Event::Button { button: 0, down });
                    }
                }
            }
            Phase::Cancel => {
                if let Some(event) = touches.cancel(id) {
                    self.push(event);
                }
            }
            Phase::Leave => {}
        }
    }

    pub fn mouse(&self, event: &PointerEvent, phase: Phase) {
        if self.locked.get() {
            let by = Vec2::new(event.movement_x() as f32, event.movement_y() as f32);
            if by != Vec2::ZERO && matches!(phase, Phase::Move) {
                self.push(Event::Motion(by));
            }
        } else if matches!(phase, Phase::Leave | Phase::Cancel) {
            self.mouse.set(None);
            self.push(Event::Cursor(None));
        } else {
            let at = self.point(event);
            if let Some(before) = self.mouse.replace(Some(at))
                && before != at
                && self.buttons.get() != 0
            {
                self.push(Event::Motion(at - before));
            }
            self.push(Event::Cursor(Some(self.in_picture(at))));
        }
        // Only the first button of several has events of its own, the mask has them all.
        let now = if matches!(phase, Phase::Cancel) {
            0
        } else {
            event.buttons()
        };
        let changed = self.buttons.replace(now) ^ now;
        for button in (0..u16::BITS).filter(|button| changed >> button & 1 == 1) {
            self.push(Event::Button {
                button,
                down: now >> button & 1 == 1,
            });
        }
    }

    pub fn wheel(&self, event: &WheelEvent) {
        // Down is positive in a page.
        let by = Vec2::new(event.delta_x() as f32, -event.delta_y() as f32);
        self.push(match event.delta_mode() {
            WheelEvent::DOM_DELTA_PIXEL => Event::WheelPixels(by),
            WheelEvent::DOM_DELTA_LINE => Event::WheelLines(by),
            _ => Event::WheelPixels(by * self.canvas.client_height() as f32),
        });
    }
}

/// Whether the element under the focus needs the key itself.
pub fn takes_key(target: Option<&web_sys::EventTarget>, key: Key) -> bool {
    let Some(element) = target.and_then(|target| target.dyn_ref::<Element>()) else {
        return false;
    };
    let within = |selector| element.closest(selector).ok().flatten().is_some();
    within("input,textarea,select,[contenteditable]:not([contenteditable=false])")
        || (matches!(key, Key::Space | Key::Enter)
            && within("button,a[href],summary,[role=button]"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Down,
    Move,
    Up,
    Cancel,
    Leave,
}

/// The listeners of one canvas. Dropping it removes them and lets the mouse go.
pub struct Input {
    pub queue: Rc<Queue>,
    pub listeners: Vec<Listener>,
}

/// What a finger or a focused canvas would otherwise do to the page.
pub const CANVAS_STYLE: [(&str, &str); 5] = [
    ("touch-action", "none"),
    ("user-select", "none"),
    ("-webkit-user-select", "none"),
    ("-webkit-touch-callout", "none"),
    ("outline", "none"),
];

impl Input {
    pub fn listen(canvas: &HtmlCanvasElement, options: InputOptions) -> Result<Self> {
        for (name, value) in CANVAS_STYLE {
            canvas
                .style()
                .set_property(name, value)
                .map_err(WebError::js)?;
        }
        if !canvas.has_attribute("tabindex") {
            canvas.set_tab_index(0);
        }
        let queue = Rc::new(Queue {
            canvas: canvas.clone(),
            events: RefCell::new(Vec::with_capacity(64)),
            touches: RefCell::new(Touches::new(options.touch)),
            options,
            keys: RefCell::new(Vec::with_capacity(8)),
            buttons: Cell::new(0),
            mouse: Cell::new(None),
            locked: Cell::new(false),
            away: Cell::new(false),
            waker: Waker::default(),
        });
        let window: Window = dom::window()?;
        let document: Document = dom::document()?;
        let mut listeners = Vec::with_capacity(16);
        let pointers = [
            ("pointerdown", Phase::Down),
            ("pointermove", Phase::Move),
            ("pointerup", Phase::Up),
            ("pointercancel", Phase::Cancel),
            ("pointerleave", Phase::Leave),
        ];
        for (name, phase) in pointers {
            let queue = Rc::clone(&queue);
            listeners.push(Listener::new(canvas, name, move |event: PointerEvent| {
                if phase == Phase::Down {
                    press(&queue, &event);
                }
                queue.pointer(&event, phase);
            })?);
        }
        for (name, down) in [("keydown", true), ("keyup", false)] {
            let queue = Rc::clone(&queue);
            listeners.push(Listener::new(
                &window,
                name,
                move |event: KeyboardEvent| {
                    queue.key(&event, down);
                },
            )?);
        }
        if options.take_wheel {
            let queue = Rc::clone(&queue);
            listeners.push(Listener::new(canvas, "wheel", move |event: WheelEvent| {
                event.prevent_default();
                queue.wheel(&event);
            })?);
        }
        listeners.push(Listener::new(canvas, "contextmenu", |event: PageEvent| {
            event.prevent_default();
        })?);
        for (target, name) in [
            (window.as_ref() as &web_sys::EventTarget, "blur"),
            (window.as_ref(), "pagehide"),
            (document.as_ref(), "visibilitychange"),
        ] {
            let queue = Rc::clone(&queue);
            listeners.push(Listener::new(target, name, move |_: PageEvent| {
                queue.cancel();
            })?);
        }
        for name in ["pointerlockchange", "pointerlockerror"] {
            let (queue, page) = (Rc::clone(&queue), document.clone());
            listeners.push(Listener::new(&document, name, move |_: PageEvent| {
                let locked = page.pointer_lock_element().as_ref() == Some(queue.canvas.as_ref());
                // A refusal changes nothing: a drag that has begun goes on.
                if queue.locked.replace(locked) != locked {
                    queue.mouse.set(None);
                    queue.push(Event::Cursor(None));
                    queue.push(Event::Locked(locked));
                }
            })?);
        }
        Ok(Self { queue, listeners })
    }

    /// The events since the last call.
    pub fn take(&self) -> Vec<Event> {
        self.queue.events.take()
    }

    /// Give the emptied list back, to keep its memory.
    pub fn reuse(&self, mut events: Vec<Event>) {
        events.clear();
        let mut queue = self.queue.events.borrow_mut();
        if queue.is_empty() {
            *queue = events;
        }
    }

    pub fn is_locked(&self) -> bool {
        self.queue.locked.get()
    }

    /// Ask to lock the mouse. Browsers agree only shortly after a click or a key, and not
    /// right after Escape. The answer is [`Event::Locked`], a refusal has none.
    pub fn lock(&self) {
        lock_pointer(&self.queue.canvas);
    }

    pub fn unlock(&self) {
        if let Some(document) = self.queue.canvas.owner_document()
            && self.is_locked()
        {
            document.exit_pointer_lock();
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        self.unlock();
    }
}

/// What a press does besides being an event: take the focus, follow the pointer outside.
pub fn press(queue: &Queue, event: &PointerEvent) {
    // Fails for an event that a script made up.
    let _ = queue.canvas.set_pointer_capture(event.pointer_id());
    let options = web_sys::FocusOptions::new();
    options.set_prevent_scroll(true);
    // Fails only for elements that cannot have the focus.
    let _ = queue.canvas.focus_with_options(&options);
    if queue.options.lock_on_click
        && !queue.locked.get()
        && event.pointer_type() == "mouse"
        && event.button() == 0
    {
        lock_pointer(&queue.canvas);
    }
}

/// Newer browsers answer with a promise. An unheard refusal would count as an error of the page.
pub fn lock_pointer(canvas: &HtmlCanvasElement) {
    let asked = Reflect::get(canvas, &"requestPointerLock".into())
        .and_then(|ask| ask.dyn_into::<Function>())
        .and_then(|ask| ask.call0(canvas));
    if let Ok(promise) = asked.and_then(|answer| answer.dyn_into::<Promise>()) {
        spawn_local(async move {
            if let Err(error) = JsFuture::from(promise).await {
                let text = format!("Vela: the mouse was not locked: {}", js_text(&error));
                web_sys::console::debug_1(&JsValue::from(text));
            }
        });
    }
}
