//! Declarative, controlled components (`ui-kit` in the engine, `kit` here).
//! Pass props into ordinary functions, return `impl View<Message>`, and reduce
//! the event after rendering. No hooks, global IDs, captured callbacks or boxed
//! children. Use a unique, stable message per mounted control, including lists.
//! With `vela::prelude::*` use `kit::row`, `kit::button`, etc. to distinguish
//! these owned children from the basic borrowed-slice API.
//!
//! - Layout: `row`, `column`, `card`, `spacer`, `divider`, `layers`, `dialog`.
//! - Typography and status: `heading`, `text`, `caption`, `badge`, `keycap`,
//!   `avatar`, `meter`, `progress`.
//! - Actions and choices: `button`, `primary`, `checkbox`, `switch`, `chip`,
//!   `disclosure`, `swatch`, `tabs` + `tab`, `radio_group` + `radio`.
//! - Input: `slider` emits a normalized `Change`; `field` emits `Edit` for
//!   `Editor::apply`. Use `Input` to supply editing and keyboard commands.
//! - Graphics: `canvas` with `Surface::paint_with`; `charts` adds `bars`,
//!   `sparkline` and `waveform` over normalized samples.
//!
//! ```
//! use vela_ui::{UiInput, kit::*};
//! #[derive(Clone, Copy, PartialEq, Eq, Debug)]
//! enum Msg { Mute, Gain, Preset(u8) }
//! fn mixer(muted: bool, gain: f32) -> impl View<Msg> {
//!     card((
//!         row((heading("Mixer"), spacer(), badge("LIVE"))),
//!         switch("Mute", muted, Msg::Mute),
//!         slider(gain, Msg::Gain).disabled(muted),
//!         (!muted).then(|| caption("Choose a preset")),
//!         row(each(["Air", "Dust"].into_iter().enumerate().map(|(i, name)|
//!             button(name, Msg::Preset(i as u8))))),
//!     )).width(320.)
//! }
//! let mut screen = Surface::default(); // keep across frames
//! let mut muted = false;
//! screen.build([0., 0., 400., 300.], mixer(muted, 0.75));
//! let input = UiInput { accept: true, ..Default::default() };
//! if let Some(Event::Click(Msg::Mute)) = screen.update(input) { muted = !muted; }
//! assert!(muted);
//! // In a render pass, combine build, update and paint:
//! // screen.show(hud, viewport, input, mixer(muted, gain));
//! ```
//!
//! Containers accept a tuple, array, `Option`, or `each(iterator)`. A view can
//! emit siblings (a fragment). Rows center children vertically; columns stretch
//! them horizontally. Sizes are minimums. `grow` shares extra main-axis space;
//! `align` sets the cross axis. A viewport smaller than the intrinsic layout
//! scales the whole view, including its hit targets, down to fit.

pub mod components;
pub mod interaction;
pub mod layout;
pub mod paint;
pub use components::*;
pub use interaction::*;
pub use layout::*;
pub use paint::*;
