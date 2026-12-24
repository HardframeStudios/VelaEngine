//! Declarative, controlled components (`ui-kit` in the engine, `kit` here).
//! Pass props into ordinary functions, return `impl View<Message>`, and reduce
//! the event after rendering. No hooks, global IDs, captured callbacks or boxed
//! children. Use a unique, stable message per mounted control, including lists.
//! With `vela::prelude::*` use `kit::row`, `kit::button`, etc. to distinguish
//! these owned children from the basic borrowed-slice API.
//!
//! - Layout: `row`, `column`, `card`, `spacer`, `divider`, `layers`, `dialog`,
//!   `scroll_y`, `selectable_row`, `table`.
//! - Typography and status: `heading`, `text`, `caption`, `badge`, `keycap`,
//!   `avatar`, `meter`, `progress`.
//! - Actions and choices: `button`, `primary`, `checkbox`, `switch`, `chip`,
//!   `disclosure`, `swatch`, `tabs` + `tab`, `radio_group` + `radio`.
//! - Input: `slider` emits a normalized `Change`; `field` emits `Edit` for
//!   `Editor::apply`; `canvas_drag` emits `Drag`; `scroll_y` emits `Scroll`.
//! - Graphics: `canvas` / `canvas_drag` with `Surface::paint_with`, `image` for
//!   registered HUD textures; `charts` adds `bars`, `sparkline` and `waveform`.
//! - Editor widgets (`feature = "editor"`, engine: `ui-editor`): anchored
//!   grouped `dropdown_trigger` + `dropdown_popup`, bounded `virtual_list`,
//!   and sRGB/linear `color_input` + `ColorEditor`.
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

#[cfg(feature = "editor")]
pub mod color;
pub mod components;
#[cfg(feature = "editor")]
pub mod dropdown;
pub mod interaction;
pub mod layout;
#[cfg(feature = "editor")]
pub mod list;
pub mod paint;
pub mod scroll;
pub mod table;

#[cfg(feature = "editor")]
pub use color::*;
pub use components::*;
#[cfg(feature = "editor")]
pub use dropdown::*;
pub use interaction::*;
pub use layout::*;
#[cfg(feature = "editor")]
pub use list::*;
pub use paint::*;
pub use scroll::*;
pub use table::*;
