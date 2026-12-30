//! Runs a Vela application on a `<canvas>` with WebGPU.
//!
//! [`Host::start`] opens the device, loads the application, compiles what its first frame
//! needs without blocking the page, and draws once per animation frame from then on, or only
//! when something changes if the application says so ([`WebApp::rests`]). It passes on what keys, mouse and fingers do, and starts over when the device is lost. The
//! application implements [`WebApp`] and has no canvas, device or event code of its own.
//!
//! ```ignore
//! struct Room;
//! impl WebApp for Room {
//!     fn update(&mut self, _: &mut Context, _: &Frame) -> Result<()> { Ok(()) }
//! }
//!
//! #[wasm_bindgen]
//! pub async fn open(canvas: HtmlCanvasElement) -> Result<Page, JsValue> {
//!     let host = Host::start(canvas, Options::default(), async |context| {
//!         let room = fetch::asset("room.vela").await?;
//!         room.instantiate(&mut context.app.world.scene)?;
//!         Ok(Room)
//!     });
//!     Ok(Page(host.await?))
//! }
//! ```
//!
//! `examples/web` is a complete application.
#![cfg(target_arch = "wasm32")]

pub mod ahead;
pub mod dom;
pub mod error;
pub mod fetch;
pub mod flight;
pub mod gpu;
pub mod host;
pub mod input;
#[cfg(feature = "devtools")]
pub mod panel;
pub mod rest;
pub mod restore;
pub mod size;
pub mod touch;

pub use error::{Result, WebError};
pub use fetch::Loading;
pub use gpu::Gpu;
pub use host::{Context, Frame, Host, Options, Stats, WebApp};
pub use input::{Event, Input, Key};
pub use rest::Waker;
pub use vela;
pub use vela::lighting::gpu::FrameNeeds;
pub use web_sys::HtmlCanvasElement;
