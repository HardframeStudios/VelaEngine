//! A walled court in the browser, on top of [`vela_web`].
//!
//! `cargo run -p vela-web-tests -- serve` bakes the files, builds this page and serves it.
//!
//! The court comes from `court.vela`, a statue from a second file that is not downloaded
//! before somebody asks for it. The page around the canvas is plain HTML in `index.html`.
#![cfg(target_arch = "wasm32")]
pub mod court;

use court::Court;
use vela_web::{Host, HtmlCanvasElement, Options, dom};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() {
    dom::log_panics();
}

/// The running court, for the script of the page. `free()` closes it.
#[wasm_bindgen]
pub struct Page {
    host: Host<Court>,
}

/// Open the court on `canvas`, with the files under `files`.
#[wasm_bindgen]
pub async fn open(canvas: HtmlCanvasElement, files: String) -> Result<Page, JsValue> {
    let host = Host::start(canvas, Options::default(), async move |context| {
        Court::open(context, files).await
    });
    Ok(Page { host: host.await? })
}

#[wasm_bindgen]
impl Page {
    /// Load the statue, or any other file, while the court keeps drawing.
    pub fn fetch(&self, name: &str) -> Result<(), JsValue> {
        Ok(self
            .host
            .with(|court, context| court.fetch(context, name))?)
    }

    /// What the last [`Self::fetch`] came to: `undefined` while it runs. Throws its error.
    pub fn fetched(&self) -> Result<Option<usize>, JsValue> {
        let outcome = self.host.with(|court, _| court.outcome.take())?;
        Ok(outcome.transpose()?)
    }

    /// Milliseconds to the first frame, frames so far, and pipelines that frames waited for.
    pub fn stats(&self) -> Result<Vec<f64>, JsValue> {
        let stats = self.host.stats()?;
        Ok([
            stats.device_ms,
            stats.loaded_ms,
            stats.compiled_ms,
            stats.drawn_ms,
            stats.frames as f64,
            stats.stalls as f64,
        ]
        .into())
    }

    /// Width and height of the picture in pixels, and pixels per CSS pixel.
    pub fn size(&self) -> Result<Vec<f32>, JsValue> {
        let size = self.host.with(|_, context| {
            let [width, height] = context.gpu.size();
            [width as f32, height as f32, context.pixel_ratio]
        });
        Ok(size?.into())
    }

    /// A tool of DevTools, with JSON in and out.
    #[cfg(feature = "devtools")]
    pub async fn tool(&self, name: String, args: String) -> Result<String, JsValue> {
        Ok(self.host.tool(&name, &args).await?)
    }
}
