//! A walled court in the browser, on top of [`vela_web`].
//!
//! `cargo run -p vela-web-tests -- serve` bakes the files, builds this page and serves it.
//!
//! The court comes from `court.vela`, a statue from a second file that is not downloaded
//! before somebody asks for it. The page around the canvas is plain HTML in `index.html`.
#![cfg(target_arch = "wasm32")]
pub mod court;
pub mod walk;

use court::Court;
use vela_web::{Host, HtmlCanvasElement, Options, dom, input::InputOptions};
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
    let options = Options {
        input: InputOptions {
            lock_on_click: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let host = Host::start(canvas, options, async move |context| {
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
        // Asked again and again: this alone does not wake a court that rests.
        if self.host.read(|court, _| court.outcome.is_none())? {
            return Ok(None);
        }
        let outcome = self.host.with(|court, _| court.outcome.take())?;
        Ok(outcome.transpose()?)
    }

    /// Where the visitor's feet are, and where they look: `x, y, z, yaw, pitch`.
    pub fn visitor(&self) -> Result<Vec<f32>, JsValue> {
        let at = self.host.read(|court, _| {
            let ([x, y, z], walker) = (court.walker.body.feet().into(), &court.walker);
            [x, y, z, walker.yaw, walker.pitch]
        });
        Ok(at?.into())
    }

    /// Whether the mouse belongs to the court. Escape gives it back.
    pub fn locked(&self) -> Result<bool, JsValue> {
        Ok(self.host.read(|_, context| context.input.is_locked())?)
    }

    /// The oldest trouble that was not asked for yet: `lost` while the graphics card is being
    /// replaced, `gone` if that failed, `gpu`, `refused`, or what stopped the court.
    pub fn trouble(&self) -> Result<Option<String>, JsValue> {
        if self.host.read(|court, _| court.troubles.is_empty())? {
            return Ok(None);
        }
        let trouble = self.host.with(|court, _| {
            let first = !court.troubles.is_empty();
            first.then(|| court.troubles.remove(0))
        })?;
        Ok(trouble.map(|error| error.code().into()))
    }

    /// Every time the tab went (`0`) and came back (`1`).
    pub fn visits(&self) -> Result<Vec<u8>, JsValue> {
        let visits = self.host.read(|court, _| {
            let visits = court.visits.iter();
            visits.map(|visible| u8::from(*visible)).collect()
        });
        Ok(visits?)
    }

    /// Milliseconds to the first frame, frames so far, pipelines that
    /// frames waited for, lost graphics cards that were replaced, and `1` while the court rests.
    pub fn stats(&self) -> Result<Vec<f64>, JsValue> {
        let stats = self.host.stats()?;
        Ok([
            stats.device_ms,
            stats.loaded_ms,
            stats.compiled_ms,
            stats.drawn_ms,
            stats.frames as f64,
            stats.stalls as f64,
            f64::from(stats.restores),
            f64::from(u8::from(stats.resting)),
        ]
        .into())
    }

    /// Draw a frame, also if the court rests.
    pub fn request(&self) {
        self.host.request();
    }

    /// Width and height of the picture in pixels, and pixels per CSS pixel.
    pub fn size(&self) -> Result<Vec<f32>, JsValue> {
        let size = self.host.read(|_, context| {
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
