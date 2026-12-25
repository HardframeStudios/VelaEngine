//! Small pieces of the page: the window, timers, event listeners that end with their owner.
use crate::{Result, WebError, error::js_text};
use std::time::Duration;
use wasm_bindgen::{JsCast, JsValue, closure::Closure, convert::FromWasmAbi};
use wasm_bindgen_futures::JsFuture;
use web_sys::{EventTarget, Window};

pub fn window() -> Result<Window> {
    web_sys::window().ok_or_else(|| WebError::Js("not a page: there is no window".into()))
}

pub fn document() -> Result<web_sys::Document> {
    window()?
        .document()
        .ok_or_else(|| WebError::Js("the page has no document".into()))
}

/// Milliseconds since the page opened, on the clock of `requestAnimationFrame`.
pub fn now() -> f64 {
    web_sys::window()
        .and_then(|window| window.performance())
        .map_or(0., |performance| performance.now())
}

pub async fn sleep(time: Duration) -> Result<()> {
    let window = window()?;
    let ms = i32::try_from(time.as_millis()).unwrap_or(i32::MAX);
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        if let Err(error) =
            window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms)
        {
            // The promise is ours, so its own `reject` does not throw.
            let _ = reject.call1(&JsValue::NULL, &error);
        }
    });
    JsFuture::from(promise)
        .await
        .map(drop)
        .map_err(WebError::js)
}

/// Send panics to the console. Without this the page sees only `unreachable`.
pub fn log_panics() {
    std::panic::set_hook(Box::new(|panic| {
        web_sys::console::error_1(&panic.to_string().into());
    }));
}

/// An event listener. Dropping it removes it.
pub struct Listener {
    pub target: EventTarget,
    pub event: &'static str,
    pub run: Closure<dyn FnMut(JsValue)>,
}

impl Listener {
    pub fn new<E: JsCast + FromWasmAbi + 'static>(
        target: &EventTarget,
        event: &'static str,
        mut run: impl FnMut(E) + 'static,
    ) -> Result<Self> {
        let run = Closure::new(move |value: JsValue| run(value.unchecked_into()));
        target
            .add_event_listener_with_callback(event, run.as_ref().unchecked_ref())
            .map_err(|error| WebError::Js(format!("{event}: {}", js_text(&error))))?;
        Ok(Self {
            target: target.clone(),
            event,
            run,
        })
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        // Throws only for a target that is not one.
        let _ = self
            .target
            .remove_event_listener_with_callback(self.event, self.run.as_ref().unchecked_ref());
    }
}
