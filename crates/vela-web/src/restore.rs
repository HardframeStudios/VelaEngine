//! A lost device, and the application on a new one.
//!
//! Drivers reset, laptops switch cards, and a browser ends its GPU process when memory runs
//! out. Everything on the GPU is gone then, but the scene and the files are in the memory
//! of the application. So a loss costs a moment without frames, not a reload of the page.
use crate::{
    Context, Gpu, Result, WebApp, WebError, dom,
    flight::Flight,
    host::{Shared, State, compile_behind},
};
use std::rc::Weak;
use vela::shader::gpu_bridge::PipelineSet;
use wasm_bindgen_futures::spawn_local;

/// Losses that follow each other. A scene that is too large for its card would lose every
/// new device again.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Restores {
    pub count: u32,
    pub last_ms: f64,
}

impl Restores {
    /// Count a loss at `now_ms`. `false`: too many of them in a row.
    pub fn allow(&mut self, now_ms: f64, window_ms: f64, limit: u32) -> bool {
        if now_ms - self.last_ms > window_ms {
            self.count = 0;
        }
        self.count += 1;
        self.last_ms = now_ms;
        self.count <= limit
    }
}

/// Bring `state` back to life and into the loop. Tells the application of the loss, and
/// once more when it stays that way.
pub async fn restore<A: WebApp>(shared: Weak<Shared<A>>, mut state: State<A>, why: String) {
    state
        .page
        .error(&mut state.context, &WebError::Lost(why.clone()));
    let mut last = why;
    let (tries, retry) = (
        state.context.options.restore_tries,
        state.context.options.restore_retry,
    );
    let window_ms = state.context.options.restore_window.as_secs_f64() * 1000.;
    let running = || shared.upgrade().filter(|shared| !shared.closed.get());
    let mut rest = None;
    if state.restores.allow(dom::now(), window_ms, tries) {
        for attempt in 0..tries {
            if attempt > 0 && dom::sleep(retry).await.is_err() {
                break;
            }
            // Closed meanwhile: dropping the state is all that is left to do.
            if running().is_none() {
                return;
            }
            match state.reopen().await {
                Ok(pipelines) => {
                    rest = Some(pipelines);
                    break;
                }
                Err(error) => last = error.to_string(),
            }
        }
    }
    let Some(running) = running() else {
        return;
    };
    if rest.is_none() {
        running.stopped.set(true);
        state.page.error(&mut state.context, &WebError::Gone(last));
    }
    let restores = state.context.stats.restores;
    running.state.replace(Some(state));
    if let Some(rest) = rest {
        // The new canvas is empty.
        running.woken.set(true);
        running.request();
        spawn_local(compile_behind(rest, shared, restores));
    }
}

impl<A: WebApp> State<A> {
    /// Open another device on the same canvas and hand the scene to it.
    pub async fn reopen(&mut self) -> Result<PipelineSet> {
        let context = &mut self.context;
        context.gpu.close();
        let (size, options) = (context.gpu.size(), &context.options);
        let gpu = Gpu::open(&context.gpu.canvas, size, options).await?;
        let mut lighting = Context::lighting(&gpu, options);
        lighting.settings = context.lighting.settings;
        context.lighting = lighting;
        context.gpu = gpu;
        self.told.clear();
        self.flight = Flight::new();
        let rest = self.prepare().await?;
        if let Some(why) = self.context.gpu.lost() {
            return Err(WebError::Lost(why));
        }
        self.context.stats.restores += 1;
        self.last_ms = dom::now();
        Ok(rest)
    }
}
