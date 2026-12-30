//! The application on its canvas: start, one frame per animation frame, stop.
use crate::{
    Gpu, Result, WebError,
    ahead::Ahead,
    dom::{self, Listener},
    flight::Flight,
    gpu::AdjustDevice,
    input::{Event, Input, InputOptions},
    rest::{Loop, Waker, add_host},
    restore::{Restores, restore},
    size::CanvasSize,
};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
    time::Duration,
};
#[cfg(feature = "devtools")]
use vela::devtools::Inspector;
use vela::{
    gpu::wgpu as w,
    lighting::LightingPipeline,
    prelude::{App, Camera, Object},
    shader::gpu_bridge::{PipelineSet, stalls},
};
use wasm_bindgen::{JsCast, closure::Closure};
use wasm_bindgen_futures::spawn_local;
use web_sys::HtmlCanvasElement;

#[derive(Clone)]
pub struct Options {
    pub power: w::PowerPreference,
    /// Pixels drawn per CSS pixel at most. Phones offer 3 and more, at the price of the
    /// frame rate.
    pub max_pixel_ratio: f32,
    /// Side of one shadow map of the sun.
    pub shadow_size: u32,
    /// The longest step of time one frame may take, whatever the page was doing.
    pub max_delta: Duration,
    /// At most this many frames on their way to the graphics card while it falls behind.
    /// `None` (default) draws every animation frame.
    pub frames_on_the_way: Option<u32>,
    /// How often to ask for a graphics card, and the pause in between.
    pub adapter_tries: u32,
    pub adapter_retry: Duration,
    /// Change the device request: leave features out, raise limits.
    pub device: Option<AdjustDevice>,
    pub input: InputOptions,
    /// How often to open another device when one is lost: attempts for one loss, and
    /// losses that follow each other within `restore_window`.
    pub restore_tries: u32,
    pub restore_retry: Duration,
    pub restore_window: Duration,
    /// Vertical field of view in degrees, near and far distance of the camera that the
    /// host puts into the scene.
    pub camera: [f32; 3],
    /// Show the DevTools panel over the canvas.
    #[cfg(feature = "devtools")]
    pub panel: bool,
    /// Frames the inspector remembers.
    #[cfg(feature = "devtools")]
    pub history: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            power: w::PowerPreference::HighPerformance,
            max_pixel_ratio: 2.,
            shadow_size: 1024,
            max_delta: Duration::from_millis(100),
            frames_on_the_way: None,
            adapter_tries: 20,
            adapter_retry: Duration::from_millis(100),
            device: None,
            input: InputOptions::default(),
            restore_tries: 3,
            restore_retry: Duration::from_millis(500),
            restore_window: Duration::from_secs(20),
            camera: [60., 0.05, 1000.],
            #[cfg(feature = "devtools")]
            panel: true,
            #[cfg(feature = "devtools")]
            history: 120,
        }
    }
}

/// One turn of the loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// Counts from zero.
    pub index: u64,
    /// The time of the animation frame, in milliseconds since the page opened.
    pub time_ms: f64,
    /// Time since the last frame. Zero while DevTools holds the application.
    pub delta: Duration,
    /// The picture in pixels, and how many of them one CSS pixel has.
    pub size: [u32; 2],
    pub pixel_ratio: f32,
}

/// What an application adds to the host. Only [`Self::update`] is required.
pub trait WebApp: Sized + 'static {
    /// Advance by `frame.delta`. The systems of `context.app` run next, then the scene is
    /// drawn. An error stops the loop and goes to [`Self::error`].
    fn update(&mut self, context: &mut Context, frame: &Frame) -> Result<()>;

    /// Hand to the GPU what does not live in the scene: material tables, an environment,
    /// settings of `context.lighting`. Called before the first frame, and again with a new
    /// `context.gpu` and `context.lighting` after the device was lost. The scene stays.
    fn upload(&mut self, context: &mut Context) -> Result<()> {
        let _ = context;
        Ok(())
    }

    /// A key, the mouse, a finger or the focus, right before [`Self::update`], in order.
    fn input(&mut self, context: &mut Context, event: Event) {
        let _ = (context, event);
    }

    /// The tab went to the background or came back. There are no frames in between, and
    /// the time in between is not in any [`Frame::delta`].
    fn visible(&mut self, context: &mut Context, visible: bool) {
        let _ = (context, visible);
    }

    /// Pipelines of the application's own passes, compiled together with those of the
    /// engine before the first frame.
    fn pipelines(&self, context: &Context) -> PipelineSet {
        let _ = context;
        PipelineSet::with_capacity(0)
    }

    fn draw(&mut self, context: &mut Context, target: &w::TextureView) -> Result<()> {
        context.draw(target)
    }

    /// Whether the next frame would show what the last one does. The host then draws nothing
    /// and asks for no animation frame, and the canvas keeps its picture. Asked before every
    /// frame, before [`Self::update`] and before acquiring the canvas texture. Defaults to
    /// `false`.
    ///
    /// An [`Event`], a new canvas size or pixel ratio, returning to the tab, [`Host::with`],
    /// [`Host::request`], [`Waker::wake`] on [`Context::waker`], a finished
    /// [`crate::fetch::Loading`] and a restored device each draw one frame without asking,
    /// with an ordinary [`Frame::delta`]. While [`Options::frames_on_the_way`] puts that frame
    /// off, it stays due. A step of DevTools is drawn without asking, too.
    fn rests(&mut self, context: &Context) -> bool {
        let _ = context;
        false
    }

    /// Something went wrong while running. The picture goes on after [`WebError::Gpu`], and
    /// after [`WebError::Lost`] as soon as there is another device. Anything else stops it.
    fn error(&mut self, context: &mut Context, error: &WebError) {
        let _ = context;
        error.log();
    }
}

/// Milliseconds from [`Host::start`] to each step, and the running numbers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
    /// The device is there.
    pub device_ms: f64,
    /// The application is loaded.
    pub loaded_ms: f64,
    /// The pipelines of the first frame are compiled.
    pub compiled_ms: f64,
    /// The first frame is handed to the GPU.
    pub drawn_ms: f64,
    pub frames: u64,
    /// Devices opened after a loss.
    pub restores: u32,
    /// Pipelines a frame had to stop for. Every one is a visible hitch.
    pub stalls: u64,
    /// The last frame: the host and the application on the CPU, and the GPU if it tells.
    pub cpu_ms: f64,
    pub gpu_ms: Option<f64>,
    /// Smoothed time between frames.
    pub interval_ms: f64,
    /// Nothing is drawn, see [`WebApp::rests`].
    pub resting: bool,
}

/// Everything the host made, for the application to use.
pub struct Context {
    pub options: Options,
    pub size: CanvasSize,
    pub pixel_ratio: f32,
    pub input: Input,
    /// Ends a rest. Clone it into what answers later: a timer, a socket.
    pub waker: Waker,
    pub app: App,
    /// The camera frames are drawn from.
    pub camera: Object,
    pub lighting: LightingPipeline,
    /// See [`Self::compile_ahead`].
    pub ahead: Ahead,
    #[cfg(feature = "devtools")]
    pub inspector: Inspector,
    /// Let one frame pass although the inspector holds the application.
    pub step: bool,
    pub stats: Stats,
    /// Last, so that it outlives what was made with it.
    pub gpu: Gpu,
}

impl Context {
    pub fn new(gpu: Gpu, size: CanvasSize, input: Input, options: Options) -> Self {
        let mut app = App::new();
        let [fov, near, far] = options.camera;
        let camera = app
            .world
            .scene
            .add("camera")
            .with(Camera::perspective(fov, near, far))
            .id();
        Self {
            lighting: Self::lighting(&gpu, &options),
            ahead: Ahead::default(),
            size,
            pixel_ratio: 1.,
            waker: input.queue.waker.clone(),
            input,
            app,
            camera,
            #[cfg(feature = "devtools")]
            inspector: Inspector::new(options.history),
            step: false,
            stats: Stats::default(),
            options,
            gpu,
        }
    }

    pub fn lighting(gpu: &Gpu, options: &Options) -> LightingPipeline {
        let [width, height] = gpu.size();
        LightingPipeline::new(
            &gpu.device,
            &gpu.queue,
            gpu.format,
            width,
            height,
            options.shadow_size,
        )
    }

    /// The size the picture should have now, and its pixels per CSS pixel.
    pub fn wanted_size(&self) -> Result<([u32; 2], f32)> {
        let max_side = self.gpu.device.limits().max_texture_dimension_2d;
        self.size.pixels(self.options.max_pixel_ratio, max_side)
    }

    /// Bring the picture to the size of the canvas. `false`: there is nothing to draw on.
    pub fn fit(&mut self) -> Result<bool> {
        let (size, ratio) = self.wanted_size()?;
        if size.contains(&0) {
            return Ok(false);
        }
        self.pixel_ratio = ratio;
        if size != self.gpu.size() {
            self.gpu.resize(size);
        }
        Ok(true)
    }

    /// Draw the scene. The default of [`WebApp::draw`].
    pub fn draw(&mut self, target: &w::TextureView) -> Result<()> {
        self.lighting.render(
            &self.gpu.queue,
            &mut self.app.world.scene,
            self.camera,
            target,
        )?;
        Ok(())
    }

    /// Whether the inspector holds the application.
    pub fn paused(&self) -> bool {
        #[cfg(feature = "devtools")]
        return self.inspector.paused && !self.step;
        #[cfg(not(feature = "devtools"))]
        false
    }

    /// Run the systems of the application and move the scene.
    pub fn advance(&mut self, delta: Duration) -> Result<()> {
        #[cfg(feature = "devtools")]
        {
            let (camera, list, size) = (self.camera, &self.lighting.list, self.gpu.size());
            self.inspector.update(&mut self.app, delta, |app, probe| {
                let mut frame = probe.capture(&app.world, camera, list)?;
                frame.size = Some(size);
                Ok::<_, WebError>(frame)
            })?;
        }
        #[cfg(not(feature = "devtools"))]
        self.app.step(delta);
        Ok(())
    }
}

/// The application and its context while they run.
pub struct State<A> {
    pub page: A,
    pub context: Context,
    pub last_ms: f64,
    #[cfg(feature = "devtools")]
    pub panel: Option<crate::panel::Panel>,
    /// GPU errors already told, so that one that repeats every frame is told once.
    pub told: Vec<String>,
    pub restores: Restores,
    pub flight: Flight,
}

/// How many different GPU errors are told apart before the rest is left to the console.
pub const TOLD_ERRORS: usize = 16;

/// Weight of the newest frame in [`Stats::interval_ms`].
pub const INTERVAL_WEIGHT: f64 = 0.1;

/// The time the first frame after a rest stands for, before any was measured.
pub const FIRST_INTERVAL_MS: f64 = 1000. / 60.;

/// What became of one animation frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    Drawn,
    /// The canvas has no size. The size it gets wakes the host.
    NoSize,
    /// The graphics card is behind, see [`Options::frames_on_the_way`]. Nothing was taken from
    /// the input, and the frame is still due.
    Late,
    /// The application rests, see [`WebApp::rests`].
    Rested,
}

impl<A: WebApp> State<A> {
    /// Ask the application whether it can do without the next frame.
    pub fn rests(&mut self) -> Result<bool> {
        let context = &mut self.context;
        let (size, ratio) = context.wanted_size()?;
        // On a hidden canvas nobody sees that it does not fit.
        let fits = size.contains(&0) || (size, ratio) == (context.gpu.size(), context.pixel_ratio);
        // A step that DevTools asked for is a frame of its own.
        let steps = context.step && !size.contains(&0);
        if !fits || steps || !self.page.rests(context) {
            return Ok(false);
        }
        context.size.watch_ratio()?;
        context.stats.resting = true;
        #[cfg(feature = "devtools")]
        if let Some(panel) = &mut self.panel {
            panel.rest(context);
        }
        // The last frame may have failed only after its end.
        self.tell_gpu_errors();
        Ok(true)
    }

    /// Draw, or rest if nobody has `woken` the host and the application agrees.
    pub fn turn(&mut self, time_ms: f64, woken: bool) -> Result<Turn> {
        if !woken && self.rests()? {
            return Ok(Turn::Rested);
        }
        self.frame(time_ms)
    }

    pub fn frame(&mut self, time_ms: f64) -> Result<Turn> {
        let started = dom::now();
        if self
            .flight
            .should_wait(self.context.options.frames_on_the_way, started)
        {
            self.tell_gpu_errors();
            return Ok(Turn::Late);
        }
        let context = &mut self.context;
        let passed = (time_ms - self.last_ms).max(0.);
        let rested = std::mem::take(&mut context.stats.resting);
        let since = if context.input.queue.away.take() {
            0.
        } else if rested {
            let usual = Some(context.stats.interval_ms).filter(|ms| *ms > 0.);
            passed.min(usual.unwrap_or(FIRST_INTERVAL_MS))
        } else {
            passed
        };
        self.last_ms = time_ms;
        let events = context.input.take();
        for event in &events {
            self.page.input(context, *event);
        }
        context.input.reuse(events);
        if !context.fit()? {
            return Ok(Turn::NoSize);
        }
        let delta = Duration::from_secs_f64(since / 1000.).min(context.options.max_delta);
        let frame = Frame {
            index: context.stats.frames,
            time_ms,
            delta: if context.paused() {
                Duration::ZERO
            } else {
                delta
            },
            size: context.gpu.size(),
            pixel_ratio: context.pixel_ratio,
        };
        self.page.update(context, &frame)?;
        context.advance(delta)?;
        context.step = false;
        let (texture, view) = context.gpu.frame()?;
        self.page.draw(context, &view)?;
        context.gpu.queue.present(texture);
        self.flight
            .record(&context.gpu.queue, context.options.frames_on_the_way);

        let stats = &mut context.stats;
        stats.frames += 1;
        stats.cpu_ms = dom::now() - started;
        stats.gpu_ms = context.lighting.extractor.telemetry.timings.active_ms;
        stats.interval_ms = if stats.frames <= 2 {
            since
        } else {
            stats.interval_ms + (since - stats.interval_ms) * INTERVAL_WEIGHT
        };
        #[cfg(feature = "devtools")]
        if let Some(panel) = &mut self.panel {
            panel.show(context, time_ms);
        }
        for refused in self.context.lighting.take_refused() {
            self.page
                .error(&mut self.context, &WebError::Refused(refused));
        }
        self.tell_gpu_errors();
        Ok(Turn::Drawn)
    }

    /// Compile what the first frame needs and draw it. Returns the pipelines that can wait.
    pub async fn first_frame(&mut self, started_ms: f64) -> Result<PipelineSet> {
        let rest = self.prepare().await?;
        self.context.stats.compiled_ms = dom::now() - started_ms;
        self.last_ms = dom::now();
        self.frame(self.last_ms)?;
        Ok(rest)
    }

    /// Compile what the first frame needs and draw it. Returns the pipelines that can wait.
    pub async fn first_frame(&mut self, started_ms: f64) -> Result<PipelineSet> {
        let rest = self.prepare().await?;
        self.context.stats.compiled_ms = dom::now() - started_ms;
        self.last_ms = dom::now();
        self.frame(self.last_ms)?;
        Ok(rest)
    }

    /// Hand everything to the device and compile what the next frame needs. Returns the
    /// pipelines that can wait.
    pub async fn prepare(&mut self) -> Result<PipelineSet> {
        let context = &mut self.context;
        context.fit()?;
        self.page.upload(context)?;
        let mut first = context.lighting.frame_pipelines(&context.app.world.scene);
        first.items.extend(self.page.pipelines(context).items);
        std::mem::take(&mut context.ahead).finish(first).await;
        Ok(context.lighting.pipelines())
    }

    pub fn tell_gpu_errors(&mut self) {
        for message in self.context.gpu.take_errors() {
            if self.told.len() == TOLD_ERRORS || self.told.contains(&message) {
                continue;
            }
            self.told.push(message.clone());
            self.page.error(&mut self.context, &WebError::Gpu(message));
        }
    }
}

/// The callback of `requestAnimationFrame`.
pub type Tick = Closure<dyn FnMut(f64)>;

/// What the loop and the [`Host`] share.
pub struct Shared<A> {
    pub state: RefCell<Option<State<A>>>,
    pub request: Cell<Option<i32>>,
    pub tick: RefCell<Option<Tick>>,
    pub closed: Cell<bool>,
    /// An error ended the loop, or the device did not come back.
    pub stopped: Cell<bool>,
    /// Draw the next frame without asking [`WebApp::rests`].
    pub woken: Cell<bool>,
    pub visibility: RefCell<Option<Listener>>,
    pub stalls_before: u64,
}

impl<A: WebApp> Shared<A> {
    /// Ask for the next animation frame.
    pub fn request(&self) {
        if self.closed.get() || self.stopped.get() || self.request.get().is_some() {
            return;
        }
        if let (Ok(window), Some(tick)) = (dom::window(), &*self.tick.borrow()) {
            self.request.set(
                window
                    .request_animation_frame(tick.as_ref().unchecked_ref())
                    .ok(),
            );
        }
    }

    pub fn cancel_request(&self) {
        if let (Some(request), Ok(window)) = (self.request.take(), dom::window()) {
            // Throws only without a window.
            let _ = window.cancel_animation_frame(request);
        }
    }

    pub fn tick(self: &Rc<Self>, time_ms: f64) {
        self.request.set(None);
        if self.restore_if_lost() {
            return;
        }
        // Without the application, while it gets a new device, there is nothing to draw.
        let mut goes_on = false;
        if let Ok(mut state) = self.state.try_borrow_mut()
            && let Some(state) = &mut *state
        {
            match state.turn(time_ms, self.woken.take()) {
                Ok(turn) => {
                    // The frame is owed, whatever the application says by the next turn.
                    if turn == Turn::Late {
                        self.woken.set(true);
                    }
                    goes_on = turn != Turn::Rested;
                }
                Err(error) => {
                    self.stopped.set(true);
                    self.cancel_request();
                    state.page.error(&mut state.context, &error);
                }
            }
            state.context.stats.stalls = stalls() - self.stalls_before;
        }
        if self.closed.get() {
            // It was stopped from inside the frame.
            self.state.take();
        } else if goes_on {
            self.request();
        }
    }

    /// Draw the next frame, also if the application rests.
    pub fn wake(&self) {
        self.woken.set(true);
        self.request();
    }

    /// Take the application out of the loop while a new device is on its way.
    pub fn restore_if_lost(self: &Rc<Self>) -> bool {
        let Ok(mut slot) = self.state.try_borrow_mut() else {
            return false;
        };
        let lost = |state: &State<A>| state.context.gpu.lost();
        let Some(why) = slot.as_ref().and_then(lost) else {
            return false;
        };
        if let Some(state) = slot.take() {
            spawn_local(restore(Rc::downgrade(self), state, why));
        }
        true
    }

    pub fn close(&self) {
        self.closed.set(true);
        self.visibility.take();
        self.cancel_request();
        // A running frame holds the state and drops it at its end.
        let state = self.state.try_borrow_mut().ok().and_then(|mut s| s.take());
        drop(state);
    }
}

impl<A: WebApp> Loop for Shared<A> {
    fn wake(&self) {
        self.wake();
    }

    fn look(&self) {
        self.request();
    }
}

/// A running application. Dropping it, or [`Self::stop`], ends the loop and frees what the
/// application holds in memory and on the GPU. The canvas can then start another one.
pub struct Host<A: WebApp> {
    pub shared: Rc<Shared<A>>,
}

impl<A: WebApp> Host<A> {
    /// Open WebGPU on `canvas`, run `open`, compile what the first frame needs and draw
    /// it. Resolves after that frame, so a page can take its splash screen away.
    ///
    /// The canvas is drawn at the size CSS gives it.
    pub async fn start(
        canvas: HtmlCanvasElement,
        options: Options,
        open: impl AsyncFnOnce(&mut Context) -> Result<A>,
    ) -> Result<Self> {
        let started_ms = dom::now();
        let stalls_before = stalls();
        let size = CanvasSize::observe(&canvas)?;
        let (pixels, _) = size.pixels(
            options.max_pixel_ratio,
            w::Limits::default().max_texture_dimension_2d,
        )?;
        let gpu = Gpu::open(&canvas, pixels, &options).await?;
        let input = Input::listen(&canvas, options.input)?;
        let mut context = Context::new(gpu, size, input, options);
        context.stats.device_ms = dom::now() - started_ms;
        let page = match open(&mut context).await {
            Ok(page) => page,
            Err(error) => {
                // There is no application to tell. The reason may be among them.
                for message in context.gpu.take_errors() {
                    WebError::Gpu(message).log();
                }
                return Err(error);
            }
        };
        context.stats.loaded_ms = dom::now() - started_ms;
        #[cfg(feature = "devtools")]
        let panel = if context.options.panel {
            Some(crate::panel::Panel::with_waker(&canvas, &context.waker)?)
        } else {
            None
        };
        let mut state = State {
            page,
            context,
            last_ms: dom::now(),
            #[cfg(feature = "devtools")]
            panel,
            told: Vec::with_capacity(TOLD_ERRORS),
            restores: Restores::default(),
            flight: Flight::new(),
        };
        let first = state.first_frame(started_ms).await;
        // Also if it failed: an error of the device may be the reason.
        state.tell_gpu_errors();
        let rest = first?;
        state.context.stats.drawn_ms = dom::now() - started_ms;

        let wakers = [
            state.context.waker.clone(),
            state.context.size.waker.clone(),
        ];
        let shared = Rc::new(Shared {
            state: RefCell::new(Some(state)),
            request: Cell::new(None),
            tick: RefCell::new(None),
            closed: Cell::new(false),
            stopped: Cell::new(false),
            // Whatever came before anybody could be woken.
            woken: Cell::new(true),
            visibility: RefCell::new(None),
            stalls_before,
        });
        shared.visibility.replace(Some(watch_visibility(&shared)?));
        let loop_of = Rc::downgrade(&shared);
        let tick = Tick::new(move |time_ms| {
            if let Some(shared) = loop_of.upgrade() {
                shared.tick(time_ms);
            }
        });
        shared.tick.replace(Some(tick));
        let host: Rc<dyn Loop> = shared.clone();
        for waker in &wakers {
            waker.host.replace(Some(Rc::downgrade(&host)));
        }
        add_host(Rc::downgrade(&host));
        shared.request();
        spawn_local(compile_behind(rest, Rc::downgrade(&shared), 0));
        Ok(Self { shared })
    }

    /// Reach into the running application, for example from a button of the page. Fails
    /// with [`WebError::Busy`] when called from inside a frame. Ends a rest: to ask often,
    /// use [`Self::read`].
    pub fn with<R>(&self, run: impl FnOnce(&mut A, &mut Context) -> R) -> Result<R> {
        let mut state = self
            .shared
            .state
            .try_borrow_mut()
            .map_err(|_| WebError::Busy)?;
        let state = state.as_mut().ok_or(WebError::Busy)?;
        let answer = run(&mut state.page, &mut state.context);
        self.shared.wake();
        Ok(answer)
    }

    /// Look at the running application. Unlike [`Self::with`] this does not end a rest.
    pub fn read<R>(&self, run: impl FnOnce(&A, &Context) -> R) -> Result<R> {
        let state = self.shared.state.try_borrow().map_err(|_| WebError::Busy)?;
        let state = state.as_ref().ok_or(WebError::Busy)?;
        Ok(run(&state.page, &state.context))
    }

    /// Draw a frame, also if the application rests: [`WebApp::rests`].
    pub fn request(&self) {
        self.shared.wake();
    }

    pub fn stats(&self) -> Result<Stats> {
        // Whoever woke the host has ended the rest, although the frame is still to come.
        let woken = self.shared.woken.get();
        self.read(|_, context| Stats {
            resting: context.stats.resting && !woken,
            ..context.stats
        })
    }

    pub fn stop(self) {}
}

impl<A: WebApp> Drop for Host<A> {
    fn drop(&mut self) {
        self.shared.close();
    }
}

/// Tell the application when its tab goes and comes.
pub fn watch_visibility<A: WebApp>(shared: &Rc<Shared<A>>) -> Result<Listener> {
    let document = dom::document()?;
    let (shared, page) = (Rc::downgrade(shared), document.clone());
    Listener::new(&document, "visibilitychange", move |_: web_sys::Event| {
        let visible = page.visibility_state() == web_sys::VisibilityState::Visible;
        let Some(shared) = shared.upgrade() else {
            return;
        };
        if let Ok(mut state) = shared.state.try_borrow_mut()
            && let Some(state) = &mut *state
        {
            state.page.visible(&mut state.context, visible);
        }
        // A browser may have thrown the picture away.
        shared.wake();
    })
}

/// Compile the pipelines of every other setting, one at a time and only while the
/// application runs on the device they are for, the one after `restores` losses. Without
/// them the first change of a setting stops the picture.
pub async fn compile_behind<A: WebApp>(rest: PipelineSet, shared: Weak<Shared<A>>, restores: u32) {
    let needed = || {
        let shared = shared.upgrade()?;
        let state = shared.state.try_borrow().ok()?;
        let context = &state.as_ref()?.context;
        (context.stats.restores == restores && context.gpu.lost().is_none()).then_some(())
    };
    for item in rest.items {
        if needed().is_none() {
            return;
        }
        PipelineSet { items: vec![item] }.compile_each().await;
    }
}
