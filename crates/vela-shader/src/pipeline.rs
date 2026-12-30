//! Pipelines that are built when something draws with them, or compiled ahead of that.
//!
//! A renderer has more pipelines than one frame uses, and the driver takes 10 ms to 2 s
//! for each. With threads they are built side by side in the constructor. A browser has
//! none, and its `createRenderPipeline` compiles on the one thread of the GPU process that
//! also draws: whatever was created stands between the page and its first frame.
//!
//! [`LazyPipeline`] keeps the recipe instead. The first use builds it on the spot, and
//! [`LazyPipeline::compile`] lets the browser do that on its own threads beforehand.
#[cfg(target_arch = "wasm32")]
use std::rc::Rc as Shared;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc as Shared;
use std::{cell::Cell, future::Future, ops::Deref, sync::OnceLock};
use wgpu as w;

thread_local! {
    /// See [`stalls`].
    pub static STALLS: Cell<u64> = const { Cell::new(0) };
}

/// How many pipelines this thread had to build because something drew with them first. A
/// frame that raises the number stopped for the driver: compile that pipeline ahead.
pub fn stalls() -> u64 {
    STALLS.get()
}

/// Creates exactly one pipeline on the device it is given. After what it reads has changed,
/// ask for a new one with [`LazyPipeline::again`].
#[cfg(not(target_arch = "wasm32"))]
pub type Build<T> = Shared<dyn Fn(&w::Device) -> T + Send + Sync>;
/// Creates exactly one pipeline on the device it is given. After what it reads has changed,
/// ask for a new one with [`LazyPipeline::again`].
#[cfg(target_arch = "wasm32")]
pub type Build<T> = Shared<dyn Fn(&w::Device) -> T>;

/// The two kinds of pipeline, and the WebGPU method that creates each.
pub trait PipelineKind: Clone + w::WasmNotSendSync + 'static {
    const CREATE: &'static str;
    const CREATE_ASYNC: &'static str;
}

impl PipelineKind for w::RenderPipeline {
    const CREATE: &'static str = "createRenderPipeline";
    const CREATE_ASYNC: &'static str = "createRenderPipelineAsync";
}

impl PipelineKind for w::ComputePipeline {
    const CREATE: &'static str = "createComputePipeline";
    const CREATE_ASYNC: &'static str = "createComputePipelineAsync";
}

/// How to make one pipeline, and the pipeline once it is made.
pub struct Recipe<T> {
    pub device: w::Device,
    pub build: Build<T>,
    pub built: OnceLock<T>,
    /// Its shader costs the driver about a second: give it a thread of its own.
    pub slow: bool,
    /// The browser compiles it already: see [`LazyPipeline::ready`].
    #[cfg(target_arch = "wasm32")]
    pub asked: Cell<bool>,
}

/// A handle to a pipeline that may not exist yet. It dereferences to the pipeline and
/// builds it if needed, so `pass.set_pipeline(&lazy)` works as with a plain one. Clones
/// share the pipeline.
pub struct LazyPipeline<T>(pub Shared<Recipe<T>>);

pub type LazyRender = LazyPipeline<w::RenderPipeline>;
pub type LazyCompute = LazyPipeline<w::ComputePipeline>;

impl<T> Clone for LazyPipeline<T> {
    fn clone(&self) -> Self {
        Self(Shared::clone(&self.0))
    }
}

impl<T: PipelineKind> Deref for LazyPipeline<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        if let Some(built) = self.0.built.get() {
            return built;
        }
        STALLS.set(STALLS.get() + 1);
        self.build()
    }
}

impl<T: PipelineKind> LazyPipeline<T> {
    /// Builds land in the [`crate::cache::PipelineLibrary`] that is current now, whenever
    /// and on whichever thread they run.
    pub fn new(
        device: &w::Device,
        build: impl Fn(&w::Device) -> T + w::WasmNotSendSync + 'static,
    ) -> Self {
        Self::with_speed(device, build, false)
    }

    /// [`Self::new`] for a pipeline that costs the driver about a second.
    pub fn slow(
        device: &w::Device,
        build: impl Fn(&w::Device) -> T + w::WasmNotSendSync + 'static,
    ) -> Self {
        Self::with_speed(device, build, true)
    }

    pub fn with_speed(
        device: &w::Device,
        build: impl Fn(&w::Device) -> T + w::WasmNotSendSync + 'static,
        slow: bool,
    ) -> Self {
        #[cfg(feature = "pipeline-cache")]
        let build = {
            let library = crate::cache::CURRENT.with_borrow(Clone::clone);
            move |device: &w::Device| match &library {
                Some(library) => library.scope(|| build(device)),
                None => build(device),
            }
        };
        Self(Shared::new(Recipe {
            device: device.clone(),
            build: Shared::new(build),
            built: OnceLock::new(),
            slow,
            #[cfg(target_arch = "wasm32")]
            asked: Cell::new(false),
        }))
    }

    /// The same recipe, not built.
    pub fn again(&self) -> Self {
        let recipe = &*self.0;
        Self(Shared::new(Recipe {
            device: recipe.device.clone(),
            build: Shared::clone(&recipe.build),
            built: OnceLock::new(),
            slow: recipe.slow,
            #[cfg(target_arch = "wasm32")]
            asked: Cell::new(false),
        }))
    }

    pub fn is_built(&self) -> bool {
        self.0.built.get().is_some()
    }

    /// The pipeline. Without one, this thread waits for the driver.
    #[inline]
    pub fn build(&self) -> &T {
        let recipe = &*self.0;
        recipe.built.get_or_init(|| (recipe.build)(&recipe.device))
    }

    /// Build now, except in a browser: there it would stop the picture, and the pipeline
    /// waits for a [`PipelineSet`] or its first use.
    pub fn ahead(self) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        self.build();
        self
    }

    /// Compile in the browser's own threads. The work starts now, not at the first poll,
    /// and the page keeps drawing. A use before the end builds a second time on the spot.
    #[cfg(target_arch = "wasm32")]
    pub fn compile(&self) -> impl Future<Output = ()> + 'static + use<T> {
        let lazy = self.clone();
        let asked = (!lazy.is_built()).then(|| crate::pipeline_web::ask(&lazy));
        lazy.0.asked.set(true);
        async move {
            if let Some(asked) = asked {
                crate::pipeline_web::take(&lazy, asked).await;
            }
        }
    }

    /// Without a browser this builds before it returns.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compile(&self) -> impl Future<Output = ()> + 'static + use<T> {
        self.build();
        std::future::ready(())
    }

    /// Whether it can be drawn with, for a frame that can do without it. The first call has the
    /// browser compile it beside the frames.
    #[cfg(target_arch = "wasm32")]
    pub fn ready(&self) -> bool {
        if !self.is_built() && !self.0.asked.get() {
            wasm_bindgen_futures::spawn_local(self.compile());
        }
        self.is_built()
    }

    /// Without a browser this builds, and is always so.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn ready(&self) -> bool {
        self.build();
        true
    }
}

/// A [`LazyPipeline`] of either kind.
#[derive(Clone)]
pub enum AnyPipeline {
    Render(LazyRender),
    Compute(LazyCompute),
}

impl From<&LazyRender> for AnyPipeline {
    fn from(lazy: &LazyRender) -> Self {
        Self::Render(lazy.clone())
    }
}

impl From<&LazyCompute> for AnyPipeline {
    fn from(lazy: &LazyCompute) -> Self {
        Self::Compute(lazy.clone())
    }
}

impl AnyPipeline {
    pub fn is_built(&self) -> bool {
        match self {
            Self::Render(lazy) => lazy.is_built(),
            Self::Compute(lazy) => lazy.is_built(),
        }
    }

    /// Whether both are handles to one pipeline.
    pub fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Render(one), Self::Render(two)) => Shared::ptr_eq(&one.0, &two.0),
            (Self::Compute(one), Self::Compute(two)) => Shared::ptr_eq(&one.0, &two.0),
            _ => false,
        }
    }

    pub fn is_slow(&self) -> bool {
        match self {
            Self::Render(lazy) => lazy.0.slow,
            Self::Compute(lazy) => lazy.0.slow,
        }
    }

    pub fn build(&self) {
        match self {
            Self::Render(lazy) => drop(lazy.build()),
            Self::Compute(lazy) => drop(lazy.build()),
        }
    }
}

/// Pipelines to have ready together, such as those of the next frame.
#[derive(Clone, Default)]
pub struct PipelineSet {
    pub items: Vec<AnyPipeline>,
}

impl PipelineSet {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
        }
    }

    pub fn add(&mut self, lazy: impl Into<AnyPipeline>) -> &mut Self {
        self.items.push(lazy.into());
        self
    }

    /// How many are not built yet.
    pub fn pending(&self) -> usize {
        self.items.iter().filter(|item| !item.is_built()).count()
    }

    /// Build what is missing and wait for it: slow ones on threads of their own, the rest
    /// here meanwhile. A browser has no threads and builds one after another.
    pub fn build(&self) {
        let missing = || self.items.iter().filter(|item| !item.is_built());
        let mut slow = Vec::with_capacity(self.items.len());
        slow.extend(missing().filter(|item| item.is_slow()).map(|item| {
            let item = item.clone();
            crate::Background::spawn(move || item.build())
        }));
        missing()
            .filter(|item| !item.is_slow())
            .for_each(AnyPipeline::build);
        slow.into_iter().for_each(crate::Background::finish);
    }

    /// [`Self::build`], except in a browser: see [`LazyPipeline::ahead`].
    pub fn ahead(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        self.build();
    }

    /// Add everything of `other`.
    pub fn append(&mut self, mut other: Self) -> &mut Self {
        self.items.append(&mut other.items);
        self
    }

    /// Compile what is missing, all at the same time: the shortest way to a first frame.
    /// The browser starts now. Frames drawn meanwhile may stutter.
    pub fn compile(&self) -> impl Future<Output = ()> + 'static + use<> {
        #[cfg(not(target_arch = "wasm32"))]
        self.build();
        let mut asked = Vec::with_capacity(self.items.len());
        asked.extend(self.items.iter().map(|item| match item {
            AnyPipeline::Render(lazy) => Asked::Render(lazy.compile()),
            AnyPipeline::Compute(lazy) => Asked::Compute(lazy.compile()),
        }));
        async move {
            for item in asked {
                match item {
                    Asked::Render(compiled) => compiled.await,
                    Asked::Compute(compiled) => compiled.await,
                }
            }
        }
    }

    /// Compile what is missing one at a time, so that frames keep their pace meanwhile.
    /// Spawn it after the first frame, for example with `wasm_bindgen_futures::spawn_local`.
    pub async fn compile_each(self) {
        for item in &self.items {
            match item {
                AnyPipeline::Render(lazy) => lazy.compile().await,
                AnyPipeline::Compute(lazy) => lazy.compile().await,
            }
        }
    }
}

/// A compilation under way, of either kind.
pub enum Asked<R, C> {
    Render(R),
    Compute(C),
}
