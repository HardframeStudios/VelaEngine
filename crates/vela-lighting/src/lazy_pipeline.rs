//! A render pipeline compiled on first use. The forward-lit variants cost about
//! one second each in the driver and the HDR path never draws with them.
use std::{fmt, ops::Deref, sync::OnceLock};
use wgpu as w;

pub struct LazyPipeline {
    pub cell: OnceLock<w::RenderPipeline>,
    pub build: Box<dyn Fn() -> w::RenderPipeline + Send + Sync>,
}

impl LazyPipeline {
    pub fn new(build: impl Fn() -> w::RenderPipeline + Send + Sync + 'static) -> Self {
        Self {
            cell: OnceLock::new(),
            build: Box::new(build),
        }
    }
}
impl Deref for LazyPipeline {
    type Target = w::RenderPipeline;
    fn deref(&self) -> &w::RenderPipeline {
        self.cell.get_or_init(&self.build)
    }
}
impl fmt::Debug for LazyPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.cell.fmt(f)
    }
}
