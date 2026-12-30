//! Pipelines that compile while the application loads its files.
use crate::Context;
use std::{future::Future, pin::Pin};
use vela::{
    lighting::gpu::FrameNeeds,
    shader::gpu_bridge::{AnyPipeline, PipelineSet},
};
use wasm_bindgen_futures::spawn_local;

/// One pipeline that the browser compiles.
pub struct Compiling {
    pub pipeline: AnyPipeline,
    pub done: Pin<Box<dyn Future<Output = ()>>>,
}

/// What was asked for before the first frame. Dropped, it leaves the browser to itself.
#[derive(Default)]
pub struct Ahead {
    pub items: Vec<Compiling>,
}

impl Ahead {
    /// Start what is neither built nor under way. To ask twice is to compile twice.
    pub fn ask(&mut self, set: PipelineSet) {
        self.items.reserve(set.items.len());
        for pipeline in set.items {
            if pipeline.is_built() || self.items.iter().any(|item| item.pipeline.same(&pipeline)) {
                continue;
            }
            let one = PipelineSet {
                items: vec![pipeline.clone()],
            };
            self.items.push(Compiling {
                pipeline,
                done: Box::pin(one.compile()),
            });
        }
    }

    /// Wait for `first`, which includes what nobody foresaw. What is not in it goes on behind.
    pub async fn finish(mut self, first: PipelineSet) {
        let needed = first.items.clone();
        self.ask(first);
        let (awaited, spare): (Vec<_>, Vec<_>) = self
            .items
            .into_iter()
            .partition(|item| needed.iter().any(|pipeline| pipeline.same(&item.pipeline)));
        for item in spare {
            spawn_local(item.done);
        }
        for item in awaited {
            item.done.await;
        }
    }
}

impl Context {
    /// Compile the pipelines of the first frame while the files are on their way: call it in
    /// `open`, before the first `await`, and after the settings of [`Self::lighting`] and its
    /// post chain, which decide what a frame is drawn with. `needs` tells what the scene will
    /// have; its settings are those of [`Self::lighting`].
    ///
    /// ```ignore
    /// context.compile_ahead(FrameNeeds { lamps: false, ..FrameNeeds::default() });
    /// let file = fetch::asset("room.vela").await?;
    /// ```
    ///
    /// The host waits for them before the first frame, and asks the scene for what is missing.
    /// So a wrong word costs time, never the picture.
    pub fn compile_ahead(&mut self, needs: FrameNeeds) {
        self.ahead.ask(self.lighting.pipelines_for(needs));
    }
}
