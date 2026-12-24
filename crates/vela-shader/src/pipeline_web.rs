//! Asynchronous pipeline creation in a browser, which `wgpu` 30 does not offer.
//!
//! `wgpu` turns its descriptor into the one of WebGPU inside `createRenderPipeline`. To
//! reuse that, the method is replaced on this one device object while a recipe runs: the
//! first run hands the descriptor to `createRenderPipelineAsync`, the second receives the
//! finished pipeline. The recipe runs to its end in between, so no other code sees the
//! replacement, and nothing relies on the browser remembering what it compiled.
//!
//! Replace this with `create_render_pipeline_async` once `wgpu` has it:
//! <https://github.com/gfx-rs/wgpu/pull/10438>.
use crate::pipeline::{LazyPipeline, PipelineKind};
use js_sys::{Function, Object, Promise, Reflect};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use wasm_bindgen_futures::JsFuture;

/// Run `run` while `method` of `device` calls `answer` instead. `None`: it did not run.
pub fn answering<R>(
    device: &JsValue,
    method: &str,
    answer: impl FnMut(JsValue) -> JsValue + 'static,
    run: impl FnOnce() -> R,
) -> Option<R> {
    let method = JsValue::from_str(method);
    let hook = Closure::<dyn FnMut(JsValue) -> JsValue>::new(answer);
    // An own property hides the method of the prototype until it is deleted.
    let replaced = Reflect::set(device, &method, hook.as_ref()).unwrap_or(false);
    let value = replaced.then(run);
    if replaced {
        let _ = Reflect::delete_property(device.unchecked_ref::<Object>(), &method);
    }
    value
}

/// Start compiling. `None` where the browser cannot do it asynchronously.
pub fn ask<T: PipelineKind>(lazy: &LazyPipeline<T>) -> Option<JsFuture> {
    let recipe = &*lazy.0;
    let device: JsValue = recipe.device.as_webgpu()?.clone().into();
    let create: Function = Reflect::get(&device, &T::CREATE_ASYNC.into())
        .ok()?
        .dyn_into()
        .ok()?;
    let promise = Rc::new(RefCell::new(None));
    let (sent, this) = (Rc::clone(&promise), device.clone());
    let answer = move |descriptor: JsValue| {
        *sent.borrow_mut() = create.call1(&this, &descriptor).ok();
        JsValue::UNDEFINED
    };
    // What this run returns wraps `undefined`. It is dropped unused.
    answering(&device, T::CREATE, answer, || {
        drop((recipe.build)(&recipe.device))
    })?;
    let promise: Promise = promise.take()?.dyn_into().ok()?;
    Some(promise.into())
}

/// Wait for [`ask`] and keep the pipeline. If the browser refused it, build it the
/// ordinary way, which reports the reason through `wgpu`.
pub async fn take<T: PipelineKind>(lazy: &LazyPipeline<T>, asked: Option<JsFuture>) {
    let compiled = match asked {
        Some(asked) => asked.await.ok(),
        None => None,
    };
    if lazy.is_built() {
        return;
    }
    if let Some((compiled, device)) = compiled.zip(lazy.0.device.as_webgpu()) {
        let device: JsValue = device.clone().into();
        answering(
            &device,
            T::CREATE,
            move |_| compiled.clone(),
            || {
                lazy.build();
            },
        );
    }
    lazy.build();
}
