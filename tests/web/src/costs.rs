//! What each pipeline outside the lighting costs a browser that has never seen it.
//!
//! The constructors run with [`RECORD`] in place of the methods that create pipelines, so
//! nothing is compiled yet. Then the recorded descriptors are built one by one, each
//! waited for.
use crate::{Checked, adapter, text};
use vela::{
    debug_draw::DebugDraw,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{self, LightingPipeline},
};
use wasm_bindgen::prelude::*;

const SIZE: u32 = 256;
const CAPACITY: u32 = 256;
const COLOR: w::TextureFormat = w::TextureFormat::Bgra8Unorm;

/// `site(name)` names whoever creates pipelines next, `build()` resolves to the table.
const RECORD: &str = "
    const asked = [];
    let site = '';
    const real = {};
    for (const name of ['createRenderPipeline', 'createComputePipeline']) {
        real[name] = GPUDevice.prototype[name];
        GPUDevice.prototype[name] = function (descriptor) {
            asked.push({ site, name, device: this, descriptor });
            // Enough for a constructor that asks for the layout of its pipeline.
            return { getBindGroupLayout: () => this.createBindGroupLayout({ entries: [] }) };
        };
    }
    const built = async ({ name, device, descriptor }) => {
        device.pushErrorScope('validation');
        const start = performance.now();
        real[name].call(device, descriptor);
        const error = await device.popErrorScope();
        if (error) throw new Error(`${descriptor.label}: ${error.message}`);
        return performance.now() - start;
    };
    return {
        site: (name) => { site = name; },
        build: async () => {
            const rows = [];
            for (const item of asked) {
                const { descriptor } = item;
                const entry = descriptor.compute?.entryPoint ?? descriptor.fragment?.entryPoint;
                const ms = await built(item);
                rows.push(`${item.site}\\t${descriptor.label} (${entry ?? 'depth only'})\\t${ms}`);
            }
            return rows.join('\\n');
        },
    };
";

/// Resolves to one line per pipeline: who creates it, its label and its milliseconds.
#[wasm_bindgen]
pub async fn costs() -> Result<String, JsValue> {
    let adapter = adapter().await?;
    let (device, queue) = adapter
        .request_device(&gpu::device_descriptor(&adapter))
        .await
        .map_err(text)?;
    // The layouts the recording hands out do not fit what is bound to them.
    device.on_uncaptured_error(std::sync::Arc::new(|_| {}));
    let recorder = js_sys::Function::new_no_args(RECORD).call0(&JsValue::NULL)?;
    record(&device, &queue, &recorder)?;
    let build: js_sys::Function = js_sys::Reflect::get(&recorder, &"build".into())?.dyn_into()?;
    let table: js_sys::Promise = build.call0(&JsValue::NULL)?.dyn_into()?;
    wasm_bindgen_futures::JsFuture::from(table)
        .await?
        .as_string()
        .ok_or_else(|| "no table".into())
}

pub fn record(device: &w::Device, queue: &w::Queue, recorder: &JsValue) -> Checked<()> {
    let name: js_sys::Function = js_sys::Reflect::get(recorder, &"site".into())
        .ok()
        .and_then(|site| site.dyn_into().ok())
        .ok_or("no recorder")?;
    let site = |of: &str| drop(name.call1(&JsValue::NULL, &of.into()));
    let depth = gpu::DEPTH_FORMAT;
    let size = w::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };

    // Lazy already: nothing may be recorded under this name.
    site("lighting");
    let pipe = LightingPipeline::new(device, queue, COLOR, SIZE, SIZE, SIZE);
    let lit = &pipe.renderer.lit_bgl;
    site("post");
    drop(vela::post::PostProcessor::new(
        device,
        COLOR,
        Default::default(),
    ));
    site("glass");
    let glass = vela::optics::gpu::Renderer::new(device, size);
    // Created with the first glass behind a post chain.
    drop(vela::optics::gpu::pipeline(
        device,
        &glass.lenses.layout,
        &glass.shader,
        "lens_vs",
        "lens_motion_fs",
        Some(w::CompareFunction::Greater),
    ));
    site("hud");
    let mut hud = Hud::with_depth_format(device, COLOR, Some(depth));
    site("hud images");
    hud.images.ensure_pipelines(device);
    site("debug lines");
    drop(DebugDraw::new(device, COLOR, depth, CAPACITY as usize));
    site("forward renderer");
    drop(gpu::Renderer::new(device, COLOR, SIZE));
    site("instance updates");
    drop(gpu::pool::instances::InstanceScatterState::new(device));
    site("skinning");
    drop(gpu::skinning::SkinningPipeline::new(device));
    site("skinning motion");
    drop(lighting::motion::deformation::DeformationHistory::pipeline(
        device,
    ));
    site("blur mips");
    drop(lighting::gpu_mip_blur::MipPass::new(
        device,
        &pipe.renderer.screen,
    ));
    site("decals");
    drop(lighting::HdrDecalsPass::new(device, lit, CAPACITY as usize));
    site("water");
    drop(lighting::HdrWaterPass::new(device, lit));
    site("water patch");
    drop(gpu::effects::WaterPatch::new(
        device,
        COLOR,
        [CAPACITY; 2],
        1.,
    ));
    site("liquid");
    drop(gpu::liquid::LiquidPass::new(device, COLOR, size, CAPACITY));
    site("lit liquid");
    drop(lighting::HdrLiquidResolve::new(device, lit));
    site("crawlers");
    drop(lighting::CrawlerHdrPass::new(
        device,
        lit,
        CAPACITY as usize,
    ));
    site("clouds");
    drop(gpu::cloud::CloudRenderer::new(device, COLOR));
    site("particles");
    drop(vela::particles::gpu::Pipeline::new(
        device,
        COLOR,
        Some(depth),
    ));
    Ok(())
}
