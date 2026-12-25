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
    shader::gpu_bridge::{AnyPipeline, PipelineSet},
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

    // Building under the recording only describes a pipeline.
    let take = |of: &str, set: &PipelineSet| {
        site(of);
        set.build();
    };
    let one = |of: &str, pipeline: AnyPipeline| {
        site(of);
        pipeline.build();
    };
    let pipe = LightingPipeline::new(device, queue, COLOR, SIZE, SIZE, SIZE);
    let lit = &pipe.renderer.lit_bgl;
    let post = vela::post::PostProcessor::new(device, COLOR, Default::default());
    take("post", &post.pipelines.all());
    take("glass", &vela::optics::gpu::Pipelines::new(device).all());
    let mut hud = Hud::with_depth_format(device, COLOR, Some(depth));
    take("hud", &hud.pipelines());
    hud.images.ensure_pipelines(device);
    take("hud images", &hud.pipelines());
    let lines = DebugDraw::new(device, COLOR, depth, CAPACITY as usize);
    take("debug lines", &lines.pipelines());
    let updates = gpu::pool::instances::ScatterPipeline::new(device);
    one("instance updates", (&updates.pipeline).into());
    let skinning = gpu::skinning::SkinningPipeline::new(device);
    one("skinning", (&skinning.pipeline).into());
    let motion = lighting::motion::deformation::DeformationPipeline::new(device);
    one("skinning motion", (&motion.pipeline).into());
    let mips = &pipe.renderer.vis_resolve.mip_pipelines;
    one("blur mips", (&mips.pipeline).into());
    one("blur mips", (&mips.pipeline_linear).into());
    let decals = lighting::HdrDecalsPass::new(device, lit, CAPACITY as usize);
    one("decals", (&decals.pipeline).into());
    let water = lighting::HdrWaterPass::new(device, lit);
    one("water", (&water.pipeline).into());
    if let Some(patch) = gpu::effects::WaterPatch::new(device, COLOR, [CAPACITY; 2], 1.) {
        one("water patch", (&patch.stream.pipeline).into());
    }
    if let Some(liquid) = gpu::liquid::LiquidPass::new(device, COLOR, size, CAPACITY) {
        one("liquid", (&liquid.splat.pipeline).into());
        one("liquid", (&liquid.composite).into());
    }
    let liquid = lighting::HdrLiquidResolve::new(device, lit);
    one("lit liquid", (&liquid.pipeline).into());
    let crawlers = lighting::CrawlerHdrPass::new(device, lit, CAPACITY as usize);
    one("crawlers", (&crawlers.pipeline).into());
    let clouds = gpu::cloud::CloudRenderer::pipelines(device, COLOR, false);
    take("clouds", &clouds.all());
    let particles = vela::particles::gpu::Pipeline::new(device, COLOR, Some(depth));
    take("particles", &particles.pipelines());
    // The only constructor left that builds at once: its bind groups come from the pipelines.
    site("forward renderer");
    drop(gpu::Renderer::new(device, COLOR, SIZE));
    Ok(())
}
