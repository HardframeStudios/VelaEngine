//! cargo run --features gpu --example capture
#[cfg(not(target_arch = "wasm32"))]
mod common;
#[cfg(not(target_arch = "wasm32"))]
#[path = "common/readback.rs"]
mod readback;
#[cfg(target_arch = "wasm32")]
fn main() {}
#[cfg(not(target_arch = "wasm32"))]
fn main() -> common::Result<()> {
    use common::*;
    use vela::gpu::{self, wgpu as w};
    let instance = w::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let (width, height) = (960, 600);
    let mut garden = Garden::new()?;
    garden.step(std::time::Duration::ZERO, width, height)?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let size = w::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let color = device.create_texture(&w::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = color.create_view(&Default::default());
    let depth = gpu::depth_texture(&device, width, height);
    let mut renderer = gpu::Renderer::new(&device, format, SHADOW);
    renderer.prepare(&queue, &garden.view, garden.light, Some(&garden.shadows))?;
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.draw_shadows(&mut encoder);
    renderer.draw(&mut gpu::begin_pass(&mut encoder, &target, &depth, CLEAR));
    queue.submit([encoder.finish()]);
    readback::save(&device, &queue, &color, "capture.ppm")
}
