//! cargo run --release --example capture
#[cfg(not(target_arch = "wasm32"))]
mod common;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[path = "common/gui.rs"]
mod gui;
#[cfg(any(target_os = "android", target_os = "ios"))]
#[path = "common/readback.rs"]
mod readback;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
use gui::readback;

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> common::Result<()> {
    use common::*;
    use std::time::Duration;
    use vela::{
        gpu::{self, wgpu as w},
        prelude::*,
    };

    let args: Vec<String> = std::env::args().skip(1).collect();
    let headless = args.iter().any(|a| a == "--headless");
    let frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .map(|w| w[1].parse::<u32>())
        .transpose()?;

    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    if !headless {
        struct CaptureGui(Garden);
        impl gui::GuiScene for CaptureGui {
            fn step(
                &mut self,
                dt: Duration,
                width: u32,
                height: u32,
                paused: bool,
            ) -> Result<gui::FrameInfo> {
                self.0
                    .step(if paused { Duration::ZERO } else { dt }, width, height)?;
                let st = self.0.view.stats();
                Ok(gui::FrameInfo {
                    light: self.0.light,
                    hud_lines: format!(
                        "GPU CAPTURE   TRIS {}   DRAWS {}\nPress C to save capture.ppm",
                        st.triangles,
                        self.0.view.batches().len()
                    ),
                })
            }
            fn view(&self) -> &RenderList {
                &self.0.view
            }
            fn shadows(&self) -> Option<&RenderList> {
                Some(&self.0.shadows)
            }
        }
        return gui::run(
            gui::GuiConfig {
                title: "GPU Capture".into(),
                width: 960,
                height: 600,
                shadow_size: SHADOW,
                clear: CLEAR,
                frames,
                capture_path: Some("capture.ppm".into()),
            },
            CaptureGui(Garden::new()?),
        );
    }

    let instance = w::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let (width, height) = (960, 600);
    let mut garden = Garden::new()?;
    garden.step(Duration::ZERO, width, height)?;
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
