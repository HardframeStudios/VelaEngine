//! cargo run --release --example garden
mod common;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[path = "common/gui.rs"]
mod gui;

use common::*;
use std::time::Duration;
use vela::prelude::*;

#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
struct GardenGui(Garden);

#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
impl gui::GuiScene for GardenGui {
    fn step(
        &mut self,
        dt: Duration,
        width: u32,
        height: u32,
        paused: bool,
    ) -> Result<gui::FrameInfo> {
        let step_dt = if paused { Duration::ZERO } else { dt };
        self.0.step(step_dt, width, height)?;
        let st = self.0.view.stats();
        Ok(gui::FrameInfo {
            light: self.0.light,
            hud_lines: format!(
                "OBJECTS {}   TRIS {}   DRAWS {}\nSHADOW TRIS {}   C: save garden.ppm",
                self.0.view.instances().len(),
                st.triangles,
                self.0.view.batches().len(),
                self.0.shadows.stats().triangles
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let headless = args.iter().any(|a| a == "--headless");
    let frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .map(|w| w[1].parse::<u32>())
        .transpose()?;

    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    if !headless {
        return gui::run(
            gui::GuiConfig {
                title: "Sun Garden".into(),
                width: 960,
                height: 600,
                shadow_size: SHADOW,
                clear: CLEAR,
                frames,
                capture_path: Some("garden.ppm".into()),
            },
            GardenGui(Garden::new()?),
        );
    }

    #[cfg(feature = "software")]
    {
        let mut garden = Garden::new()?;
        garden.step(Duration::ZERO, 960, 600)?;
        let mut shadow = vela::software::ShadowMap::new(SHADOW)?;
        shadow.update(&garden.shadows);
        let mut canvas = Canvas::new(960, 600)?;
        canvas.render_lit(&garden.view, garden.light, CLEAR, Some(&shadow));
        canvas.write_ppm(std::fs::File::create("garden.ppm")?)?;
        println!(
            "garden.ppm: {:?}, {} draws",
            garden.view.stats(),
            garden.view.batches().len()
        );
    }
    #[cfg(not(feature = "software"))]
    let _ = (headless, frames);
    Ok(())
}
