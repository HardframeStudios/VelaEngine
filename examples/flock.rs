//! cargo run --release --example flock
//! 16,384 animated wave LOD spheres in a live visual GUI window (`--headless` for CLI timing).
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[path = "common/gui.rs"]
mod gui;

use std::time::{Duration, Instant};
use vela::prelude::*;

struct Wave(f32);

struct FlockScene {
    app: App,
    camera: Object,
    list: RenderList,
    light: Light,
    sim_extract_ms: f64,
}

impl FlockScene {
    fn new() -> anyhow::Result<Self> {
        let mut app = App::new();
        let scene = &mut app.world.scene;
        scene.reserve(16385);
        let camera = scene
            .add("lens")
            .at(0., 5., 13.)
            .look_at(Vec3::new(0., 0., 3.))
            .with(Camera::default())
            .id();
        let fine = Geometry::sphere(0.083, 12)?;
        let coarse = Geometry::sphere(0.083, 5)?;
        let template = Mesh::new(fine, Vec3::ONE).with_lod(coarse, 0.016)?;
        for z in -64..64 {
            for x in -64..64 {
                let (x, z) = (x as f32 * 0.19, z as f32 * 0.19);
                let phase = (x * x + z * z).sqrt() * 1.7 + z * 0.6;
                let color = Vec3::new(0.03, 0.22, 0.95)
                    .lerp(Vec3::new(1., 0.22, 0.06), 0.5 + 0.5 * (phase * 0.35).cos());
                let mut mesh = template.clone();
                mesh.material.color = color;
                scene.add("").at(x, 0., z).with(mesh).with(Wave(phase));
            }
        }
        app.add_system(Stage::Update, |w| {
            let time = w.time.elapsed().as_secs_f32();
            w.scene
                .animate::<Wave>(|_, t, wave| t.position.y = 0.55 * (wave.0 - time * 2.).sin());
        });
        Ok(Self {
            app,
            camera,
            list: RenderList::new(),
            light: Light::default(),
            sim_extract_ms: 0.0,
        })
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
impl gui::GuiScene for FlockScene {
    fn step(
        &mut self,
        dt: Duration,
        width: u32,
        height: u32,
        paused: bool,
    ) -> anyhow::Result<gui::FrameInfo> {
        let t0 = Instant::now();
        self.app.step(if paused { Duration::ZERO } else { dt });
        self.list
            .extract(&self.app.world.scene, self.camera, width, height)?;
        self.sim_extract_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let st = self.list.stats();
        Ok(gui::FrameInfo {
            light: self.light,
            hud_lines: format!(
                "SIM+VIEW {:.2} ms   VISIBLE {}   CULLED {}\nLOD {}   TRIS {}   BATCHES {}",
                self.sim_extract_ms,
                self.list.instances().len(),
                st.culled,
                st.simplified,
                st.triangles,
                self.list.batches().len()
            ),
        })
    }
    fn view(&self) -> &RenderList {
        &self.list
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let headless = args.iter().any(|a| a == "--headless");
    let frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .map(|w| w[1].parse::<u32>())
        .transpose()?
        .or_else(|| args.first().and_then(|s| s.parse::<u32>().ok()));

    let mut flock = FlockScene::new()?;
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    if !headless {
        return gui::run(
            gui::GuiConfig {
                title: "Flock (16,384 Wave LOD Spheres)".into(),
                width: 960,
                height: 540,
                shadow_size: 1,
                clear: Vec3::new(0.004, 0.01, 0.025),
                frames,
                capture_path: Some("flock.ppm".into()),
            },
            flock,
        );
    }

    let count = frames.unwrap_or(120).max(1);
    let dt = Duration::from_secs_f64(1. / 60.);
    for _ in 0..8 {
        flock.app.step(dt);
        flock
            .list
            .extract(&flock.app.world.scene, flock.camera, 960, 540)?;
    }
    let start = Instant::now();
    for _ in 0..count {
        flock.app.step(dt);
        flock
            .list
            .extract(&flock.app.world.scene, flock.camera, 960, 540)?;
    }
    println!(
        "{:?}/frame over {count} frames, {:?}, {} batches",
        start.elapsed() / count,
        flock.list.stats(),
        flock.list.batches().len()
    );
    #[cfg(feature = "software")]
    {
        let mut canvas = Canvas::new(960, 540)?;
        canvas.render(&flock.list, flock.light, Vec3::new(0.004, 0.01, 0.025));
        canvas.write_ppm(std::fs::File::create("flock.ppm")?)?;
    }
    Ok(())
}
