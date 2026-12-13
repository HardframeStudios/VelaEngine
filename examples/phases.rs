//! cargo run --release --example phases
//! Live visual hot-path profiler: median ns/object for animate, update_world, extract, and get.
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[path = "common/gui.rs"]
mod gui;

use std::time::{Duration, Instant};
use vela::prelude::*;

struct Wave(f32);

struct PhaseScene {
    scene: Scene,
    camera: Object,
    ids: Vec<Object>,
    list: RenderList,
    light: Light,
    time: f32,
    samples: [Vec<Duration>; 4],
    checksum: f32,
}

impl PhaseScene {
    fn new(side: i32) -> anyhow::Result<Self> {
        let mut scene = Scene::new();
        let camera = scene
            .add("lens")
            .at(0., 5., 13.)
            .look_at(Vec3::new(0., 0., 3.))
            .with(Camera::default())
            .id();
        let template = Mesh::new(Geometry::sphere(0.083, 12)?, Vec3::ONE)
            .with_lod(Geometry::sphere(0.083, 5)?, 0.016)?;
        let mut ids = Vec::new();
        for z in -side..side {
            for x in -side..side {
                let (x, z) = (x as f32 * 0.19, z as f32 * 0.19);
                let phase = (x * x + z * z).sqrt() * 1.7 + z * 0.6;
                let mut m = template.clone();
                m.material.color = Vec3::new(0.10, 0.55, 0.98)
                    .lerp(Vec3::new(0.96, 0.42, 0.14), 0.5 + 0.5 * (phase * 0.4).cos());
                ids.push(scene.add("").at(x, 0., z).with(m).with(Wave(phase)).id());
            }
        }
        Ok(Self {
            scene,
            camera,
            ids,
            list: RenderList::new(),
            light: Light::default(),
            time: 0.0,
            samples: Default::default(),
            checksum: 0.0,
        })
    }

    fn measure_frame(
        &mut self,
        width: u32,
        height: u32,
        dt_s: f32,
        record: bool,
    ) -> anyhow::Result<[f64; 4]> {
        self.time += dt_s;
        let t = self.time;
        let start = Instant::now();
        self.scene
            .animate::<Wave>(|_, tr, wave| tr.position.y = 0.55 * (wave.0 - t * 2.).sin());
        let animated = Instant::now();
        self.scene.update_world();
        let synced = Instant::now();
        self.list.extract(&self.scene, self.camera, width, height)?;
        let extracted = Instant::now();
        for &id in &self.ids {
            self.checksum += self
                .scene
                .get::<Wave>(std::hint::black_box(id))
                .map_or(0., |w| w.0);
        }
        let read = Instant::now();
        let stamps = [start, animated, synced, extracted, read];
        let mut cur = [0.0; 4];
        for (i, pair) in stamps.windows(2).enumerate() {
            let d = pair[1] - pair[0];
            cur[i] = d.as_nanos() as f64 / self.ids.len().max(1) as f64;
            if record {
                if self.samples[i].len() >= 256 {
                    self.samples[i].remove(0);
                }
                self.samples[i].push(d);
            }
        }
        Ok(cur)
    }

    fn medians(&self) -> [f64; 4] {
        let n = self.ids.len().max(1) as f64;
        std::array::from_fn(|i| {
            if self.samples[i].is_empty() {
                return 0.0;
            }
            let mut copy = self.samples[i].clone();
            copy.sort_unstable();
            copy[copy.len() / 2].as_nanos() as f64 / n
        })
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
impl gui::GuiScene for PhaseScene {
    fn step(
        &mut self,
        dt: Duration,
        width: u32,
        height: u32,
        paused: bool,
    ) -> anyhow::Result<gui::FrameInfo> {
        let dt_s = if paused {
            0.0
        } else {
            dt.as_secs_f32().min(0.1)
        };
        self.measure_frame(width, height, dt_s, !paused)?;
        let [anim, sync, ext, get] = self.medians();
        Ok(gui::FrameInfo {
            light: self.light,
            hud_lines: format!(
                "{} OBJECTS   MEDIAN ns/obj (rolling 256)\nANIM {anim:.1}  SYNC {sync:.1}  EXTRACT {ext:.1}  GET {get:.1}",
                self.ids.len()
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
    let mut frames: Option<usize> = None;
    let mut side: i32 = 64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--headless" => {}
            "--frames" if i + 1 < args.len() => {
                frames = Some(args[i + 1].parse()?);
                i += 1;
            }
            "--side" if i + 1 < args.len() => {
                side = args[i + 1].parse()?;
                i += 1;
            }
            val => {
                if frames.is_none() {
                    frames = Some(val.parse()?);
                } else {
                    side = val.parse()?;
                }
            }
        }
        i += 1;
    }
    if side <= 0 || frames == Some(0) {
        anyhow::bail!("usage: phases [--headless] [--frames N] [--side S]");
    }

    let mut phases = PhaseScene::new(side)?;
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    if !headless {
        return gui::run(
            gui::GuiConfig {
                title: format!("Phases Profiler ({} objects)", phases.ids.len()),
                width: 960,
                height: 540,
                shadow_size: 1,
                clear: Vec3::new(0.005, 0.01, 0.025),
                frames: frames.map(|n| n as u32),
                capture_path: None,
            },
            phases,
        );
    }

    let count = frames.unwrap_or(2000);
    const WARM_UP: usize = 50;
    for frame in 0..count + WARM_UP {
        phases.measure_frame(960, 540, 1.0 / 60.0, frame >= WARM_UP)?;
    }
    let [animate, sync, extract, get] = phases.medians();
    println!(
        "{} objects, median of {} samples, ns/object: animate {animate:.1} | \
         update_world {sync:.1} | extract {extract:.1} | get {get:.1}",
        phases.ids.len(),
        phases.samples[0].len()
    );
    println!(
        "{:?}, {} batches (checksum {:e})",
        phases.list.stats(),
        phases.list.batches().len(),
        phases.checksum
    );
    Ok(())
}
