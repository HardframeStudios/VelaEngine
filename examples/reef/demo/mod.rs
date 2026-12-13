mod ocean;
#[path = "../../common/readback.rs"]
mod readback;
#[cfg(all(
    feature = "desktop",
    not(any(target_os = "ios", target_os = "android"))
))]
mod window;

use ocean::{CLEAR, Ocean, SHADOW};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    prelude::*,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/reef.wgsl"));
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
struct Options {
    assets: PathBuf,
    fish: usize,
    frames: Option<u32>,
    shadows: bool,
    lod: bool,
    hud: bool,
    headless: bool,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut opts = Self {
            assets: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/reef/assets"),
            fish: 24576,
            frames: None,
            shadows: true,
            lod: true,
            hud: true,
            headless: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--headless" => opts.headless = true,
                "--no-shadows" => opts.shadows = false,
                "--no-lod" => opts.lod = false,
                "--no-hud" => opts.hud = false,
                "--assets" => opts.assets = args.next().ok_or("expected --assets DIR")?.into(),
                "--fish" => {
                    opts.fish = args.next().ok_or("expected --fish N")?.parse()?;
                    if opts.fish > 500_000 {
                        return Err("--fish must be in 0..=500000".into());
                    }
                }
                "--frames" => {
                    let n = args.next().ok_or("expected --frames N")?.parse()?;
                    if n == 0 {
                        return Err("--frames must be positive".into());
                    }
                    opts.frames = Some(n);
                }
                _ => return Err(format!("unknown argument: {arg}").into()),
            }
        }
        Ok(opts)
    }
}
pub fn run() -> Result<()> {
    if std::env::args().skip(1).any(|s| s == "--help" || s == "-h") {
        println!(
            "reef [--headless] [--frames N] [--fish 0..500000] [--assets DIR] \
                  [--no-shadows] [--no-lod] [--no-hud]\n\
                  Desktop: Space pause, arrows orbit/zoom, L lod, S shadows, H hud, R reload, Esc exit.\n\
                  Headless: writes reef.ppm and a final JSON statistics line."
        );
        return Ok(());
    }
    let options = Options::parse()?;
    let ocean = Ocean::new(&options)?;
    #[cfg(all(
        feature = "desktop",
        not(any(target_os = "ios", target_os = "android"))
    ))]
    if !options.headless {
        return window::run(options, ocean);
    }
    headless(options, ocean)
}

struct Demo {
    opts: Options,
    ocean: Ocean,
    view: RenderList,
    shadows: RenderList,
    device: w::Device,
    queue: w::Queue,
    renderer: gpu::Renderer,
    depth: w::TextureView,
    hud: Hud,
    timer: Option<gpu::PassTimer>,
    color_ms: Option<f64>,
    frames: FrameTimes,
    last: Option<Instant>,
    status: String,
    zoom: f32,
    orbit: f32,
    paused: bool,
}
impl Demo {
    fn new(
        opts: Options,
        ocean: Ocean,
        adapter: &w::Adapter,
        format: w::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let info = adapter.get_info();
        let required_features = adapter.features() & w::Features::TIMESTAMP_QUERY;
        println!(
            "{} / {:?} | {width}x{height} | GPU timestamps: {}",
            info.name,
            info.backend,
            !required_features.is_empty()
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            required_features,
            ..Default::default()
        }))?;
        let timer = gpu::PassTimer::new(&device, &queue);
        let renderer = gpu::Renderer::with_shader(&device, format, SHADOW, SHADER);
        let depth = gpu::depth_texture(&device, width, height);
        let hud = Hud::new(&device, format);
        Ok(Self {
            opts,
            ocean,
            device,
            queue,
            renderer,
            depth,
            hud,
            timer,
            frames: FrameTimes::default(),
            last: None,
            color_ms: None,
            view: RenderList::new(),
            shadows: RenderList::new(),
            status: String::new(),
            zoom: 19.,
            orbit: 0.,
            paused: false,
        })
    }
    fn draw(
        &mut self,
        target: &w::TextureView,
        width: u32,
        height: u32,
        fixed: bool,
    ) -> Result<()> {
        let now = Instant::now();
        let elapsed = self.last.replace(now).map(|prev| now - prev);
        if let Some(dt) = elapsed {
            self.frames.record(dt);
        }
        let step = Duration::from_secs_f64(1. / 60.);
        let dt = if self.paused {
            Duration::ZERO
        } else if fixed {
            step
        } else {
            elapsed.unwrap_or(step)
        };
        self.orbit += dt.as_secs_f32().min(0.25) * 0.074;
        self.ocean
            .position_camera(self.zoom, self.orbit, self.opts.lod)?;
        let updated = self.ocean.app.step(dt).transforms;
        let sim = now.elapsed();
        let scene = &self.ocean.app.world.scene;
        self.view.extract(scene, self.ocean.camera, width, height)?;
        if self.opts.shadows {
            self.shadows
                .extract(scene, self.ocean.sun, SHADOW, SHADOW)?;
        }
        let extract = now.elapsed() - sim;
        self.renderer.time_seconds = self.ocean.app.world.time.elapsed().as_secs_f32();
        let shadow = self.opts.shadows.then_some(&self.shadows);
        self.renderer
            .prepare(&self.queue, &self.view, self.ocean.light, shadow)?;
        let prep = now.elapsed() - sim - extract;
        if let Some(ms) = self.timer.as_mut().and_then(gpu::PassTimer::take_ms) {
            self.color_ms = Some(ms);
        }
        self.telemetry(width, height, updated, [sim, extract, prep]);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.draw_shadows(&mut encoder);
        {
            let timestamps = self.timer.as_ref().and_then(gpu::PassTimer::writes);
            let mut pass =
                gpu::begin_pass_timed(&mut encoder, target, &self.depth, CLEAR, timestamps);
            self.renderer.draw(&mut pass);
            if self.opts.hud {
                self.hud.draw(&self.device, &self.queue, &mut pass);
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    fn telemetry(&mut self, width: u32, height: u32, updated: usize, times: [Duration; 3]) {
        use std::fmt::Write;
        let s = self.frames.summary();
        let v = self.view.stats();
        let shadow = self.opts.shadows.then_some(&self.shadows);
        let draws = self.view.batches().len() + shadow.map_or(0, |l| l.batches().len());
        let triangles = v.triangles + shadow.map_or(0, |l| l.stats().triangles);
        let visible = self.view.instances().len();
        let allocated = self.renderer.buffer_stats();
        let kib = (allocated.geometry_bytes + allocated.instance_bytes) / 1024;
        let upload = (size_of_val(self.view.instances())
            + shadow.map_or(0, |l| size_of_val(l.instances())))
            / 1024;
        let [sim, extract, prep] = times.map(|d| d.as_secs_f64() * 1000.);
        self.status.clear();
        writeln!(
            self.status,
            "{:5.1} FPS   {:5.2} ms   P95 {:5.2}",
            s.fps, s.mean_ms, s.p95_ms
        )
        .unwrap();
        writeln!(
            self.status,
            "SIM {sim:.2}  VIEW {extract:.2}  PREP {prep:.2} ms"
        )
        .unwrap();
        self.status.push_str("GPU COLOR ");
        if let Some(ms) = self.color_ms {
            write!(self.status, "{ms:.2} ms").unwrap();
        } else {
            self.status.push_str("n/a");
        }
        writeln!(self.status, "   UPDATED {updated}").unwrap();
        writeln!(self.status, "VISIBLE {visible}   CULLED {}", v.culled).unwrap();
        writeln!(
            self.status,
            "LOD {}   SHADOW {}",
            v.simplified,
            if self.opts.shadows { "ON" } else { "OFF" }
        )
        .unwrap();
        writeln!(self.status, "DRAWS {draws}    TRIS {triangles}").unwrap();
        writeln!(self.status, "BUFFERS {kib} KiB   STREAM {upload} KiB").unwrap();
        write!(
            self.status,
            "5 OBJ   {} B   LOAD {:.2} ms",
            self.ocean.bytes, self.ocean.load_ms
        )
        .unwrap();
        if !self.opts.hud {
            return;
        }
        let scale = if width >= 1260 && height >= 680 {
            2.
        } else {
            1.
        };
        let hud = &mut self.hud;
        hud.begin(width, height);
        let mint = [40, 235, 174, 255];
        let amber = [255, 143, 30, 255];
        hud.rect([8., 8., 320. * scale, 141. * scale], [1, 4, 11, 209]);
        hud.rect([8., 8., 2. * scale, 141. * scale], mint);
        let x = 8. + 9. * scale;
        hud.text(
            [x, 8. + 7. * scale],
            scale,
            mint,
            "VELA / REEF     FRAME TIME   0-33ms",
        );
        for (i, ms) in self.frames.history().enumerate() {
            let h = (ms as f32 * 0.6).round().clamp(1., 20.);
            hud.rect(
                [
                    x + (i as f32 * 2.5).floor() * scale,
                    8. + (38. - h) * scale,
                    2. * scale,
                    h * scale,
                ],
                if ms > 16.67 { amber } else { mint },
            );
        }
        hud.text(
            [x, 8. + 45. * scale],
            scale,
            [210, 239, 255, 255],
            &self.status,
        );
    }
}

fn headless(opts: Options, ocean: Ocean) -> Result<()> {
    let count = opts.frames.unwrap_or(120);
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Demo::new(opts, ocean, &adapter, format, WIDTH, HEIGHT)?;
    let texture = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("reef capture"),
        size: w::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    for _ in 0..4 {
        demo.draw(&target, WIDTH, HEIGHT, true)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    let start = Instant::now();
    for _ in 0..count {
        demo.draw(&target, WIDTH, HEIGHT, true)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{}\n{count} frames in {seconds:.3}s | {:.2} FPS including GPU drain (4 warmups excluded)",
        demo.status,
        f64::from(count) / seconds
    );
    readback::save(&demo.device, &demo.queue, &texture, "reef.ppm")?;
    // Keep the last line machine-readable without depending on a JSON library.
    let v = demo.view.stats();
    let shadows = demo.opts.shadows.then_some(&demo.shadows);
    let stats = demo.renderer.buffer_stats();
    let color_ms = demo
        .timer
        .as_mut()
        .and_then(gpu::PassTimer::take_ms)
        .or(demo.color_ms)
        .map_or_else(|| "null".into(), |ms| ms.to_string());
    println!(
        concat!(
            r#"{{"frames":{},"fps":{:.3},"fish":{},"asset_bytes":{},"load_ms":{:.3},"#,
            r#""visible":{},"culled":{},"simplified":{},"draws":{},"triangles":{},"#,
            r#""shadow_draws":{},"shadow_triangles":{},"buffer_bytes":{},"gpu_color_ms":{}}}"#,
        ),
        count,
        f64::from(count) / seconds,
        demo.opts.fish,
        demo.ocean.bytes,
        demo.ocean.load_ms,
        demo.view.instances().len(),
        v.culled,
        v.simplified,
        demo.view.batches().len(),
        v.triangles,
        shadows.map_or(0, |s| s.batches().len()),
        shadows.map_or(0, |s| s.stats().triangles),
        stats.geometry_bytes + stats.instance_bytes,
        color_ms
    );
    Ok(())
}
