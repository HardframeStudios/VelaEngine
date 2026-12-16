//! cargo run --release --example atom -- --atoms 1024 --element Kr --temperature 35
//! Free FCC noble-gas crystal with classical molecular dynamics. Each atom
//! instances a shared, illustrative closed-shell density and enlarged nucleus.
#[path = "atom_sim/devtools.rs"]
pub mod devtools;
#[path = "atom_sim/lattice.rs"]
pub mod lattice;
#[path = "atom_sim/model.rs"]
pub mod model;
#[path = "atom_sim/pool.rs"]
pub mod pool;
#[path = "atom_sim/readback.rs"]
pub mod readback;
#[path = "atom_sim/tddft.rs"]
pub mod tddft;
#[path = "atom_sim/window.rs"]
pub mod window;

use anyhow::{Context, Result};
use lattice::{Crystal, ELEMENTS, Element, MAX_ATOMS, STEP_PS};
use model::{init_tddft_atom, pack_atom_cloud};
use pool::{DENSITY_SAMPLES, Rng, WORLD_RADIUS};
use std::{
    f32::consts::TAU,
    fmt::Write,
    num::NonZero,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tddft::{
    TddftAtom, step_kohn_sham_fields, step_quantum_electrons, step_schrodinger_fdtd,
    step_yukawa_nucleus,
};
use vela::{
    diagnostics::FrameTimes,
    gpu::{self, CloudEncode, CloudRenderer, CloudStats, PassTimer, wgpu as w},
    hud::Hud,
    prelude::*,
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const CLEAR: Vec3 = Vec3::new(0.008, 0.014, 0.030);
/// Vertical field of view in degrees.
pub const FOV: f32 = 40.;
pub const ATOM_RADIUS: f32 = 0.55; // σ
pub const ORBIT: f32 = 0.52;
pub const ORBIT_SPEED: f32 = 0.25; // rad/s
pub const TICK: Duration = Duration::from_millis(10);

#[derive(Clone, Debug)]
pub struct Options {
    pub atoms: usize,
    pub element: Element,
    pub temperature: Option<f32>,
    pub density_only: bool,
    pub lod_density: f32,
    pub vsync: bool,
    pub hud: bool,
    pub headless: bool,
    pub software: bool,
    pub frozen: bool,
    pub threads: usize,
    pub split_px: Option<f32>,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub port: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            atoms: 1024,
            element: ELEMENTS[2],
            temperature: None,
            density_only: true,
            lod_density: 0.50,
            vsync: false,
            hud: true,
            headless: false,
            software: false,
            frozen: false,
            threads: 0,
            split_px: None,
            frames: None,
            output: None,
            port: None,
        }
    }
}

impl Options {
    pub fn crystal(&self) -> Crystal {
        let kelvin = self
            .temperature
            .unwrap_or(0.20 * self.element.epsilon_kelvin);
        let mut crystal = Crystal::new(self.element, self.atoms, kelvin);
        if self.atoms >= 4 && kelvin > 0.0 {
            crystal.equilibrate(kelvin);
        }
        crystal
    }

    pub fn display_cloud(&self, data: Arc<CloudData>) -> Arc<CloudData> {
        if self.density_only || self.atoms == 1 {
            data
        } else {
            model::surface_cloud(&data, self.element, 0.5 * WORLD_RADIUS / ATOM_RADIUS)
        }
    }

    pub fn logical_particles(&self) -> u64 {
        (self.atoms * (1 + self.element.nucleons + DENSITY_SAMPLES)) as u64
    }
}

pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--element" => {
                let name = it.next().context("--element requires Ne, Ar, Kr or Xe")?;
                o.element = ELEMENTS
                    .into_iter()
                    .find(|e| {
                        e.isotope[..2].eq_ignore_ascii_case(&name)
                            || e.isotope.eq_ignore_ascii_case(&name)
                    })
                    .context("supported elements: Ne, Ar, Kr, Xe")?;
            }
            "--temperature" => {
                let kelvin = it
                    .next()
                    .context("--temperature requires kelvin")?
                    .parse::<f32>()?;
                anyhow::ensure!(
                    (0.0..=300.0).contains(&kelvin),
                    "temperature must be 0..300 K"
                );
                o.temperature = Some(kelvin);
            }
            "--atoms" => {
                let s = it.next().context("--atoms requires a count")?;
                o.atoms = s.parse::<usize>()?.clamp(1, MAX_ATOMS);
            }
            "--lod" => {
                let s = it.next().context("--lod requires a float")?;
                o.lod_density = s.parse::<f32>()?.max(0.0);
            }
            "--cloud" => o.density_only = true,
            "--surface" => o.density_only = false,
            "--vsync" => o.vsync = true,
            "--no-hud" => o.hud = false,
            "--headless" => o.headless = true,
            "--software" => o.software = true,
            "--threads" => o.threads = it.next().context("--threads requires a count")?.parse()?,
            "--frozen" => o.frozen = true,
            "--split-px" => {
                let split = it
                    .next()
                    .context("--split-px requires a diameter")?
                    .parse::<f32>()?;
                anyhow::ensure!(split.is_finite() && split >= 0.0, "invalid split diameter");
                o.split_px = Some(split);
            }
            "--frames" => {
                let s = it.next().context("--frames requires a count")?;
                o.frames = Some(s.parse::<u32>()?.max(1));
            }
            "--output" => {
                o.output = Some(it.next().context("--output requires a path")?);
            }
            "--port" => {
                let s = it.next().context("--port requires a port")?;
                o.port = Some(s.parse::<u16>()?);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: atom [--element Ne|Ar|Kr|Xe] [--temperature K] [--atoms N] [--cloud|--surface] [--lod F] [--split-px F] [--frozen] [--vsync] [--no-hud] [--headless] [--software] [--threads N] [--frames N] [--output FILE.ppm] [--port P]"
                );
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }
    if o.headless && o.frames.is_none() {
        o.frames = Some(120);
    }
    Ok(o)
}

pub struct TddftAtomPlugin;
impl Plugin for TddftAtomPlugin {
    fn build(self, app: &mut App) {
        app.add_system_at(Stage::FixedUpdate, -30, step_yukawa_nucleus);
        app.add_system_at(Stage::FixedUpdate, -20, step_kohn_sham_fields);
        app.add_system_at(Stage::FixedUpdate, -10, step_schrodinger_fdtd);
        app.add_system_at(Stage::FixedUpdate, 0, step_quantum_electrons);
    }
}

pub struct LiveCloud {
    pub step: u64,
    pub data: Arc<CloudData>,
}

/// Asynchronous 60 Hz TDDFT + Yukawa physics worker publishing `Arc<CloudData>` snapshots
/// so the GPU render loop never stalls on 64³ PDE sweeps.
pub struct TddftWorker {
    pub shared: Arc<Mutex<LiveCloud>>,
    pub paused: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    pub handle: Option<JoinHandle<()>>,
}

impl TddftWorker {
    pub fn initial_atom(element: Element) -> TddftAtom {
        let hw = thread::available_parallelism()
            .map(NonZero::get)
            .unwrap_or(4);
        init_tddft_atom(hw.clamp(1, 16), element)
    }

    pub fn spawn(element: Element, lod_density: f32, frozen: bool) -> Self {
        let init_atom = Self::initial_atom(element);
        let initial_cloud = pack_atom_cloud(&init_atom, lod_density, Vec::new());
        let shared = Arc::new(Mutex::new(LiveCloud {
            step: 0,
            data: initial_cloud,
        }));
        let paused = Arc::new(AtomicBool::new(frozen));
        let stop = Arc::new(AtomicBool::new(false));

        let shared_bg = Arc::clone(&shared);
        let paused_bg = Arc::clone(&paused);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("vela-tddft".into())
            .spawn(move || {
                let mut app = App::with_schedule(Schedule::new(
                    Duration::from_secs_f64(1.0 / 60.0),
                    Duration::from_millis(120),
                    2,
                ));
                app.world.resources.insert(init_atom);
                app.add_plugin(TddftAtomPlugin);

                let fixed_dt = Duration::from_secs_f64(1.0 / 60.0);
                let mut step = 0u64;
                let mut retired: Option<Arc<CloudData>> = None;
                while !stop_bg.load(Ordering::Relaxed) {
                    if paused_bg.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_millis(16));
                        continue;
                    }
                    let tick = Instant::now();
                    app.step(fixed_dt);
                    step += 1;
                    if let Some(atom) = app.world.resources.get::<TddftAtom>() {
                        // Reuse storage only when the renderer has released this snapshot.
                        // A fresh Arc identity invalidates the GPU template cache.
                        let storage = retired
                            .take()
                            .and_then(Arc::into_inner)
                            .map_or_else(Vec::new, |data| data.spheres);
                        let cloud = pack_atom_cloud(atom, lod_density, storage);
                        if let Ok(mut guard) = shared_bg.lock() {
                            guard.step = step;
                            retired = Some(std::mem::replace(&mut guard.data, cloud));
                        }
                    }
                    let spent = tick.elapsed();
                    if spent < fixed_dt {
                        thread::sleep(fixed_dt - spent);
                    }
                }
            })
            .ok();

        Self {
            shared,
            paused,
            stop,
            handle,
        }
    }

    pub fn latest(&self, seen_step: u64) -> Option<(u64, Arc<CloudData>)> {
        let guard = self.shared.lock().ok()?;
        if guard.step > seen_step {
            Some((guard.step, Arc::clone(&guard.data)))
        } else {
            None
        }
    }

    pub fn current(&self) -> (u64, Arc<CloudData>) {
        if let Ok(guard) = self.shared.lock() {
            (guard.step, Arc::clone(&guard.data))
        } else {
            (0, Arc::new(CloudData::default()))
        }
    }
}

impl Drop for TddftWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Scene coordinates are Å. The density template has a compressed radial
/// scale; only the center-to-center distances enter the lattice Hamiltonian.
pub fn camera_eye(zoom: f32, orbit: f32) -> Vec3 {
    Quat::from_rotation_y(orbit) * Vec3::new(0.0, 0.36, 1.0).normalize() * zoom
}

pub fn build_atom_scene(
    crystal: &Crystal,
    cloud: Arc<CloudData>,
) -> (Scene, Object, Vec<Object>, f32) {
    let mut scene = Scene::new();
    scene.background = CLEAR;
    let atoms = crystal.positions.len();
    scene.reserve(atoms + 3);
    let sigma = crystal.element.sigma_angstrom;
    let extent = crystal
        .positions
        .iter()
        .map(|p| p.length())
        .fold(0.0, f32::max);
    let zoom = 1.09 * sigma * (extent + ATOM_RADIUS) / (0.5 * FOV.to_radians()).sin();
    let eye = camera_eye(zoom, ORBIT);
    let camera = scene
        .add("camera")
        .at(eye.x, eye.y, eye.z)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(FOV, 0.1, 600.0))
        .id();
    let light = default_light();
    scene
        .add("sun")
        .at(light.direction.x, light.direction.y, light.direction.z)
        .with(DirectionalLight::new(light.radiance, 1.0));
    scene
        .add("sky")
        .with(HemisphereLight::new(light.sky, light.ground, 1.0));
    let mut atom_ids = Vec::with_capacity(atoms);
    let mut rng = Rng::new(0x5645_4C41_4B52_8401);
    for &site in &crystal.positions {
        let pos = site * sigma;
        // Decorrelate the Monte Carlo dots, without animating a fictitious spin.
        let rotation = Quat::from_axis_angle(rng.unit_dir(), TAU * rng.f32());
        let id = scene
            .add(crystal.element.isotope)
            .at(pos.x, pos.y, pos.z)
            .rotate(rotation)
            .scale(Vec3::splat(ATOM_RADIUS * sigma / WORLD_RADIUS))
            .with(SphereCloud::from_data(Arc::clone(&cloud)))
            .id();
        atom_ids.push(id);
    }
    scene.update_world();
    (scene, camera, atom_ids, zoom)
}

pub fn sync_positions(scene: &mut Scene, ids: &[Object], crystal: &Crystal) -> Result<()> {
    for (&id, &p) in ids.iter().zip(&crystal.positions) {
        scene.transform_mut(id)?.position = p * crystal.element.sigma_angstrom;
    }
    Ok(())
}

pub fn default_light() -> Light {
    Light {
        direction: Vec3::new(-0.46, 0.76, 0.46).normalize(),
        radiance: Vec3::new(4.9, 4.8, 4.6),
        sky: Vec3::new(0.14, 0.22, 0.40),
        ground: Vec3::new(0.03, 0.05, 0.09),
    }
}

pub struct AtomDemo {
    pub opts: Options,
    pub device: w::Device,
    pub queue: w::Queue,
    pub depth: w::TextureView,
    pub cloud: CloudRenderer,
    pub hud: Hud,
    pub timer: Option<PassTimer>,
    pub frames: FrameTimes<120>,
    pub worker: TddftWorker,
    pub physics_step: u64,
    pub scene: Scene,
    pub camera: Object,
    pub atom_ids: Vec<Object>,
    pub view: RenderList,
    pub light: Light,
    pub crystal: Crystal,
    pub accumulator: Duration,
    pub orbit: f32,
    pub zoom: f32,
    pub camera_override: bool,
    pub paused: bool,
    pub last: Option<Instant>,
    pub time: Time,
    pub gpu_ms: Option<f64>,
    pub last_stats: CloudStats,
    pub present_label: String,
    pub status: String,
    pub dt_bridge: devtools::AtomDevtools,
}

impl AtomDemo {
    pub fn new(
        opts: Options,
        adapter: &w::Adapter,
        format: w::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let depth = gpu::depth_texture(&device, width, height);
        let mut cloud = CloudRenderer::new(&device, format);
        if let Some(split) = opts.split_px {
            cloud.split_px = split;
        }
        let hud = Hud::new(&device, format);
        let timer = PassTimer::new(&device, &queue);
        let paused = opts.frozen;
        // Pause background TDDFT worker in headless mode so benchmarks and `--output` are deterministic.
        let worker = TddftWorker::spawn(opts.element, opts.lod_density, paused || opts.headless);
        let (physics_step, initial_data) = worker.current();
        let crystal = opts.crystal();
        let (scene, camera, atom_ids, zoom) =
            build_atom_scene(&crystal, opts.display_cloud(initial_data));
        let dt_bridge = devtools::AtomDevtools::start(opts.port, opts.headless);

        Ok(Self {
            opts,
            device,
            queue,
            depth,
            cloud,
            hud,
            timer,
            frames: FrameTimes::default(),
            worker,
            physics_step,
            scene,
            camera,
            atom_ids,
            view: RenderList::new(),
            light: default_light(),
            crystal,
            accumulator: Duration::ZERO,
            orbit: ORBIT,
            zoom,
            camera_override: false,
            paused,
            last: None,
            time: Time::default(),
            gpu_ms: None,
            last_stats: CloudStats::default(),
            present_label: "Offscreen".into(),
            status: String::with_capacity(384),
            dt_bridge,
        })
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.worker.paused.store(self.paused, Ordering::Relaxed);
    }

    pub fn set_atom_count(&mut self, atoms: usize) {
        let clamped = atoms.clamp(1, MAX_ATOMS);
        if clamped == self.opts.atoms {
            return;
        }
        self.opts.atoms = clamped;
        let (step, data) = self.worker.current();
        self.physics_step = step;
        self.crystal = self.opts.crystal();
        self.accumulator = Duration::ZERO;
        let (scene, camera, atom_ids, zoom) =
            build_atom_scene(&self.crystal, self.opts.display_cloud(data));
        self.scene = scene;
        self.camera = camera;
        self.atom_ids = atom_ids;
        self.zoom = zoom;
        self.orbit = ORBIT;
        self.camera_override = false;
    }

    pub fn set_cloud(&mut self, (step, data): (u64, Arc<CloudData>)) {
        self.physics_step = step;
        let data = self.opts.display_cloud(data);
        for &id in &self.atom_ids {
            if let Some(sc) = self.scene.get_mut::<SphereCloud>(id) {
                sc.set_data(Arc::clone(&data));
            }
        }
    }

    pub fn draw(
        &mut self,
        target: &w::TextureView,
        width: u32,
        height: u32,
        sync_after: bool,
    ) -> Result<()> {
        let frame_start = Instant::now();
        let now = frame_start;
        let dt = self.last.replace(now).map(|p| now - p);
        if let Some(d) = dt {
            self.frames.record(d);
            self.time.delta = d;
            self.time.elapsed += d;
        }
        self.time.frame += 1;

        let was_paused = self.paused;
        let (step_once, edited) = self
            .dt_bridge
            .poll_command(&mut self.scene, &mut self.paused);
        if self.paused != was_paused && !self.opts.headless {
            self.worker.paused.store(self.paused, Ordering::Relaxed);
        }
        if edited == Some(self.camera)
            && let Ok(tr) = self.scene.transform(self.camera)
        {
            self.zoom = tr.position.length().max(0.5);
            self.orbit = tr.position.x.atan2(tr.position.z).rem_euclid(TAU);
            self.camera_override = true;
        }

        if !self.paused || step_once {
            self.camera_override = false;
            // Bound catch-up after window stalls. Headless renders and DevTools Step advance by
            // one physical step per frame, independent of machine throughput.
            let step_dt = if self.opts.headless || step_once {
                TICK
            } else {
                dt.unwrap_or_default().min(5 * TICK)
            };
            self.orbit = (self.orbit + step_dt.as_secs_f32() * ORBIT_SPEED).rem_euclid(TAU);
            self.accumulator += step_dt;
            if self.accumulator >= TICK {
                while self.accumulator >= TICK {
                    self.crystal.step();
                    self.accumulator -= TICK;
                }
                sync_positions(&mut self.scene, &self.atom_ids, &self.crystal)?;
            }
            if let Some(snapshot) = self.worker.latest(self.physics_step) {
                self.set_cloud(snapshot);
            }
        }
        self.time.tick = self.crystal.steps;

        if !self.camera_override {
            let eye = camera_eye(self.zoom, self.orbit);
            if let Ok(tr) = self.scene.transform_mut(self.camera) {
                tr.position = eye;
                tr.look_at(Vec3::ZERO, Vec3::Y);
            }
        }

        self.scene.update_world();
        self.light = Light::from_scene(&self.scene);
        self.view.extract(&self.scene, self.camera, width, height)?;

        if let Some(ms) = self.timer.as_mut().and_then(PassTimer::take_ms) {
            self.gpu_ms = Some(ms);
        }
        self.last_stats = self.cloud.poll_stats();
        self.cloud.time_seconds = self.crystal.steps as f32 * STEP_PS;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.cloud.encode_timed(
            &self.queue,
            &mut encoder,
            CloudEncode {
                list: &self.view,
                light: self.light,
                width,
                height,
            },
            self.timer.as_mut(),
        )?;
        self.cloud.request_stats(&mut encoder);

        self.update_hud(width, height)?;
        {
            let ts = self.timer.as_ref().and_then(PassTimer::writes);
            let mut pass =
                gpu::begin_pass_fast(&mut encoder, target, &self.depth, self.scene.background, ts);
            self.cloud.draw(&mut pass);
            if self.opts.hud {
                self.hud.draw(&self.device, &self.queue, &mut pass);
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if sync_after {
            self.device.poll(w::PollType::wait_indefinitely())?;
        }

        let cpu_ms = frame_start.elapsed().as_secs_f64() * 1e3;
        let s = self.frames.summary();
        let logical = self.opts.logical_particles();
        let snap = devtools::AtomSnapshot {
            scene: &self.scene,
            time: self.time,
            camera: self.camera,
            view: &self.view,
            crystal: &self.crystal,
            logical_particles: logical,
            physics_step: self.physics_step,
            stats: self.last_stats,
            gpu_ms: self.gpu_ms,
            wall_ms: s.mean_ms,
            cpu_ms,
        };
        self.dt_bridge.publish(self.paused, &snap);
        Ok(())
    }

    pub fn update_hud(&mut self, width: u32, height: u32) -> std::fmt::Result {
        let s = self.frames.summary();
        let st = self.last_stats;
        self.status.clear();
        writeln!(
            self.status,
            "{} | {} {} | {:.2} ps | {:.1} K{}",
            self.opts.element.isotope,
            self.opts.atoms,
            if self.opts.atoms == 1 {
                "atom"
            } else {
                "atoms"
            },
            self.crystal.steps as f64 * STEP_PS as f64,
            self.crystal.temperature(),
            if self.paused { "  PAUSED" } else { "" }
        )?;
        writeln!(
            self.status,
            "E {:+.2} meV/atom   MD #{}   Cloud #{}",
            self.crystal.energy_mev_per_atom(),
            self.crystal.steps,
            self.physics_step
        )?;
        write!(
            self.status,
            "{:.0} FPS   {:.2} ms   P95 {:.2}",
            s.fps, s.mean_ms, s.p95_ms
        )?;
        if let Some(ms) = self.gpu_ms {
            write!(self.status, "   GPU {ms:.2} ms")?;
        }
        writeln!(
            self.status,
            "\n{} visible   {} samples   {}",
            st.instances_visible, st.particles_scheduled, self.present_label
        )?;
        write!(
            self.status,
            "Arrows: view  1-4: size  C: cloud  Space: pause"
        )?;
        if !self.opts.hud {
            return Ok(());
        }
        let scale = if width >= 1200 && height >= 680 {
            1.25
        } else {
            1.0
        };
        let hud = &mut self.hud;
        hud.begin(width, height);
        let cyan = [56, 224, 255, 255];
        let panel_w = 405.0 * scale;
        let panel_h = 100.0 * scale;
        hud.rect([8.0, 8.0, panel_w, panel_h], [2, 6, 16, 212]);
        hud.rect([8.0, 8.0, 2.5 * scale, panel_h], cyan);
        let x = 8.0 + 9.0 * scale;
        hud.text(
            [x, 8.0 + 7.0 * scale],
            scale,
            cyan,
            if self.opts.atoms == 1 {
                "VELA / ISOLATED ATOM    VALENCE DENSITY"
            } else {
                "VELA / FCC CRYSTAL    LENNARD-JONES 12-6"
            },
        );
        for (i, ms) in self.frames.history().enumerate() {
            let bh = (ms as f32 * 0.9).round().clamp(1.0, 18.0);
            hud.rect(
                [
                    x + (i as f32 * 2.5).floor() * scale,
                    8.0 + (34.0 - bh) * scale,
                    2.0 * scale,
                    bh * scale,
                ],
                if ms > 16.67 {
                    [255, 148, 42, 255]
                } else {
                    cyan
                },
            );
        }
        hud.text(
            [x, 8.0 + 40.0 * scale],
            scale,
            [218, 242, 255, 255],
            &self.status,
        );
        Ok(())
    }
}

pub fn run_headless(opts: Options) -> Result<()> {
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let total = opts.frames.unwrap_or(120);
    let output = opts.output.clone();
    let mut demo = AtomDemo::new(opts, &adapter, format, WIDTH, HEIGHT)?;
    let tex = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("atom headless"),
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
    let view = tex.create_view(&Default::default());
    demo.paused = true;
    for _ in 0..8 {
        demo.draw(&view, WIDTH, HEIGHT, false)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    demo.paused = demo.opts.frozen;
    let mut det_tddft = if !demo.opts.frozen && output.is_some() {
        let mut app = App::with_schedule(Schedule::new(
            Duration::from_secs_f64(1.0 / 60.0),
            Duration::from_millis(120),
            2,
        ));
        app.world
            .resources
            .insert(TddftWorker::initial_atom(demo.opts.element));
        app.add_plugin(TddftAtomPlugin);
        Some((app, 0u64))
    } else {
        None
    };
    let fixed_dt = Duration::from_secs_f64(1.0 / 60.0);
    let t0 = Instant::now();
    for frame_idx in 0..total {
        if let Some((app, step)) = &mut det_tddft
            && frame_idx % 4 == 0
        {
            app.step(fixed_dt);
            *step += 1;
            if let Some(atom) = app.world.resources.get::<TddftAtom>() {
                let cloud = pack_atom_cloud(atom, demo.opts.lod_density, Vec::new());
                demo.set_cloud((*step, cloud));
            }
        }
        demo.draw(&view, WIDTH, HEIGHT, false)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    let elapsed = t0.elapsed().as_secs_f64();
    let fps = total as f64 / elapsed.max(1e-9);
    let st = demo.cloud.poll_stats();
    let logical = demo.opts.logical_particles();
    println!(
        "GPU: {} ({:?}) | {} {} atoms ({:.2}M logical particles) | {} frames in {:.3}s = {:.1} FPS ({:.2} ms/f)",
        info.name,
        info.backend,
        demo.opts.atoms,
        demo.opts.element.isotope,
        logical as f64 / 1e6,
        total,
        elapsed,
        fps,
        elapsed * 1e3 / total as f64
    );
    println!(
        "QAVR v3: vis={} culled={} scheduled={} macro={} micro={} tiles={} overflow={} | cloud step #{}",
        st.instances_visible,
        st.instances_culled,
        st.particles_scheduled,
        st.macro_spheres,
        st.micro_splats,
        st.work_tiles,
        st.macro_overflow,
        demo.physics_step
    );
    report_crystal(&demo.crystal);
    if let Some(path) = output {
        demo.opts.hud = false;
        demo.paused = true;
        demo.draw(&view, WIDTH, HEIGHT, true)?;
        readback::save(&demo.device, &demo.queue, &tex, &path)?;
    }
    Ok(())
}

pub fn report_crystal(crystal: &Crystal) {
    println!(
        "{} | MD #{} | {:.3} ps | {:.3} K | {:.4} meV/atom",
        if crystal.positions.len() == 1 {
            "Isolated"
        } else {
            "FCC"
        },
        crystal.steps,
        crystal.steps as f64 * STEP_PS as f64,
        crystal.temperature(),
        crystal.energy_mev_per_atom()
    );
}

#[cfg(feature = "software")]
pub fn run_software(opts: Options) -> Result<()> {
    // Reuse one density snapshot; the same molecular dynamics drive both backends.
    let initial_data = pack_atom_cloud(
        &TddftWorker::initial_atom(opts.element),
        opts.lod_density,
        Vec::new(),
    );
    let mut crystal = opts.crystal();
    let (mut scene, camera, ids, zoom) =
        build_atom_scene(&crystal, opts.display_cloud(initial_data));
    let mut orbit = ORBIT;
    let mut list = RenderList::new();
    let mut canvas = Canvas::new(WIDTH, HEIGHT)?;
    canvas.cloud_scratch.threads = opts.threads;
    let frames = opts.frames.unwrap_or(5);
    let t0 = Instant::now();
    for _ in 0..frames {
        if !opts.frozen {
            orbit = (orbit + TICK.as_secs_f32() * ORBIT_SPEED).rem_euclid(TAU);
            if let Ok(tr) = scene.transform_mut(camera) {
                tr.position = camera_eye(zoom, orbit);
                tr.look_at(Vec3::ZERO, Vec3::Y);
            }
            crystal.step();
            sync_positions(&mut scene, &ids, &crystal)?;
        }
        scene.update_world();
        let light = Light::from_scene(&scene);
        list.extract(&scene, camera, WIDTH, HEIGHT)?;
        canvas.render_list(&list, light, scene.background);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Software Canvas: {} {} atoms | {} frames in {:.3}s = {:.1} FPS ({:.2} ms/f) | {} threads, {:.1} MiB scratch",
        opts.atoms,
        opts.element.isotope,
        frames,
        elapsed,
        frames as f64 / elapsed.max(1e-9),
        elapsed * 1e3 / frames as f64,
        canvas.cloud_scratch.workers(),
        canvas.cloud_scratch.retained_bytes() as f64 / 1048576.0,
    );
    report_crystal(&crystal);
    if let Some(path) = opts.output {
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path)?);
        canvas.write_ppm(&mut out)?;
        println!("wrote {path}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    if opts.software {
        #[cfg(feature = "software")]
        return run_software(opts);
        #[cfg(not(feature = "software"))]
        anyhow::bail!("--software requires the `software` Cargo feature");
    }
    if opts.headless {
        return run_headless(opts);
    }
    window::run(opts)
}
