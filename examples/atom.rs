//! cargo run --release --example atom -- --atoms 1024
//! cargo run --release --features="devtools" --example atom
//! First-principles Krypton-84 TDDFT + 84-nucleon Yukawa + 14,336-electron Bohmian
//! physical atoms rendered at maximum FPS via Vela's instanced QAVR v3 GPU pipeline.
#[cfg(feature = "devtools")]
#[path = "atom_sim/devtools.rs"]
pub mod devtools;
#[path = "atom_sim/pool.rs"]
pub mod pool;
#[path = "common/readback.rs"]
pub mod readback;
#[path = "atom_sim/tddft.rs"]
pub mod tddft;
#[path = "atom_sim/window.rs"]
pub mod window;

use anyhow::{Context, Result};
use pool::{
    BOHR_HALF, BOHR_MAX, ELECTRON_COUNT, ElectronState, GRID, NUCLEON_COUNT, NucleonBody,
    PROTON_COUNT, Rng, bohr_to_world, in_cutaway, sample_scalar_trilinear,
};
use std::{
    f32::consts::{PI, TAU},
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
pub const PARTICLES_PER_ATOM: usize = 1 + NUCLEON_COUNT + ELECTRON_COUNT;

#[derive(Clone, Debug)]
pub struct Options {
    pub atoms: usize,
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

pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--atoms" => {
                let s = it.next().context("--atoms requires a count")?;
                o.atoms = s.parse::<usize>()?.clamp(1, 16_384);
            }
            "--lod" => {
                let s = it.next().context("--lod requires a float")?;
                o.lod_density = s.parse::<f32>()?.max(0.0);
            }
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
                    "Usage: atom [--atoms N] [--lod F] [--split-px F] [--frozen] [--vsync] [--no-hud] [--headless] [--software] [--threads N] [--frames N] [--output FILE.ppm] [--port P]"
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

#[derive(Clone, Copy, Debug)]
pub struct AtomBody {
    pub base_pos: Vec3,
    pub phase: f32,
    pub spin_axis: Vec3,
    pub spin_speed: f32,
    pub hero: bool,
}

#[inline]
pub fn electron_material(positive: bool, norm_density: f32) -> (Vec3, Vec3) {
    let d = norm_density.clamp(0.0, 1.0);
    let core = d.sqrt();
    if positive {
        let color = Vec3::new(0.06, 0.30, 0.90).lerp(Vec3::new(0.42, 0.90, 1.00), core);
        let emission = Vec3::new(0.008, 0.028, 0.095).lerp(Vec3::new(0.11, 0.30, 0.56), d);
        (color, emission)
    } else {
        let color = Vec3::new(0.18, 0.62, 0.16).lerp(Vec3::new(0.80, 1.00, 0.26), core);
        let emission = Vec3::new(0.010, 0.038, 0.010).lerp(Vec3::new(0.16, 0.32, 0.05), d);
        (color, emission)
    }
}

pub fn init_tddft_atom(threads: usize) -> TddftAtom {
    let mut atom = TddftAtom::new(threads);
    let workers = atom.pool.count;
    atom.converge_scf();

    let mut rng = Rng::new(0xA704_2026_1370_5309);
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..NUCLEON_COUNT {
        let shell = ((i as f32 + 0.5) / NUCLEON_COUNT as f32).cbrt();
        let y = 1.0 - (2.0 * ((i * 11) % NUCLEON_COUNT) as f32 + 1.0) / NUCLEON_COUNT as f32;
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let (s, c) = (golden * i as f32).sin_cos();
        let pos = Vec3::new(r_xy * c, y, r_xy * s) * (0.042 + 0.102 * shell);
        atom.nucleons.push(NucleonBody {
            prev_pos: pos,
            pos,
            vel: rng.unit_dir() * 0.08,
            force: Vec3::ZERO,
            is_proton: i < PROTON_COUNT,
        });
    }

    let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
    let inv_dx = 1.0 / dx;
    let inv_peak = 1.0 / atom.vis_peak.max(1e-9);

    for i in 0..ELECTRON_COUNT {
        let mut pos_bohr = Vec3::new(0.0, 8.0, -8.0);
        for _ in 0..512 {
            let cand_r = 0.55 + (BOHR_MAX - 0.55) * rng.f32().powf(0.58);
            let cand = rng.unit_dir() * cand_r;
            if in_cutaway(cand) {
                continue;
            }
            let nd =
                (sample_scalar_trilinear(cand, inv_dx, &atom.vis_rho) * inv_peak).clamp(0.0, 1.0);
            if nd > 0.024 && rng.f32() <= nd.powf(0.62) {
                pos_bohr = cand;
                break;
            }
        }
        let d =
            (sample_scalar_trilinear(pos_bohr, inv_dx, &atom.vis_rho) * inv_peak).clamp(0.0, 1.0);
        let gp = sample_scalar_trilinear(pos_bohr, inv_dx, &atom.gauge_field);
        let world_pos = bohr_to_world(pos_bohr);
        let sub_seed = rng.next_u64() ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        atom.electron_shards[i % workers].push(ElectronState {
            prev_world: world_pos,
            pos_bohr,
            world_pos,
            density: d,
            gauge_psi: gp,
            phase: rng.f32() * TAU,
            rng: Rng::new(sub_seed),
        });
    }
    atom
}

/// Pack the live Kr-84 Yukawa nucleus (`1` core + `84` interleaved nucleons) and
/// `14,336` cutaway Bohmian electrons into a shared `Arc<CloudData>` template.
pub fn pack_atom_cloud(
    atom: &TddftAtom,
    elapsed: f32,
    lod_density: f32,
    mut spheres: Vec<Sphere>,
) -> Arc<CloudData> {
    spheres.clear();
    spheres.reserve(PARTICLES_PER_ATOM);
    let nuc_rot = Quat::from_rotation_y(0.26 * elapsed);

    spheres.push(Sphere::new(
        Vec3::ZERO,
        0.048,
        Material {
            color: Vec3::new(1.0, 0.30, 0.08),
            emission: Vec3::new(1.10, 0.25, 0.05),
            roughness: 0.35,
            metallic: 0.10,
        },
    ));

    let proton_mat = Material {
        color: Vec3::new(0.98, 0.16, 0.05),
        emission: Vec3::new(0.56, 0.08, 0.02),
        roughness: 0.25,
        metallic: 0.15,
    };
    let neutron_mat = Material {
        color: Vec3::new(0.42, 0.68, 1.00),
        emission: Vec3::new(0.08, 0.16, 0.36),
        roughness: 0.25,
        metallic: 0.34,
    };
    // Coprime stride 37 (gcd(37, 84) == 1) interleaves protons and neutrons evenly in every LOD prefix.
    for k in 0..atom.nucleons.len() {
        let b = atom.nucleons[(k * 37) % atom.nucleons.len()];
        let mat = if b.is_proton { proton_mat } else { neutron_mat };
        spheres.push(Sphere::new(nuc_rot.mul_vec3(b.pos), 0.033, mat));
    }

    for shard in &atom.electron_shards {
        for e in shard {
            let d = e.density;
            let shimmer = 0.90 + 0.16 * (elapsed * 5.4 + e.phase).sin();
            let radius = (0.020 + 0.021 * d.sqrt()) * shimmer;
            let (color, emission) = electron_material(e.gauge_psi >= 0.0, d);
            spheres.push(Sphere::new(
                e.world_pos,
                radius,
                Material {
                    color,
                    emission: emission * shimmer,
                    roughness: 0.42,
                    metallic: 0.05,
                },
            ));
        }
    }

    let pinned = (1 + atom.nucleons.len()) as u32;
    Arc::new(CloudData::new(spheres).with_lod(pinned, lod_density))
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
    pub fn initial_atom() -> TddftAtom {
        let hw = thread::available_parallelism()
            .map(NonZero::get)
            .unwrap_or(4);
        init_tddft_atom(hw.clamp(1, 16))
    }

    pub fn spawn(lod_density: f32, frozen: bool) -> Self {
        let init_atom = Self::initial_atom();
        let initial_cloud = pack_atom_cloud(
            &init_atom,
            0.0,
            lod_density,
            Vec::with_capacity(PARTICLES_PER_ATOM),
        );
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
                    let elapsed = app.world.time.elapsed().as_secs_f32();
                    if let Some(atom) = app.world.resources.get::<TddftAtom>() {
                        // Reuse storage only when the renderer has released this snapshot.
                        // A fresh Arc identity invalidates the GPU template cache.
                        let storage = retired.take().and_then(Arc::into_inner).map_or_else(
                            || Vec::with_capacity(PARTICLES_PER_ATOM),
                            |data| data.spheres,
                        );
                        let cloud = pack_atom_cloud(atom, elapsed, lod_density, storage);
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

pub fn build_atom_scene(atoms: usize, cloud: Arc<CloudData>) -> (Scene, Object, Vec<Object>) {
    let mut scene = Scene::new();
    scene.reserve(atoms + 8);
    let camera = scene
        .add("camera")
        .at(0.18, 1.05, if atoms == 1 { 8.85 } else { 11.2 })
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(40_f32.to_radians(), 0.1, 600.0))
        .id();

    let mut atom_ids = Vec::with_capacity(atoms);
    let hero = scene
        .add("kr84-hero")
        .at(0.0, 0.0, 0.0)
        .with(SphereCloud::from_data(Arc::clone(&cloud)))
        .with(AtomBody {
            base_pos: Vec3::ZERO,
            phase: 0.0,
            spin_axis: Vec3::Y,
            spin_speed: 0.0,
            hero: true,
        })
        .id();
    atom_ids.push(hero);

    let mut rng = Rng::new(0x5645_4C41_4B52_8401);
    let max_r = if atoms > 1 {
        9.8 + 7.2 * ((atoms as f32).cbrt() - 1.0)
    } else {
        0.0
    };
    let z_shift = -0.35 * max_r;

    for k in 1..atoms {
        let r = 9.8 + 7.2 * ((k as f32).cbrt() - 1.0) + rng.signed() * 1.6;
        let mut pos = rng.unit_dir() * r;
        pos.z += z_shift;
        // Keep an unobstructed corridor around the hero atom and camera sightline.
        let dist_origin = pos.length();
        if dist_origin < 8.8 {
            pos = pos.normalize_or_zero() * 9.4;
        }
        if pos.z > -2.5 && pos.z < 16.5 {
            let xy = Vec2::new(pos.x, pos.y);
            if xy.length() < 6.8 {
                let push = if xy.length_squared() > 1e-4 {
                    xy.normalize()
                } else {
                    Vec2::X
                };
                pos.x = push.x * 7.2;
                pos.y = push.y * 7.2;
            }
        }
        let phase = rng.f32() * TAU;
        let spin_axis = rng.unit_dir();
        let spin_speed = 0.18 + rng.f32() * 0.28;
        let id = scene
            .add("kr84-atom")
            .at(pos.x, pos.y, pos.z)
            .rotate(Quat::from_axis_angle(spin_axis, phase))
            .with(SphereCloud::from_data(Arc::clone(&cloud)))
            .with(AtomBody {
                base_pos: pos,
                phase,
                spin_axis,
                spin_speed,
                hero: false,
            })
            .id();
        atom_ids.push(id);
    }

    scene.update_world();
    (scene, camera, atom_ids)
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
    pub sim_time: f32,
    pub orbit: f32,
    pub zoom: f32,
    pub paused: bool,
    pub last: Option<Instant>,
    pub gpu_ms: Option<f64>,
    pub last_stats: CloudStats,
    pub present_label: String,
    pub status: String,
    #[cfg(feature = "devtools")]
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
        let features = adapter.features() & w::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))?;
        let depth = gpu::depth_texture(&device, width, height);
        let mut cloud = CloudRenderer::new(&device, format);
        if let Some(split) = opts.split_px {
            cloud.split_px = split;
        }
        let hud = Hud::new(&device, format);
        let timer = PassTimer::new(&device, &queue);
        let paused = opts.frozen;
        let worker = TddftWorker::spawn(opts.lod_density, paused);
        let (physics_step, initial_data) = worker.current();
        let (scene, camera, atom_ids) = build_atom_scene(opts.atoms, initial_data);
        let zoom = if opts.atoms == 1 { 8.85 } else { 11.2 };
        #[cfg(feature = "devtools")]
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
            sim_time: 0.0,
            orbit: 0.0,
            zoom,
            paused,
            last: None,
            gpu_ms: None,
            last_stats: CloudStats::default(),
            present_label: "Offscreen".into(),
            status: String::with_capacity(384),
            #[cfg(feature = "devtools")]
            dt_bridge,
        })
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.worker.paused.store(self.paused, Ordering::Relaxed);
    }

    pub fn set_atom_count(&mut self, atoms: usize) {
        let clamped = atoms.clamp(1, 16_384);
        if clamped == self.opts.atoms {
            return;
        }
        self.opts.atoms = clamped;
        let (step, data) = self.worker.current();
        self.physics_step = step;
        let (scene, camera, atom_ids) = build_atom_scene(clamped, data);
        self.scene = scene;
        self.camera = camera;
        self.atom_ids = atom_ids;
        self.zoom = if clamped == 1 { 8.85 } else { 11.2 };
        self.orbit = 0.0;
    }

    pub fn sync_live_physics(&mut self) {
        if let Some((step, data)) = self.worker.latest(self.physics_step) {
            self.physics_step = step;
            for &id in &self.atom_ids {
                if let Some(sc) = self.scene.get_mut::<SphereCloud>(id) {
                    sc.set_data(Arc::clone(&data));
                }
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
        }
        if !self.paused {
            let step = dt.map_or(1.0 / 60.0, |d| d.as_secs_f32().min(0.05));
            self.sim_time += step;
        }
        self.sync_live_physics();

        let t = self.sim_time;
        self.scene.animate::<AtomBody>(|_, tr, body| {
            if body.hero {
                let yaw = 0.34 * (t * 0.38).sin();
                let pitch = 0.08 + 0.09 * (t * 0.25).cos();
                let roll = 0.04 * (t * 0.29).sin();
                tr.rotation = (Quat::from_rotation_y(yaw)
                    * Quat::from_rotation_x(pitch)
                    * Quat::from_rotation_z(roll))
                .normalize();
            } else {
                let drift = Vec3::new(
                    0.35 * (t * 0.24 + body.phase).sin(),
                    0.35 * (t * 0.19 + body.phase * 1.3).cos(),
                    0.25 * (t * 0.21 + body.phase * 0.7).sin(),
                );
                tr.position = body.base_pos + drift;
                tr.rotation =
                    Quat::from_axis_angle(body.spin_axis, body.phase + t * body.spin_speed);
            }
        });

        let scale = self.zoom / 8.85;
        let base_eye = Vec3::new(0.18 * scale, 1.05 * scale, self.zoom);
        let eye = Quat::from_rotation_y(self.orbit).mul_vec3(base_eye);
        if let Ok(tr) = self.scene.transform_mut(self.camera) {
            tr.position = eye;
            tr.look_at(Vec3::ZERO, Vec3::Y);
        }

        self.scene.update_world();
        self.view.extract(&self.scene, self.camera, width, height)?;

        if let Some(ms) = self.timer.as_mut().and_then(PassTimer::take_ms) {
            self.gpu_ms = Some(ms);
        }
        self.last_stats = self.cloud.poll_stats();
        self.cloud.time_seconds = t;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.cloud.encode(
            &self.queue,
            &mut encoder,
            CloudEncode {
                list: &self.view,
                light: self.light,
                width,
                height,
            },
        )?;
        self.cloud.request_stats(&mut encoder);

        self.update_hud(width, height)?;
        {
            let ts = self.timer.as_ref().and_then(PassTimer::writes);
            let mut pass = gpu::begin_pass_fast(&mut encoder, target, &self.depth, CLEAR, ts);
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

        #[cfg(feature = "devtools")]
        {
            let cpu_ms = frame_start.elapsed().as_secs_f64() * 1e3;
            let s = self.frames.summary();
            let logical = (self.opts.atoms as u64) * (PARTICLES_PER_ATOM as u64);
            let snap = devtools::AtomSnapshot {
                scene: &self.scene,
                camera: self.camera,
                view: &self.view,
                atoms: self.opts.atoms,
                logical_particles: logical,
                physics_step: self.physics_step,
                stats: self.last_stats,
                gpu_ms: self.gpu_ms,
                wall_ms: s.mean_ms,
                cpu_ms,
            };
            let was_paused = self.paused;
            self.dt_bridge.poll_and_publish(&mut self.paused, &snap);
            if self.paused != was_paused {
                self.worker.paused.store(self.paused, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    pub fn update_hud(&mut self, width: u32, height: u32) -> std::fmt::Result {
        let s = self.frames.summary();
        let st = self.last_stats;
        let logical = (self.opts.atoms as u64) * (PARTICLES_PER_ATOM as u64);
        self.status.clear();
        write!(
            self.status,
            "{:6.1} FPS   {:5.2} ms   P95 {:5.2}   Draw ",
            s.fps, s.mean_ms, s.p95_ms
        )?;
        if let Some(ms) = self.gpu_ms {
            write!(self.status, "{ms:.2} ms")?;
        } else {
            self.status.push_str("n/a");
        }
        writeln!(self.status, "   [{}]", self.present_label)?;
        writeln!(
            self.status,
            "Kr-84 atoms: {}  ({:.2}M logical particles)  TDDFT step #{}",
            self.opts.atoms,
            logical as f64 / 1e6,
            self.physics_step
        )?;
        writeln!(
            self.status,
            "QAVR v3: vis {} inst | {} LOD pts | {} macro | {} micro | {} tiles",
            st.instances_visible,
            st.particles_scheduled,
            st.macro_spheres,
            st.micro_splats,
            st.work_tiles
        )?;
        write!(
            self.status,
            "Arrows: orbit/zoom  1/2/3/4: 1/64/1024/4096  [/]: /2 x2  V: VSync  Space: pause"
        )?;

        if !self.opts.hud {
            return Ok(());
        }
        let scale = if width >= 1200 && height >= 680 {
            2.0
        } else {
            1.0
        };
        let hud = &mut self.hud;
        hud.begin(width, height);
        let cyan = [56, 224, 255, 255];
        let panel_w = 560.0 * scale;
        let panel_h = 92.0 * scale;
        hud.rect([8.0, 8.0, panel_w, panel_h], [2, 6, 16, 212]);
        hud.rect([8.0, 8.0, 2.5 * scale, panel_h], cyan);
        let x = 8.0 + 9.0 * scale;
        hud.text(
            [x, 8.0 + 7.0 * scale],
            scale,
            cyan,
            "VELA / KR-84 TDDFT + YUKAWA · QAVR V3",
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
    let instance = w::Instance::default();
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
    for _ in 0..8 {
        demo.draw(&view, WIDTH, HEIGHT, false)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    let t0 = Instant::now();
    for _ in 0..total {
        demo.draw(&view, WIDTH, HEIGHT, false)?;
    }
    demo.device.poll(w::PollType::wait_indefinitely())?;
    let elapsed = t0.elapsed().as_secs_f64();
    let fps = total as f64 / elapsed.max(1e-9);
    let st = demo.cloud.poll_stats();
    let logical = (demo.opts.atoms as u64) * (PARTICLES_PER_ATOM as u64);
    println!(
        "GPU: {} ({:?}) | {} Kr-84 atoms ({:.2}M logical particles) | {} frames in {:.3}s = {:.1} FPS ({:.2} ms/f)",
        info.name,
        info.backend,
        demo.opts.atoms,
        logical as f64 / 1e6,
        total,
        elapsed,
        fps,
        elapsed * 1e3 / total as f64
    );
    println!(
        "QAVR v3: vis={} culled={} scheduled={} macro={} micro={} tiles={} overflow={} | TDDFT step #{}",
        st.instances_visible,
        st.instances_culled,
        st.particles_scheduled,
        st.macro_spheres,
        st.micro_splats,
        st.work_tiles,
        st.macro_overflow,
        demo.physics_step
    );
    if let Some(path) = output {
        demo.opts.hud = false;
        demo.draw(&view, WIDTH, HEIGHT, true)?;
        readback::save(&demo.device, &demo.queue, &tex, &path)?;
    }
    Ok(())
}

#[cfg(feature = "software")]
pub fn run_software(opts: Options) -> Result<()> {
    // Canvas benchmarks one fixed snapshot. Do not run an unused physics loop.
    let initial_data = pack_atom_cloud(
        &TddftWorker::initial_atom(),
        0.0,
        opts.lod_density,
        Vec::with_capacity(PARTICLES_PER_ATOM),
    );
    let (mut scene, camera, _) = build_atom_scene(opts.atoms, initial_data);
    let mut list = RenderList::new();
    let mut canvas = Canvas::new(WIDTH, HEIGHT)?;
    canvas.cloud_scratch.threads = opts.threads;
    let light = default_light();
    let frames = opts.frames.unwrap_or(5);
    let t0 = Instant::now();
    for _ in 0..frames {
        scene.update_world();
        list.extract(&scene, camera, WIDTH, HEIGHT)?;
        canvas.render(&list, light, CLEAR);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Software Canvas: {} Kr-84 atoms | {} frames in {:.3}s = {:.1} FPS ({:.2} ms/f) | {} threads, {:.1} MiB scratch",
        opts.atoms,
        frames,
        elapsed,
        frames as f64 / elapsed.max(1e-9),
        elapsed * 1e3 / frames as f64,
        canvas.cloud_scratch.workers(),
        canvas.cloud_scratch.retained_bytes() as f64 / 1048576.0,
    );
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
