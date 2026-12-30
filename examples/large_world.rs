//! Saturn ring survey. Run `cargo run --release --features streaming-demo --example large_world`.
//! Drag: orbit and tilt, scroll: zoom, 1/2: cameras, A: reset tour, +/-: time scale,
//! K: velocity map, Space: pause, H: engine stats, Esc: exit.
//! `--frames N` runs headless unless `--window` is set; `--vsync` paces the window to
//! the display instead of rendering uncapped. Use `--paused --no-hud`
//! for fixed-camera streaming comparisons and `--output view.ppm` to capture.
//! `--cpu`, `--gpu` (texture cap including display), `--upload` take bytes.
//! `--instances` caps GPU orbital storage in bytes (8 KiB per cell).
#[path = "rings/catalog.rs"]
pub mod catalog;
#[path = "rings/debris.rs"]
pub mod debris;
#[path = "rings/display.rs"]
pub mod display;
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "rings/observatory.rs"]
pub mod observatory;
#[path = "rings/orbits.rs"]
pub mod orbits;
#[path = "rings/window.rs"]
pub mod window;
use anyhow::{Context, Result, ensure};
use catalog::{Catalog, PAGE_BYTES, SLOTS};
use display::DisplayArrays;
use observatory::Observatory;
use orbits::{Flight, RATE, world};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
use vela::{
    asset::{
        ImageHeader,
        cache::SharedImage,
        instances::InstanceStream,
        ranges::Source,
        residency::{ResidencyManager, ResourceBudget},
        visibility::projected,
    },
    devtools::{self, Action, Command, Inspector, json, web},
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, gpu::Occlusion},
    prelude::*,
};

pub const TEXTURES: usize = 4096;
pub const FRAGMENTS_PER_TEXTURE: usize = 6;
pub const OBJECTS: usize = TEXTURES * FRAGMENTS_PER_TEXTURE;
pub const DEFAULT_SIZE: [u32; 2] = [1600, 900];
#[path = "shared/frame_size.rs"]
pub mod frame_size;
pub fn frame_width() -> u32 {
    frame_size::size(DEFAULT_SIZE)[0]
}
pub fn frame_height() -> u32 {
    frame_size::size(DEFAULT_SIZE)[1]
}

pub struct Pack(pub PathBuf);
impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
impl Pack {
    pub fn create(device: &w::Device, slots: u32) -> Result<WorldAssets> {
        static NEXT_PACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = NEXT_PACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("vela-world-{}-{seq}.bin", std::process::id()));
        let mut file = BufWriter::with_capacity(256 << 10, File::create_new(&path)?);
        let pack = Self(path);
        let header = ImageHeader {
            width: 128,
            height: 128,
            layers: 1,
            slot: 0,
        };
        let mut stride = 0;
        let levels: Vec<_> = (0..header.mip_count())
            .map(|i| {
                let start = stride;
                stride += header.level_bytes(i).unwrap_or_default();
                start..stride
            })
            .collect();
        let source = Arc::new(Source {
            file: File::open(&pack.0)?,
            path: pack.0.clone(),
            len: (stride * TEXTURES + catalog::PACK_BYTES) as u64,
        });
        let empty = Arc::new(Vec::default());
        let mut images = Vec::with_capacity(TEXTURES);
        for id in 0..TEXTURES {
            // BC7 mode 6, equal endpoints, shared odd p-bits and zero indices.
            let seed = (id as u32).wrapping_mul(0x9e3779b9);
            let frost = 99 + (seed & 15);
            let rgb = [
                frost + (seed >> 9 & 7),
                frost + (seed >> 13 & 7),
                frost + (seed >> 17 & 7),
            ];
            for (mip, level) in levels.iter().enumerate() {
                let mut blocks = [[0; 16]; 4];
                for (shade, out) in blocks.iter_mut().enumerate() {
                    let mut bits = 0x40u128 | (3 << 63);
                    for (c, v) in rgb
                        .into_iter()
                        .map(|v| v - (shade as u32) * 12)
                        .chain([127])
                        .enumerate()
                    {
                        bits |= u128::from(v * 129) << (7 + c * 14);
                    }
                    *out = bits.to_le_bytes();
                }
                for block in 0..level.len() / 16 {
                    // Fracture veins in the fine levels; converge to pale ice at distance.
                    let side = (32 >> mip).max(1);
                    let grain_id = (seed >> 12) as usize;
                    let vein = (block % side + (block / side) * (1 + grain_id % 5) + id)
                        % (7 + grain_id % 9);
                    let grain = (block as u32).wrapping_mul(0x9165db15) ^ seed;
                    let shade = if side == 1 {
                        0
                    } else if vein == 0 {
                        2
                    } else {
                        (grain >> 31) as usize
                    };
                    file.write_all(&blocks[shade])?;
                }
            }
            images.push(Arc::new(SharedImage {
                header,
                file: empty.clone(),
                disk: Some(source.clone()),
                levels: levels
                    .iter()
                    .map(|r| id * stride + r.start..id * stride + r.end)
                    .collect(),
            }));
        }
        let catalog = Catalog::bake(&mut file, stride * TEXTURES)?;
        file.flush()?;
        ensure!(
            file.get_ref().metadata()?.len() == source.len,
            "orbital pack size mismatch"
        );
        let stream = InstanceStream::new(device, source, PAGE_BYTES, slots)?;
        Ok(WorldAssets {
            pack,
            images,
            catalog,
            stream,
        })
    }
}

pub struct WorldAssets {
    pub images: Vec<Arc<SharedImage>>,
    pub catalog: Catalog,
    pub stream: InstanceStream,
    pub pack: Pack,
}

pub struct Options {
    pub slots: u32,
    pub frames: u64,
    pub window: bool,
    pub vsync: bool,
    pub output: Option<String>,
    pub port: Option<u16>,
    pub cpu: usize,
    pub budget: ResourceBudget,
    pub flight: Flight,
}

impl Options {
    pub fn parse() -> Result<Self> {
        let mut window = None;
        let mut vsync = false;
        let mut output = None;
        let mut flight = Flight {
            seconds: 0.,
            elapsed: 0.,
            rate: RATE,
            azimuth: 0.,
            elevation: 0.,
            orbit_time: None,
            zoom: 1.,
            manual: None,
            camera: 0,
            paused: false,
            hud: true,
            velocity: false,
        };
        let mut args = std::env::args().skip(1);
        let mut frames = u64::MAX;
        let mut port = None;
        let mut cpu = 1 << 20;
        let mut slots = SLOTS;
        let mut budget = ResourceBudget {
            geometry_bytes: 256 << 10,
            texture_bytes: 512 << 10,
            upload_bytes_per_frame: 512 << 10,
        };
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--window" => {
                    window = Some(true);
                    continue;
                }
                "--headless" => {
                    window = Some(false);
                    continue;
                }
                "--paused" => {
                    flight.paused = true;
                    continue;
                }
                "--vsync" => {
                    vsync = true;
                    continue;
                }
                "--velocity" => {
                    flight.velocity = true;
                    continue;
                }
                "--no-hud" => {
                    flight.hud = false;
                    continue;
                }
                _ => {}
            }
            let value = args.next().context("missing argument")?;
            match flag.as_str() {
                "--output" => output = Some(value),
                "--camera" => {
                    flight.manual = Some(match value.as_str() {
                        "1" => 0,
                        "2" => 1,
                        _ => anyhow::bail!("camera must be 1 or 2"),
                    })
                }
                "--zoom" => flight.zoom = value.parse()?,
                "--azimuth" => flight.azimuth = value.parse()?,
                "--elevation" => flight.elevation = value.parse()?,
                "--frames" => frames = value.parse()?,
                "--port" => port = Some(value.parse()?),
                "--cpu" => cpu = value.parse()?,
                "--instances" => slots = (value.parse::<usize>()? / PAGE_BYTES).min(SLOTS),
                "--gpu" => budget.texture_bytes = value.parse()?,
                "--upload" => budget.upload_bytes_per_frame = value.parse()?,
                _ => anyhow::bail!("unknown option {flag}"),
            }
        }
        ensure!(
            cpu >= catalog::MESH_BYTES && slots > 0 && budget.upload_bytes_per_frame >= 16,
            "need at least 6144 CPU page bytes, 8192 GPU instance bytes and one upload block"
        );
        if output.is_some() && frames == u64::MAX {
            // An implicit still waits through the cold start, without moving
            // the requested camera. Explicit frame counts expose the load-in.
            flight.paused = true;
            frames = 120;
        }
        ensure!(frames > 0, "--frames must be positive");
        ensure!(
            (0.025..=1.9).contains(&flight.zoom)
                && flight.azimuth.is_finite()
                && flight.elevation.is_finite(),
            "need --zoom 0.025..1.9 and finite --azimuth/--elevation (radians)"
        );
        if flight.zoom != 1. || flight.azimuth != 0. || flight.elevation != 0. {
            flight.navigate(0., 0., 0.);
        }
        Ok(Self {
            frames,
            slots: slots as u32,
            window: window.unwrap_or(frames == u64::MAX),
            vsync,
            output,
            port,
            cpu,
            budget,
            flight,
        })
    }
}

pub struct Survey {
    pub opts: Options,
    pub target: w::TextureView,
    pub view: w::TextureView,
    pub observatory: Observatory,
    pub pipe: LightingPipeline,
    pub manager: ResidencyManager,
    pub display: DisplayArrays,
    pub assets: WorldAssets,
    pub scene: Scene,
    pub cameras: [Object; 2],
    pub next: RenderList,
    pub inspector: Inspector,
    pub server: web::Server,
    pub demand: Vec<u32>,
    pub time: Time,
    pub evicted: usize,
    /// A mesh over the budget was reported and is drawn all the same.
    pub oversized: bool,
    pub last: Instant,
}
impl Survey {
    pub fn new(opts: Options, adapter: &w::Adapter, format: w::TextureFormat) -> Result<Self> {
        let Options {
            budget, cpu, port, ..
        } = opts;
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        ensure!(
            device
                .features()
                .contains(w::Features::TEXTURE_COMPRESSION_BC),
            "the generated pack needs BC7"
        );
        let descriptor = w::TextureDescriptor {
            label: Some("world"),
            size: w::Extent3d {
                width: frame_width(),
                height: frame_height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let target = device
            .create_texture(&descriptor)
            .create_view(&Default::default());
        let view = device
            .create_texture(&w::TextureDescriptor {
                label: Some("streamed ice"),
                usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
                ..descriptor
            })
            .create_view(&Default::default());
        let library = gpu::PipelineLibrary::new(&device);
        let mut pipe = library.scope(|| {
            let mut pipe =
                LightingPipeline::new(&device, &queue, format, frame_width(), frame_height(), 512);
            pipe.renderer.occlusion = Some(Occlusion::new(&device));
            pipe.list.lod_fade = 0.12;
            // No terrain or atmosphere in the mesh pass. Meter-scale contact
            // shadows self-occlude at the survey's megameter coordinate scale.
            pipe.settings.stages = vela::lighting::STAGE_HDR;
            pipe.settings.hdr.edge_aa = true;
            pipe.settings.surface_grain = 0.57;
            pipe.prewarm(false);
            pipe
        });
        let mut manager = ResidencyManager::new(&device, &queue, budget);
        manager.entries.reserve(TEXTURES);
        manager.order.reserve(TEXTURES);
        manager.pages.budget = cpu;
        let display = DisplayArrays::new(&mut manager, &mut pipe)?;
        let assets = Pack::create(&device, opts.slots)?;
        // Meshes upload whole: name a budget that would stop the survey on a later frame.
        let largest = (assets.catalog.templates.iter())
            .flat_map(|mesh| std::iter::once(&mesh.geometry).chain(mesh.lods().map(|(_, g)| g)))
            .map(ResidencyManager::mesh_bytes)
            .max()
            .unwrap_or(0);
        ensure!(
            largest <= budget.upload_bytes_per_frame,
            "--upload {} is less than the {largest} bytes of the largest mesh, which uploads in one frame",
            budget.upload_bytes_per_frame
        );
        let observatory = library.scope(|| {
            Observatory::new(
                &device,
                format,
                pipe.renderer.depth_view(),
                &view,
                &pipe,
                &assets.stream,
            )
        })?;
        let (scene, cameras) = world()?;
        let inspector = Inspector::new(8);
        let server = web::listen_with_fallback(inspector.hub(), port)?;
        eprintln!(
            "Live DevTools http://{}/ · {OBJECTS} objects · {TEXTURES} streamed textures",
            server.addr
        );
        Ok(Self {
            opts,
            target,
            view,
            pipe,
            manager,
            display,
            observatory,
            assets,
            scene,
            cameras,
            next: RenderList::new(),
            inspector,
            server,
            demand: Vec::with_capacity(TEXTURES),
            time: Time::default(),
            evicted: 0,
            oversized: false,
            last: Instant::now(),
        })
    }

    pub fn draw(&mut self, window: Option<&w::TextureView>) -> Result<()> {
        let Self {
            opts,
            target,
            view,
            pipe,
            manager,
            display,
            observatory,
            assets:
                WorldAssets {
                    images,
                    stream,
                    catalog,
                    ..
                },
            scene,
            cameras,
            next,
            inspector,
            demand,
            time,
            evicted,
            oversized,
            last,
            ..
        } = self;
        let Options {
            frames,
            budget,
            cpu,
            ..
        } = *opts;
        let flight = &mut opts.flight;
        let frame = time.frame + 1;
        let mut advance = !flight.paused;
        if let Some(request) = inspector.recorder.pending() {
            let result = match request.command {
                Command::Control(action) => {
                    flight.paused = !matches!(action, Action::Resume);
                    advance = !matches!(action, Action::Pause);
                    Ok(json!({"paused":flight.paused}))
                }
                Command::Edit(patch) => devtools::edit(scene, &patch)
                    .map(|_| json!({"edited":true}))
                    .map_err(devtools::Error::msg),
                Command::Custom { name, .. } => Err(devtools::Error::msg(format!(
                    "unknown custom command: {name}"
                ))),
            };
            let _ = request.reply.send(result);
        }
        let start = Instant::now();
        time.delta = start - *last;
        if frame > 1 {
            observatory.frames.record(time.delta);
        }
        time.elapsed += time.delta;
        time.frame = frame;
        *last = start;
        // Accelerated cuts in deterministic stress runs, longer takes in the window.
        let (dt, cut) = if opts.window {
            (time.delta.as_secs_f64().min(0.1), 14.)
        } else {
            (1. / 30., 3.)
        };
        let prefetch = flight.update(scene, *cameras, if advance { dt } else { 0. }, cut)?;
        let active = flight.camera;
        let camera = cameras[active];
        manager.begin_frame(&mut gpu::lock_scene(&pipe.scene_gpu).pool);
        catalog.select(scene, camera, flight.seconds as f32, stream, manager)?;
        if prefetch {
            next.capture(scene, cameras[1 - active], frame_width(), frame_height())?;
        }
        vela::audit::mark("cpu:sim");
        pipe.capture_view(scene, camera, view)?;
        let stats = {
            let mut gpu = gpu::lock_scene(&pipe.scene_gpu);
            let meshes = pipe.list.batches().iter().map(|b| &b.geometry);
            let ready = manager
                .prepare_meshes(&mut gpu.pool, meshes)
                .unwrap_or_else(|error| {
                    // Every other mesh is loaded: say it once and draw.
                    if !std::mem::replace(oversized, true) {
                        eprintln!("a mesh is over the budget: {error}");
                    }
                    true
                });
            manager.stream_instances(
                stream,
                budget.upload_bytes_per_frame - budget.upload_bytes_per_frame / 4,
            )?;
            observatory.debris.bind_pages(&manager.queue, stream);
            observatory.debris.request(manager, images)?;
            // Thousands of rows share a texture: ask once, for the largest.
            demand.clear();
            demand.resize(images.len(), 0);
            projected(&pipe.list, HEIGHT, |row, pixels| {
                if let Some(id) = pipe.list.table.kind_of(row).key.material_id {
                    let side = &mut demand[id as usize];
                    *side = pixels.max(*side);
                }
            });
            for (image, &pixels) in images.iter().zip(demand.iter()) {
                if pixels > 0 {
                    manager.request_projected(image, pixels);
                }
            }
            // Keep approaching cuts low priority, preferring the visible view.
            if prefetch {
                for &(_, row) in &next.visible {
                    if let Some(id) = next.table.kind_of(row).key.material_id {
                        manager.prefetch(&images[id as usize]);
                    }
                }
            }
            let stats = manager.update(&mut gpu.pool)?;
            if !ready {
                manager.queue.submit([]);
                ensure!(
                    frame < frames,
                    "need more frames to upload the selected mesh LODs"
                );
                return Ok(());
            }
            stats
        };
        let pages = manager.pages.stats;
        *evicted += stats.evicted;
        ensure!(
            pages.bytes <= cpu
                && stats.texture_bytes <= budget.texture_bytes
                && (*oversized || stats.geometry_bytes <= budget.geometry_bytes)
                && stats.texture_uploaded + stats.geometry_uploaded + stats.instance_uploaded
                    <= budget.upload_bytes_per_frame,
            "budget exceeded"
        );
        display.bind(pipe, manager, images)?;
        observatory.prepare(&pipe.list, flight, manager)?;
        // A capture renders the composite again, walks the scene and waits for a
        // full-frame readback. Headless runs log one every 30 frames; a window pays
        // for it only while a DevTools client is watching.
        let publish = frame == 1
            || frame == frames
            || (frame.is_multiple_of(30)
                && (window.is_none() || inspector.recorder.hub.watch.watched()));
        let capture = (publish || window.is_none()).then_some(&*target);
        let extract = start.elapsed();
        vela::audit::mark("cpu:stream");
        pipe.render_captured(&manager.queue, scene, camera, view, |encoder| {
            observatory.debris.draw(encoder, view);
            for output in window.into_iter().chain(capture) {
                observatory.draw(encoder, output, manager);
            }
        })?;
        for refused in pipe.take_refused() {
            eprintln!("{refused}");
        }
        let occ = pipe.renderer.poll_occlusion_stats();
        if publish {
            let live = pipe.renderer.culler.live_draws;
            let mut snap = inspector
                .probe
                .capture_scene(scene, *time, camera, &pipe.list)?;
            snap.sample.wall_ms = devtools::ms(time.delta);
            snap.sample.extract_ms = devtools::ms(extract);
            snap.sample.render_ms = devtools::ms(start.elapsed() - extract);
            let visible = pipe.list.stats.considered - pipe.list.stats.culled;
            snap.metric("Assets", TEXTURES)
                .metric("Debris candidates", observatory.debris.classified)
                .metric("Debris drawn", observatory.debris.drawn)
                .metric(
                    "Catalog bodies",
                    OBJECTS + (catalog::MAIN_PAGES + catalog::FINE_PAGES) * catalog::PER_PAGE,
                )
                .metric("Instance pages requested", stream.requested)
                .metric("Instance pages admitted", stream.order.len())
                .metric("Instance pages active", stream.active.len())
                .metric("Instance bytes", stream.slots.len() * PAGE_BYTES)
                .metric("Instance cap", stream.buffer.size())
                .metric("Instance evictions", stream.evictions)
                .metric("Instance uploads", stats.instance_uploaded)
                .metric("Renderer uploads", pipe.uploaded_bytes)
                .metric("Mip copies (bytes)", stats.texture_copied)
                .metric("Mesh objects", OBJECTS)
                .metric("Visible objects", visible)
                .metric("Visible rows", pipe.list.visible.len())
                .metric("LOD simplified", pipe.list.stats.simplified)
                .metric("Resident", stats.resident)
                .metric("Pending", stats.pending)
                .metric("Failed", stats.failed)
                .metric("Camera", active + 1)
                .metric("Simulated seconds", flight.seconds)
                .metric(
                    "Time scale",
                    if flight.paused {
                        0.
                    } else {
                        flight.time_scale()
                    },
                )
                .metric("Velocity map", flight.velocity)
                .metric("GPU evictions", *evicted)
                .metric("CPU bytes", pages.bytes)
                .metric("CPU cap", cpu)
                .metric("File bytes read", pages.read)
                .metric("CPU evictions", pages.evicted)
                .metric("GPU texture bytes", stats.texture_bytes)
                .metric("GPU texture cap", budget.texture_bytes)
                .metric("Geometry bytes", stats.geometry_bytes)
                .metric(
                    "Upload bytes",
                    stats.geometry_uploaded + stats.texture_uploaded + stats.instance_uploaded,
                )
                .metric("Bound tiles", display.layers.iter().sum::<u32>())
                .metric("Denied", stats.denied)
                .metric("Display bytes", manager.display_bytes)
                .metric("Display copies", display.copies)
                .metric("GPU culled", occ.skipped)
                .metric("Compacted early", live[0])
                .metric("Compacted late", live[1])
                .metric("Indirect candidates", pipe.whole_batches.batches.len());
            let mut rgb = Vec::with_capacity((WIDTH * HEIGHT * 3) as usize);
            vela::devtools::readback::read_rgb(
                &manager.device,
                &manager.queue,
                target.texture(),
                &mut rgb,
            )?;
            if frame == frames
                && let Some(path) = &opts.output
            {
                vela::devtools::readback::save_rgb_image(WIDTH, HEIGHT, &rgb, path)?;
            }
            snap.pixels(devtools::Image::new(WIDTH, HEIGHT, rgb)?);
            inspector.recorder.publish(snap, flight.paused);
            println!(
                "frame {frame}: camera {} visible {visible} debris {}/{} pages {}/{} replacements {} LOD {} bound {:?} copies {} display {} B indirect {} compacted {live:?} GPU evictions {evicted} {stats:?} {pages:?}",
                active + 1,
                observatory.debris.drawn,
                observatory.debris.classified,
                stream.active.len(),
                stream.requested,
                stream.evictions,
                pipe.list.stats.simplified,
                display.layers,
                display.copies,
                manager.display_bytes,
                pipe.whole_batches.batches.len()
            );
        }
        Ok(())
    }
}

pub fn main() -> Result<()> {
    vela::audit::mark("start:main");
    let opts = Options::parse()?;
    if opts.window {
        return window::run(opts);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(gpu::request_adapter(&instance, &Default::default()))?;
    let mut survey = Survey::new(opts, &adapter, w::TextureFormat::Rgba8UnormSrgb)?;
    let start = Instant::now();
    while survey.time.frame < survey.opts.frames {
        survey.draw(None)?;
        vela::audit::mark("cpu:after");
        vela::audit::pace(&survey.manager.device, &survey.manager.queue)?;
        vela::audit::mark("wait");
    }
    survey
        .pipe
        .renderer
        .device
        .poll(w::PollType::wait_indefinitely())?;
    let frames = survey.opts.frames;
    let wall_ms = start.elapsed().as_secs_f64() * 1000. / frames as f64;
    println!("Large world | {frames} frames | {wall_ms:.3} ms/f");
    Ok(())
}
