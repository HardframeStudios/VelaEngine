//! `--rooms`: a courtyard and a hall of columns, never both in memory for longer than needed.
//! While one is drawn a thread loads the other, and every frame brings a portion of it to the
//! GPU. The stairs belong to both: they leave the one scene and enter the other in the frame
//! of the change, and nothing of them is sent again. Enter changes rooms, `C` stops preparing,
//! to see what the change costs then.
use crate::{
    Options, SIZE,
    bake::{self, Bake, Block, Detail},
};
use anyhow::{Context, Result, anyhow, ensure};
use std::{
    sync::{
        Arc,
        mpsc::{Receiver, TryRecvError, channel},
    },
    time::{Duration, Instant},
};
use vela::{
    asset::light::{AssetLight, LightGroup, LightStream},
    devtools::{LiveBridge, LiveTarget, json},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{
        LightingPipeline,
        ahead::{Progress, SceneAhead},
        baked::{BakedGroup, BakedLight},
    },
    prelude::*,
    preview::{FrameTick, WindowHost},
    texture::TextureLayout,
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

/// Bytes that a frame brings to the GPU for the next room.
pub const PORTION: u64 = 1 << 20;
/// Frames between two changes when nobody presses a key.
pub const STAY: u32 = 240;
pub const HALL: Detail = Detail {
    cell: 0.045,
    rays: 16,
};
const LAYERS: u32 = 3;

/// A room as its files would have it.
pub struct Stored {
    pub name: &'static str,
    pub blocks: Vec<Block>,
    pub geometries: Vec<Geometry>,
    pub baked: Bake,
}

pub fn hall() -> Vec<Block> {
    let mut blocks = Vec::with_capacity(49);
    blocks.push(Block {
        center: Vec3::new(0., 1.8, -5.6),
        half: Vec3::new(7., 1.8, 0.2),
        color: Vec3::new(0.35, 0.42, 0.5),
        metal: false,
    });
    blocks.extend((0..48).map(|i| {
        let (column, row) = ((i % 8) as f32, (i / 8) as f32);
        let height = 0.7 + 0.35 * ((i * 7 % 6) as f32);
        Block {
            center: Vec3::new(column * 1.5 - 5.2, height / 2., row * 1.3 - 4.4),
            half: Vec3::new(0.22, height / 2., 0.22),
            color: Vec3::new(0.75, 0.5 + 0.04 * row, 0.3 + 0.05 * column),
            metal: false,
        }
    }));
    blocks
}

/// They stand at the same place in both rooms.
pub fn stairs() -> Vec<Block> {
    let mut steps = Vec::with_capacity(8);
    steps.extend((1..=8).map(|i| {
        let height = i as f32 * 0.2;
        Block {
            center: Vec3::new(6.1, height / 2., 5.2 - i as f32 * 0.3),
            half: Vec3::new(0.7, height / 2., 0.15),
            color: Vec3::new(0.62, 0.3, 0.24),
            metal: false,
        }
    }));
    steps
}

pub fn store(name: &'static str, blocks: Vec<Block>, detail: Detail) -> Result<Stored> {
    let mut geometries = Vec::with_capacity(blocks.len());
    for block in &blocks {
        geometries.push(bake::cells(block.half, detail.cell)?);
    }
    let baked = bake::bake(&blocks, &geometries, detail.rays)?;
    Ok(Stored {
        name,
        blocks,
        geometries,
        baked,
    })
}

/// What a thread hands over: everything of the room in memory of its own.
pub struct Loaded {
    pub geometries: Vec<Geometry>,
    pub light: Arc<AssetLight>,
}

/// Stands for reading the files. `stairs` are in memory already and stay the same there.
pub fn load(stored: &Stored, stairs: &Stored) -> Result<Loaded> {
    let mut geometries = Vec::with_capacity(stored.geometries.len());
    for geometry in &stored.geometries {
        let (vertices, indices) = (geometry.vertices().to_vec(), geometry.indices().to_vec());
        geometries.push(Geometry::new(vertices, indices)?);
    }
    let mut light = AssetLight {
        layers: stored.baked.light.layers.clone(),
        ..Default::default()
    };
    let own = &stored.baked.light.streams;
    light.streams.reserve(own.len() + stairs.geometries.len());
    light.streams.extend(own.iter().map(|stream| {
        let planes = stream.planes.iter();
        LightStream {
            geometry: stream.geometry,
            planes: planes.map(|p| p.as_deref().map(Arc::from)).collect(),
        }
    }));
    let shared = (stairs.baked.light.streams.iter()).zip(own.len() as u32 + 1..);
    light
        .streams
        .extend(shared.map(|(stream, geometry)| LightStream {
            geometry,
            planes: stream.planes.clone(),
        }));
    Ok(Loaded {
        geometries,
        light: Arc::new(light),
    })
}

pub fn mesh(geometry: Geometry, color: Vec3) -> Mesh {
    let material = Material {
        color,
        roughness: 0.85,
        ..Default::default()
    };
    Mesh::new(geometry, material).as_static().with_shadows(true)
}

/// A scene of its own, without the stairs.
pub struct Room {
    pub scene: Scene,
    pub camera: Object,
    pub group: Object,
    pub light: Arc<AssetLight>,
    pub stairs: Vec<Object>,
}
impl Room {
    pub fn new(stored: &Stored, loaded: Loaded) -> Result<Self> {
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .at(5.6, 4.9, 9.6)
            .look_at(Vec3::new(0.4, 0.6, -1.))
            .with(Camera::perspective(55., 0.1, 80.))
            .id();
        let light = loaded.light;
        let active = LightGroup::new(&[(1, 0.6), (2, 0.4), (3, 1.)]).context("group")?;
        let group = scene.add(stored.name).with(BakedGroup {
            light: Arc::clone(&light),
            active,
        });
        let group = group.id();
        let blocks = stored.blocks.len();
        for (i, (block, geometry)) in stored.blocks.iter().zip(loaded.geometries).enumerate() {
            let [x, y, z] = block.center.to_array();
            let id = scene.add("block").at(x, y, z);
            let id = id.with(mesh(geometry, block.color)).id();
            scene.insert(id, BakedLight::new(group, bake::surface(blocks, i)?))?;
        }
        let id = scene.add("floor").with(mesh(bake::floor()?, bake::GROUND));
        let id = id.id();
        scene.insert(id, BakedLight::new(group, bake::surface(blocks, blocks)?))?;
        let sun = DirectionalLight::new(bake::DAY.sun, 0.6).with_shadows(true);
        let [x, y, z] = bake::DAY.sun_from.to_array();
        scene.add("sun").at(x, y, z).with(sun);
        let sky = bake::DAY.sky;
        scene
            .add("sky")
            .with(HemisphereLight::new(sky, sky * bake::GROUND, 1.));
        scene.background = sky;
        Ok(Self {
            scene,
            camera,
            group,
            light,
            stairs: Vec::new(),
        })
    }

    /// The light of the stairs follows that of the room itself in its asset.
    pub fn enter(&mut self, stairs: Vec<(Vec3, Mesh)>) -> Result<()> {
        let first = self.light.streams.len() - stairs.len();
        for (i, (center, mesh)) in stairs.into_iter().enumerate() {
            let [x, y, z] = center.to_array();
            let id = self.scene.add("step").at(x, y, z).with(mesh).id();
            let surface = bake::surface(self.light.streams.len(), first + i)?;
            self.scene
                .insert(id, BakedLight::new(self.group, surface))?;
            self.stairs.push(id);
        }
        Ok(())
    }

    pub fn leave(&mut self) -> Result<Vec<(Vec3, Mesh)>> {
        let mut stairs = Vec::with_capacity(self.stairs.len());
        for id in self.stairs.drain(..) {
            let center = self.scene.transform_mut(id)?.position;
            stairs.push((center, self.scene.take::<Mesh>(id).context("step")?));
            self.scene.remove(id)?;
        }
        Ok(stairs)
    }
}

/// The next room on its way.
pub struct Next {
    pub room: Room,
    pub ahead: SceneAhead,
    pub reserved: bool,
    /// Light maps that are there.
    pub maps: u32,
    pub progress: Progress,
}

/// What a frame did besides drawing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Work {
    #[default]
    Nothing,
    /// Take what the thread has loaded and make a scene of it.
    Assemble,
    /// Have the buffers grow for the whole room at once.
    Reserve,
    LightMap,
    /// About [`PORTION`] bytes of meshes and light by vertex.
    Portion,
    Change,
}

/// Host milliseconds of whole frames, by what they had to do.
#[derive(Default)]
pub struct Times {
    pub usual: FrameTimes<480>,
    pub longest_preparing: f64,
    /// What that frame did.
    pub longest_work: Work,
    pub change: f64,
    pub longest_change: f64,
    pub changes: u32,
    /// The most light by vertex in bytes that the frame of a change still had to send.
    pub change_sent: u64,
}
impl Times {
    /// Median and 95th percentile of the usual frame.
    pub fn usual(&self) -> [f64; 2] {
        let mut all: Vec<f64> = self.usual.history().collect();
        all.sort_unstable_by(f64::total_cmp);
        let median = all.get(all.len() / 2).copied().unwrap_or_default();
        [median, self.usual.summary().p95_ms]
    }
}

pub struct Rooms {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipe: LightingPipeline,
    pub hud: Hud,
    pub stored: [Arc<Stored>; 2],
    pub stairs: Arc<Stored>,
    /// Which of `stored` is drawn.
    pub at: usize,
    pub room: Room,
    pub loading: Option<Receiver<Result<Loaded>>>,
    pub next: Option<Next>,
    pub cold: bool,
    pub change: bool,
    pub stay: u32,
    pub time: Time,
    pub paused: bool,
    pub times: Times,
    pub devtools: LiveBridge,
}

impl Rooms {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        [width, height]: [u32; 2],
        opts: &Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 256);
        // The maps of both rooms side by side.
        pipe.baked.options.map_places = 2 * LAYERS;
        let courtyard = store("courtyard", bake::courtyard(), bake::COURTYARD)?;
        let hall = store("hall", hall(), HALL)?;
        let stairs = Arc::new(store("stairs", stairs(), bake::COURTYARD)?);
        let stored = [Arc::new(courtyard), Arc::new(hall)];
        let mut room = Room::new(&stored[0], load(&stored[0], &stairs)?)?;
        let steps = stairs.blocks.iter().zip(&stairs.geometries);
        let steps = steps.map(|(block, g)| (block.center, mesh(g.clone(), block.color)));
        room.enter(steps.collect())?;
        for layer in 1..=LAYERS {
            load_map(&mut pipe, &device, &queue, &stored[0], &room.light, layer)?;
        }
        let hud = Hud::new(&device, format);
        let mut devtools = LiveBridge::start(90, None, opts.headless, Duration::from_millis(250))?;
        devtools.pause_on_edit = false;
        Ok(Self {
            device,
            queue,
            pipe,
            hud,
            stored,
            stairs,
            at: 0,
            room,
            loading: None,
            next: None,
            cold: opts.cold,
            change: false,
            stay: 0,
            time: Time::default(),
            paused: false,
            times: Times::default(),
            devtools,
        })
    }

    /// Take the other room from the thread that loads it, or have one load it.
    pub fn receive(&mut self) -> Result<Work> {
        let Some(loading) = &self.loading else {
            let (send, receive) = channel();
            let (stored, stairs) = (
                Arc::clone(&self.stored[1 - self.at]),
                Arc::clone(&self.stairs),
            );
            std::thread::spawn(move || send.send(load(&stored, &stairs)));
            self.loading = Some(receive);
            return Ok(Work::Nothing);
        };
        match loading.try_recv() {
            Ok(loaded) => {
                let room = Room::new(&self.stored[1 - self.at], loaded?)?;
                let ahead = SceneAhead::new(&room.scene)?;
                let progress = Progress {
                    sent_bytes: 0,
                    left_bytes: ahead.left_bytes(),
                };
                self.next = Some(Next {
                    room,
                    ahead,
                    reserved: false,
                    maps: 0,
                    progress,
                });
                self.loading = None;
                Ok(Work::Assemble)
            }
            Err(TryRecvError::Empty) => Ok(Work::Nothing),
            Err(TryRecvError::Disconnected) => Err(anyhow!("the loading thread is gone")),
        }
    }

    /// One portion of the next room: room for it, a light map, or meshes and light by vertex.
    pub fn prepare(&mut self) -> Result<Work> {
        let Some(next) = &mut self.next else {
            return Ok(Work::Nothing);
        };
        if !std::mem::replace(&mut next.reserved, true) {
            self.pipe.reserve_ahead(&self.queue, &mut next.ahead)?;
            return Ok(Work::Reserve);
        }
        if next.maps < LAYERS {
            next.maps += 1;
            let (stored, light) = (&self.stored[1 - self.at], &next.room.light);
            load_map(
                &mut self.pipe,
                &self.device,
                &self.queue,
                stored,
                light,
                next.maps,
            )?;
            return Ok(Work::LightMap);
        }
        next.progress = (self.pipe).prepare_ahead(&self.queue, &mut next.ahead, PORTION)?;
        Ok(Work::Portion)
    }

    /// Whether nothing is left to do before the change.
    pub fn is_ready(&self) -> bool {
        let done = |next: &Next| next.maps == LAYERS && next.progress.is_done();
        self.next
            .as_ref()
            .is_some_and(|next| self.cold || done(next))
    }

    /// Draw the next room from now on. The stairs come along, the old room goes.
    pub fn change_rooms(&mut self) -> Result<Work> {
        let Some(mut next) = self.next.take() else {
            return Ok(Work::Nothing);
        };
        next.room.enter(self.room.leave()?)?;
        for layer in next.maps + 1..=LAYERS {
            let (stored, light) = (&self.stored[1 - self.at], &next.room.light);
            load_map(
                &mut self.pipe,
                &self.device,
                &self.queue,
                stored,
                light,
                layer,
            )?;
        }
        self.room = next.room;
        self.at = 1 - self.at;
        (self.change, self.stay) = (false, 0);
        Ok(Work::Change)
    }

    pub fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let start = Instant::now();
        let (step, _) = self
            .devtools
            .poll_command(&mut self.room.scene, &mut self.paused);
        self.time.delta = dt;
        self.time.elapsed += dt;
        self.time.frame += 1;
        self.stay += u32::from(!self.paused || step);
        let sent = self.pipe.baked.planes.written_bytes;
        let ready = self.is_ready();
        let work = if ready && (self.change || self.stay >= STAY) {
            self.change_rooms()?
        } else if ready {
            Work::Nothing
        } else if self.next.is_some() {
            self.prepare()?
        } else {
            self.receive()?
        };
        let times = &self.times;
        let [median, p95] = times.usual();
        let left = self.next.as_ref().map(|next| next.progress.left_bytes);
        let state = match (left, self.cold) {
            (None, _) => "loading".into(),
            (Some(_), true) => "not prepared".into(),
            (Some(0), _) => "ready".into(),
            (Some(left), _) => format!("{:.1} MB to go", left as f64 / 1e6),
        };
        let name = self.stored[self.at].name;
        let status = format!("{name} | next room {state} | {} changes", times.changes);
        let numbers = format!(
            "frame p50 {median:.2} p95 {p95:.2} ms | longest while preparing {:.2} \
             ({:?}) | change {:.2}, longest {:.2}",
            times.longest_preparing, times.longest_work, times.change, times.longest_change
        );
        let hud = &mut self.hud;
        self.pipe.render_with(
            &self.queue,
            &mut self.room.scene,
            self.room.camera,
            target,
            |encoder| {
                let size = target.texture().size();
                hud.begin(size.width, size.height);
                hud.text([14., 12.], 1., [240, 236, 226, 255], &status);
                hud.text([14., 30.], 1., [240, 236, 226, 255], &numbers);
                let keys = "Enter change rooms  C prepare or not  Space stay  Esc quit";
                hud.text([14., 48.], 1., [190, 190, 190, 255], keys);
                hud.render_overlay(encoder, &self.device, &self.queue, target);
            },
        )?;
        let spent = start.elapsed();
        for refused in self.pipe.take_refused() {
            eprintln!("{refused}");
        }
        let ms = spent.as_secs_f64() * 1e3;
        let times = &mut self.times;
        if work == Work::Change {
            times.changes += 1;
            times.change = ms;
            times.longest_change = times.longest_change.max(ms);
            let sent = self.pipe.baked.planes.written_bytes - sent;
            times.change_sent = times.change_sent.max(sent);
        } else if work != Work::Nothing {
            if ms > times.longest_preparing {
                (times.longest_preparing, times.longest_work) = (ms, work);
            }
        } else if self.time.frame > 8 {
            times.usual.record(spent);
        }
        self.publish(ms, name);
        Ok(())
    }

    pub fn publish(&mut self, ms: f64, name: &str) {
        let target = LiveTarget {
            scene: &self.room.scene,
            time: self.time,
            camera: self.room.camera,
            view: &self.pipe.list,
            paused: self.paused,
        };
        let (times, planes) = (&self.times, &self.pipe.baked.planes);
        let left = self.next.as_ref().map(|next| next.progress.left_bytes);
        self.devtools.publish(&target, |frame| {
            let [median, p95] = times.usual();
            frame.sample.wall_ms = ms;
            frame
                .metric("Application", "Baked light, two rooms")
                .metric("Room", name)
                .metric("Next room left (bytes)", left)
                .metric("Frame p50 (ms)", median)
                .metric("Frame p95 (ms)", p95)
                .metric(
                    "Longest frame while preparing (ms)",
                    times.longest_preparing,
                )
                .metric("Frame of the last change (ms)", times.change)
                .metric("Longest frame of a change (ms)", times.longest_change)
                .metric("Light sent in the change (bytes)", times.change_sent)
                .metric("Light held (bytes)", planes.held_words() * 4)
                .metric("Light buffer (bytes)", planes.capacity * 4);
        });
    }
}

pub fn load_map(
    pipe: &mut LightingPipeline,
    device: &w::Device,
    queue: &w::Queue,
    stored: &Stored,
    light: &Arc<AssetLight>,
    layer: u32,
) -> Result<()> {
    let layout = TextureLayout {
        size: w::Extent3d {
            width: bake::MAP,
            height: bake::MAP,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba16Float,
        mip_count: 1,
    };
    let texels = (stored.baked.maps.get(layer as usize - 1)).context("light map")?;
    pipe.baked
        .load_map(device, queue, (light, layer), layout, &[texels])?;
    Ok(())
}

impl WindowHost for Rooms {
    fn device(&self) -> &w::Device {
        &self.device
    }
    fn queue(&self) -> &w::Queue {
        &self.queue
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        Self::draw(self, tick.target, tick.dt)
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent, _: [u32; 2]) -> Result<()> {
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return Ok(());
        };
        if !event.state.is_pressed() || event.repeat {
            return Ok(());
        }
        match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Enter) => self.change = true,
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Character("c" | "C") => self.cold = !self.cold,
            _ => (),
        }
        Ok(())
    }
}

/// Four changes, or as many as `--frames` has time for, and their numbers.
pub fn headless(adapter: &w::Adapter, format: w::TextureFormat, opts: &Options) -> Result<()> {
    let mut rooms = Rooms::new(adapter, format, SIZE, opts)?;
    let target = rooms.device.create_texture(&w::TextureDescriptor {
        label: Some("rooms"),
        size: w::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        format,
        dimension: w::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    for _ in 0..opts.frames.unwrap_or(4 * STAY + STAY / 2) {
        rooms.draw(&view, Duration::from_millis(16))?;
        rooms.device.poll(w::PollType::wait_indefinitely())?;
    }
    if let Some(path) = &opts.output {
        vela::devtools::readback::save_image(&rooms.device, &rooms.queue, &target, path)?;
    }
    let times = &rooms.times;
    let [median, p95] = times.usual();
    let numbers = json!({
        "prepared": !opts.cold, "changes": times.changes, "frame_p50_ms": median,
        "frame_p95_ms": p95, "longest_preparing_ms": times.longest_preparing,
        "longest_preparing_did": format!("{:?}", times.longest_work),
        "longest_change_ms": times.longest_change, "light_sent_in_change": times.change_sent,
        "light_buffer_bytes": rooms.pipe.baked.planes.capacity * 4,
    });
    println!("{numbers}");
    ensure!(
        opts.cold || times.changes == 0 || times.change_sent == 0,
        "the change sent light that was prepared"
    );
    Ok(())
}
