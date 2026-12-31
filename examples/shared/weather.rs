//! World weather and optional eye-dependent light transport. N bypasses
//! the whole resolve; J/K/U/F/Y toggle light, water, cover, mist and shade.
//! X cycles climates with a live worker. Baked fields need no native runtime.
#[path = "weather/link.rs"]
pub mod link;
#[path = "weather/protocol.rs"]
pub mod protocol;
#[path = "weather/schedule.rs"]
pub mod schedule;

use anyhow::{Result, ensure};
use link::{Control, Frame, Link};
use protocol::{HEADER, Layout, TERRAIN, Update};
use schedule::{Banks, DEFAULT_HZ, Schedule};
use std::{fs::File, io::Read};
use vela::{
    devtools::json,
    gpu::wgpu as w,
    lighting::{
        LightingPipeline, RenderMethod, SunLight,
        gpu_surface::{SurfaceInputs, SurfaceState},
        surface_shader::SurfaceShader,
    },
    prelude::Vec3,
    texture::{Texture, TextureLayout},
    time::Instant,
    winit::keyboard::{KeyCode, PhysicalKey},
};

pub const TITLE: &str = "Vela · Weather | N compare | J light | K water | U snow & moss | F mist | Y foliage shade | X climate | H HUD";
pub const TERRAIN_TITLE: &str = "Vela · Mountain weather | N compare | J light | K water | U snow & moss | F mist | X climate | Space pause";

pub fn dump_heights(
    path: &str,
    side: usize,
    extent: f32,
    height: fn(f32, f32) -> f32,
) -> Result<()> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(File::create(path)?);
    let position = |i: usize| ((i as f32 + 0.5) / side as f32 - 0.5) * extent;
    for z in 0..side {
        for x in 0..side {
            file.write_all(&height(position(x), position(z)).to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

pub const FOG: u32 = 1 << 3;
pub const EFFECTS: [(&str, KeyCode); 5] = [
    ("light", KeyCode::KeyJ),
    ("water", KeyCode::KeyK),
    ("cover", KeyCode::KeyU),
    ("fog", KeyCode::KeyF),
    ("shade", KeyCode::KeyY),
];
pub const CLIMATES: [(&str, [f32; 2]); 3] = [
    ("Rain", protocol::INITIAL_CLIMATE),
    ("Frost", [0.89, 0.93]),
    ("Dry", [0.06, 0.04]),
];

pub enum Source {
    #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
    Ready(Box<(Link, Frame)>),
    Field(String),
    Live(String),
}

pub struct Options {
    pub source: Option<Source>,
    #[cfg(feature = "npu")]
    pub plugins: Vec<(String, String)>,
    pub ambient: bool,
    pub hz: Option<u32>,
    pub field_hz: Option<u32>,
    pub mask: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            source: None,
            #[cfg(feature = "npu")]
            plugins: Vec::with_capacity(1),
            ambient: false,
            hz: None,
            field_hz: None,
            mask: (1 << EFFECTS.len()) - 1,
        }
    }
}

pub fn view(eye: Vec3, sun: SunLight) -> protocol::View {
    let vectors = [eye, sun.direction, sun.radiance, sun.sky, sun.ground];
    let mut words: protocol::View = Default::default();
    for (dst, v) in words.as_chunks_mut::<3>().0.iter_mut().zip(vectors) {
        *dst = v.to_array().map(f32::to_le_bytes);
    }
    words
}

/// WeatherParams always includes the fields, plus two origins for transport
/// and two independent interpolation triplets for split streams.
pub fn uniform_vectors(layout: Layout) -> usize {
    1 + 2 * usize::from(layout.transport) + 2 * usize::from(layout.split)
}

impl Options {
    /// Explicit fields and renderer choices take priority over demo defaults.
    #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
    pub fn auto(&mut self, method: &mut RenderMethod, preset: u32) -> bool {
        if self.source.is_some()
            || self.field_hz.is_some()
            || !matches!(method.key(), "vis-prepass" | "hybrid")
        {
            return false;
        }
        // Probe the actual model and keep the warmed worker. The automatic
        // preset has no camera-dependent atlas, so no scene is needed yet.
        let plugins = std::mem::take(&mut self.plugins);
        let ready = vela_npu::cli::example_weather(preset, &plugins, |path| {
            let (link, frame) = Link::open(path, preset, protocol::View::default())?;
            ensure!(
                frame.target == "NPU" && !frame.layout.transport,
                "unexpected automatic weather endpoint or layout"
            );
            Ok((link, frame))
        });
        match ready {
            Ok(pair) => self.source = Some(Source::Ready(Box::new(pair))),
            Err(error) => {
                eprintln!("NPU weather unavailable; using native GPU rendering: {error:#}");
                *self = Self::default();
                return false;
            }
        }
        if !std::env::args_os().any(|arg| arg == "--method")
            && let Some(hybrid) = RenderMethod::from_key("hybrid")
        {
            *method = hybrid;
        }
        true
    }

    pub fn parse(&mut self, flag: &str, value: String) -> Result<()> {
        match flag {
            #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
            "--plugin" => {
                let plugin = vela_npu::cli::pair(&value).map_err(anyhow::Error::msg)?;
                ensure!(
                    !self.plugins.iter().any(|(name, _)| *name == plugin.0),
                    "duplicate --plugin name {}",
                    plugin.0
                );
                self.plugins.push(plugin);
            }
            "--weather" | "--weather-live" => {
                ensure!(self.source.is_none(), "select only one weather source");
                self.source = Some(if flag == "--weather" {
                    Source::Field(value)
                } else {
                    Source::Live(value)
                });
            }
            "--weather-off" => {
                for name in value.split(',') {
                    let Some(index) = EFFECTS.iter().position(|(label, _)| *label == name) else {
                        anyhow::bail!(
                            "unknown weather effect {name}: use light,water,cover,fog,shade"
                        );
                    };
                    self.mask &= !(1 << index);
                }
            }
            "--weather-hz" | "--weather-field-hz" => {
                let hz = value.parse()?;
                ensure!(
                    (1..=120).contains(&hz),
                    "weather frequency must be 1..120 Hz"
                );
                if flag == "--weather-hz" {
                    self.hz = Some(hz);
                } else {
                    self.field_hz = Some(hz);
                }
            }
            _ => anyhow::bail!("unexpected weather flag: {flag}"),
        }
        Ok(())
    }

    pub fn validate(&self, method: RenderMethod, conflict: bool) -> Result<()> {
        #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
        ensure!(
            self.plugins.is_empty(),
            "--plugin NAME=PATH requires automatic NPU weather in a window"
        );
        ensure!(
            self.hz.is_none() || !matches!(self.source, None | Some(Source::Field(_))),
            "--weather-hz needs --weather-live"
        );
        if let Some(hz) = self.field_hz {
            ensure!(
                matches!(self.source, Some(Source::Live(_))) && hz <= self.hz.unwrap_or(DEFAULT_HZ),
                "--weather-field-hz needs --weather-live and cannot exceed --weather-hz"
            );
        }
        if self.source.is_some() {
            ensure!(
                !conflict && matches!(method.key(), "vis-prepass" | "hybrid"),
                "weather needs GPU vis-prepass or hybrid without other field overrides"
            );
        } else {
            ensure!(
                self.mask == Self::default().mask,
                "--weather-off needs a weather source"
            );
        }
        Ok(())
    }

    pub fn install(
        &mut self,
        pipe: &mut LightingPipeline,
        queue: &w::Queue,
        preset: u32,
        eye: Vec3,
        sun: SunLight,
    ) -> Result<Option<Weather>> {
        let (mut link, initial) = match self.source.take() {
            None => return Ok(None),
            #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
            Some(Source::Ready(pair)) => {
                let (link, frame) = *pair;
                (Some(link), frame)
            }
            Some(Source::Field(path)) => {
                let mut file = File::open(path)?;
                let layout = Layout::read(&mut file, preset)?;
                ensure!(
                    !layout.transport,
                    "view-dependent transport needs --weather-live"
                );
                ensure!(
                    file.metadata()?.len() == (HEADER + layout.bytes()) as u64,
                    "wrong weather field length"
                );
                let mut data = vec![0; layout.bytes()];
                file.read_exact(&mut data)?;
                (
                    None,
                    Frame {
                        layout,
                        target: "BAKED",
                        update: Update::Full,
                        data,
                        model_ms: 0.0,
                        round_trip_ms: 0.0,
                    },
                )
            }
            Some(Source::Live(path)) => {
                let (link, frame) = Link::open(&path, preset, view(eye, sun))?;
                (Some(link), frame)
            }
        };
        let layout = initial.layout;
        ensure!(
            self.field_hz.is_none() || layout.split,
            "--weather-field-hz needs a split request (`cargo npu garden --transport --field-hz N`)"
        );
        ensure!(
            !self.ambient || layout.ambient,
            "--replace-gtao needs ambient transport (`cargo npu garden --transport --replace-gtao`)"
        );
        let source = include_str!("weather/weather.glsl");
        let resolve = if layout.transport {
            include_str!("weather/transport.glsl")
        } else {
            ""
        };
        let mut shader = String::with_capacity(source.len() + resolve.len() + 128);
        if preset == TERRAIN {
            shader.push_str("#define ALPINE 1\n");
        }
        if layout.transport {
            shader.push_str("#define WX_TRANSPORT 1\n");
            if layout.split {
                shader.push_str("#define WX_SPLIT 1\n");
            }
            if self.ambient {
                shader.push_str("#define WX_AMBIENT 1\n");
            }
        } else if layout.layers == 5 {
            shader.push_str("#define DEEP_MIST 1\n");
        }
        if link.is_some() {
            shader.push_str("#define LIVE_WEATHER 1\n");
        }
        shader.push_str(source);
        shader.push_str(resolve);
        let shader = SurfaceShader::compile(&shader)?;
        let device = &pipe.renderer.device;
        let mut texture = TextureLayout {
            size: w::Extent3d {
                width: layout.side,
                height: layout.side,
                depth_or_array_layers: layout.layers,
            },
            format: w::TextureFormat::Rgba8Unorm,
            mip_count: 1,
        };
        let level = texture.level(0)?;
        if link.is_some() {
            texture.size.depth_or_array_layers *= 2;
        }
        let maps = Texture::allocate_with_shared_sampler(
            device,
            texture,
            device.create_sampler(&w::SamplerDescriptor {
                mag_filter: w::FilterMode::Linear,
                min_filter: w::FilterMode::Linear,
                ..Default::default()
            }),
        )?;
        maps.write_at(queue, 0, level, &initial.data);
        if let Some(worker) = &mut link {
            worker.idle = Some(initial.data);
        }
        let params = device.create_buffer(&w::BufferDescriptor {
            label: Some("weather interpolation"),
            size: (uniform_vectors(layout) * size_of::<[f32; 4]>()) as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inputs = SurfaceInputs {
            params: params.clone(),
            maps: maps.view.clone(),
            sampler: maps.sampler.clone(),
        };
        pipe.renderer.set_surface_shader(Some((&shader, inputs)));
        let weather = Weather {
            link,
            maps,
            layout,
            params,
            mask: self.mask,
            spare: None,
            climate: 0,
            conditions: CLIMATES[0].1,
            field_controls: protocol::initial_controls(),
            schedule: Schedule::new(self.hz.unwrap_or(DEFAULT_HZ), self.field_hz, view(eye, sun)),
            banks: Banks::default(),
            eyes: [eye; 2],
            seconds: 0.,
            presentation: 0.,
            stats: Stats::default(),
        };
        weather.uniforms(queue);
        Ok(Some(weather))
    }
}

#[derive(Default)]
pub struct Stats {
    pub active_s: f64,
    pub updates: u64,
    pub full: u64,
    pub relight: u64,
    pub fog: u64,
    pub uploaded: u64,
    pub model_ms: f64,
    pub last_inference_ms: f64,
    pub round_trip_ms: f64,
    pub upload_ms: f64,
    pub slowest_ms: f64,
}

pub struct Weather {
    pub link: Option<Link>,
    pub maps: Texture,
    pub layout: Layout,
    pub params: w::Buffer,
    pub mask: u32,
    pub spare: Option<SurfaceState>,
    pub climate: usize,
    pub conditions: [f32; 2],
    pub field_controls: protocol::Controls,
    pub schedule: Schedule,
    pub banks: Banks,
    pub eyes: [Vec3; 2],
    pub seconds: f64,
    pub presentation: f64,
    pub stats: Stats,
}

impl Weather {
    pub fn integrates_mist(&self) -> bool {
        self.layout.transport && self.spare.is_none() && self.mask & FOG != 0
    }

    pub fn frame_work(
        &self,
        mut work: vela::diagnostics::FrameWork,
    ) -> vela::diagnostics::FrameWork {
        if let Some(link) = &self.link {
            work.worker_pid = Some(link.worker.0.id());
            if link.target == "NPU" && self.spare.is_none() && self.stats.updates > 0 {
                work.npu = Some(vela::diagnostics::NpuStats {
                    last_inference_ms: self.stats.last_inference_ms,
                    updates: self.stats.updates,
                });
            }
        }
        work
    }

    pub fn readout(&self) -> &str {
        if self.spare.is_some() {
            "WEATHER OFF"
        } else if let Some(link) = &self.link {
            &link.status
        } else {
            "WEATHER BAKED"
        }
    }

    pub fn key(&mut self, key: PhysicalKey, pipe: &mut LightingPipeline, queue: &w::Queue) -> bool {
        let PhysicalKey::Code(code) = key else {
            return false;
        };
        if code == KeyCode::KeyN {
            std::mem::swap(&mut self.spare, &mut pipe.renderer.surface);
            println!(
                "Weather: {}",
                if self.spare.is_none() { "on" } else { "off" }
            );
        } else if code == KeyCode::KeyX && self.link.is_some() {
            self.climate = (self.climate + 1) % CLIMATES.len();
            println!("Weather: {}", CLIMATES[self.climate].0);
        } else if code == KeyCode::KeyY && self.layout.preset == TERRAIN {
            return false;
        } else if let Some(index) = EFFECTS.iter().position(|(_, k)| *k == code) {
            self.mask ^= 1 << index;
            self.uniforms(queue);
            println!(
                "Weather {}: {}",
                EFFECTS[index].0,
                if self.mask & (1 << index) != 0 {
                    "on"
                } else {
                    "off"
                }
            );
        } else {
            return false;
        }
        true
    }

    pub fn uniforms(&self, queue: &w::Queue) {
        let params = [
            self.banks.fields.params(self.presentation, self.mask),
            self.eyes[0].extend(0.).to_array(),
            self.eyes[1].extend(0.).to_array(),
            self.banks.lighting.params(self.presentation, 0),
            self.banks.fog.params(self.presentation, 0),
        ];
        let words = params.map(|v| v.map(f32::to_le_bytes));
        let count = uniform_vectors(self.layout);
        queue.write_buffer(
            &self.params,
            0,
            words[..count].as_flattened().as_flattened(),
        );
    }

    /// Translate water vapour across the deck and project two crown heights
    /// relative to the reference azimuth. Motion is in world units, never UV
    /// offsets derived from the camera. Preserve identical speed at both sizes.
    pub fn controls(&self, sun: SunLight) -> protocol::Controls {
        let scale = self.layout.side as f32 / 256.;
        let t = self.seconds as f32;
        let (dx, dz) = if self.layout.preset == TERRAIN {
            (0., 0.)
        } else {
            (sun.direction.x - 0.06, sun.direction.z + 0.996)
        };
        let offsets = [
            t * 5.,
            -t * 2.,
            t * 10.,
            t * 3.,
            dx * 7.,
            dz * 7.,
            dx * 19.,
            dz * 19.,
        ];
        let mut words = protocol::Controls::default();
        let (motion, climate) = words.split_at_mut(offsets.len());
        motion.copy_from_slice(&offsets.map(|v| ((v * scale).round() as i32).to_le_bytes()));
        // Rain bands replenish standing water between bursts. As the
        // ground dries the same variation has progressively less effect.
        let [rain, cold] = self.conditions;
        let rain = (rain * (1. + 0.11 * (t * 0.42).sin())).min(1.);
        climate.copy_from_slice(&[rain, cold].map(f32::to_le_bytes));
        words
    }

    pub fn upload(&mut self, queue: &w::Queue, frame: &Frame) -> Result<()> {
        self.banks
            .advance(self.layout, &self.schedule, self.presentation);
        let [x, y, z, ..] = self.schedule.view;
        self.eyes = [
            self.eyes[1],
            Vec3::from_array([x, y, z].map(f32::from_le_bytes)),
        ];
        let stride = (self.layout.side * self.layout.side * 4) as usize;
        let layers = frame.update.layers(self.layout);
        let mut start = layers.start;
        // Coalesce adjacent layers when the banks agree. One upload for
        // coupled transport, and one for a camera-only fog refresh.
        while start < layers.end {
            let bank = self.banks.destination(start);
            let mut end = start + 1;
            while end < layers.end && self.banks.destination(end) == bank {
                end += 1;
            }
            let bytes = &frame.data[start as usize * stride..end as usize * stride];
            self.maps
                .write_layers_at(queue, bank + start, end - start, &[bytes])?;
            start = end;
        }
        Ok(())
    }

    pub fn advance(
        &mut self,
        queue: &w::Queue,
        eye: Vec3,
        sun: SunLight,
        dt: f64,
        wall: std::time::Duration,
    ) -> Result<()> {
        if self.link.is_none() || self.spare.is_some() {
            return Ok(());
        }
        self.presentation += wall.as_secs_f64();
        self.seconds += dt;
        self.stats.active_s += wall.as_secs_f64();
        // Ease into the new weather rather than popping the whole snow line.
        let blend = 1. - (-1.4 * dt as f32).exp();
        for (current, target) in self.conditions.iter_mut().zip(CLIMATES[self.climate].1) {
            *current += (target - *current) * blend;
        }
        let Some(link) = &mut self.link else {
            return Ok(());
        };
        let received = link.receive()?;
        let mut idle = link.idle.take();
        if let Some(frame) = received {
            let start = Instant::now();
            self.upload(queue, &frame)?;
            self.stats.upload_ms += start.elapsed().as_secs_f64() * 1e3;
            self.stats.updates += 1;
            self.stats.uploaded += frame.update.bytes(self.layout).len() as u64;
            match frame.update {
                Update::Full => self.stats.full += 1,
                Update::Relight => self.stats.relight += 1,
                Update::Fog => self.stats.fog += 1,
            }
            self.stats.model_ms += frame.model_ms;
            self.stats.last_inference_ms = frame.model_ms;
            self.stats.round_trip_ms += frame.round_trip_ms;
            self.stats.slowest_ms = self.stats.slowest_ms.max(frame.round_trip_ms);
            idle = Some(frame.data);
        }
        if let Some(data) = idle {
            let request = self.schedule.request(
                self.presentation,
                (dt > 0.).then_some(self.seconds),
                self.layout,
                view(eye, sun),
                self.mask & FOG != 0,
            );
            let command = request.map(|update| {
                if self.schedule.refresh_fields {
                    self.field_controls = self.controls(sun);
                }
                Control {
                    update,
                    weather: self.field_controls,
                    view: self.schedule.view,
                }
            });
            if let Some(link) = &mut self.link {
                if let Some(command) = command {
                    link.requests.try_send((command, data))?;
                    link.pending_since = Some(Instant::now());
                } else {
                    link.idle = Some(data);
                }
            }
        }
        self.uniforms(queue);
        Ok(())
    }
}

impl Drop for Weather {
    fn drop(&mut self) {
        if let Some(link) = &self.link {
            let n = self.stats.updates.max(1) as f64;
            let stats = json!({
                "worker_pid": link.worker.0.id(), "ort_target": link.target,
                "transport": self.layout.transport,
                "ambient_layer": self.layout.ambient,
                "ort_ms_mean": (self.stats.updates > 0).then_some(self.stats.model_ms / n),
                "updates": self.stats.updates, "active_s": self.stats.active_s, "requested_hz": 1. / self.schedule.fast.period,
                "field_hz": 1. / self.schedule.fields.period,
                "full_updates": self.stats.full, "relight_updates": self.stats.relight, "fog_updates": self.stats.fog,
                "uploaded_bytes": self.stats.uploaded,
                "in_flight": link.idle.is_none().then_some(self.schedule.update as u8),
                "round_trip_ms_mean": self.stats.round_trip_ms / n, "upload_ms_mean": self.stats.upload_ms / n,
                "round_trip_ms_max": self.stats.slowest_ms, "bytes_per_update": self.stats.uploaded as f64 / n,
            });
            eprintln!("Weather: {stats}");
        }
    }
}
