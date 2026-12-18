//! cargo run --release --example shaders
//! cargo run --release --features texture-rgba8 --example shaders -- --mode textures
//! cargo run --release --features pbr --example shaders -- --mode pbr
//! cargo run --release --features ibl,textured-geometry,hdr-transparency --example shaders -- --mode pbr
//! cargo run --release --features texture-bc7,ktx2 --example shaders -- --ktx2 map.ktx2
//! Interactive visual parity showcase & benchmark comparing GLSL `#version 450` against
//! Three.js-style TSL `NodeMaterial` through Vela's common `scene_contract()` -> WGSL -> `wgpu`.

#[path = "shader_lab/benchmark.rs"]
pub mod benchmark;
#[path = "shader_lab/controls.rs"]
pub mod controls;
#[path = "shader_lab/devtools.rs"]
pub mod devtools;
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "shader_lab/hud.rs"]
pub mod hud;
#[path = "shader_lab/materials.rs"]
pub mod materials;
#[cfg(feature = "packed-vertices")]
#[path = "shader_lab/packing.rs"]
pub mod packing;
#[path = "shader_lab/readback.rs"]
pub mod readback;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "shader_lab/scene.rs"]
pub mod scene;
#[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
#[path = "shader_lab/textures.rs"]
pub mod textures;
#[path = "shader_lab/window.rs"]
pub mod window;

use anyhow::{Context, Result};
use devtools::{ShaderDevtools, ShaderSnapshot};
use materials::{DiffPipeline, compile_pair};
use readback::ParityReport;
use scene::GalleryScene;
use std::{
    f32::consts::TAU,
    fmt::Write,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameTimes,
    gpu::{self, GpuScene, PassTimer, Renderer, wgpu as w},
    hud::Hud,
    prelude::*,
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const SHADOW_SIZE: u32 = 2048;
pub const INITIAL_ANIM_TIME: f32 = 1.6;
pub const FIXED_STEP_SECS: f32 = 1.0 / 60.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Split,
    Glsl,
    Tsl,
    Diff,
    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
    Textures,
    #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
    Pbr,
}

impl ViewMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Split => "SPLIT (GLSL | TSL)",
            Self::Glsl => "GLSL #version 450",
            Self::Tsl => "TSL NodeMaterial",
            Self::Diff => "DIFF |GLSL - TSL| x16",
            #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
            Self::Textures => "TEXTURES | ATMOSPHERE",
            #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
            Self::Pbr => "PBR | NORMAL ORM EMISSIVE ALPHA",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub mode: ViewMode,
    pub headless: bool,
    pub benchmark: bool,
    pub save: bool,
    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
    pub map_file: Option<String>,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub hud: bool,
    pub vsync: bool,
    pub frozen: bool,
    pub port: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            #[cfg(feature = "showcase")]
            mode: ViewMode::Pbr,
            #[cfg(all(feature = "texture-rgba8", not(feature = "showcase")))]
            mode: ViewMode::Textures,
            #[cfg(not(feature = "texture-rgba8"))]
            mode: ViewMode::Split,
            headless: false,
            benchmark: false,
            save: false,
            #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
            map_file: None,
            frames: None,
            output: None,
            hud: true,
            vsync: false,
            frozen: false,
            port: None,
        }
    }
}

pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--mode" => {
                let raw = it.next().context("--mode requires split|glsl|tsl|diff")?;
                o.mode = match raw.to_ascii_lowercase().as_str() {
                    "split" => ViewMode::Split,
                    "glsl" => ViewMode::Glsl,
                    "tsl" => ViewMode::Tsl,
                    "diff" => ViewMode::Diff,
                    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
                    "textures" => ViewMode::Textures,
                    #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
                    "pbr" => ViewMode::Pbr,
                    other => {
                        anyhow::bail!(
                            "unsupported --mode `{other}` (see --help for available modes and texture features)"
                        )
                    }
                };
            }
            "--headless" => o.headless = true,
            "--benchmark" => o.benchmark = true,
            "--save" => o.save = true,
            #[cfg(feature = "ktx2")]
            "--ktx2" => {
                o.map_file = Some(it.next().context("--ktx2 requires a file")?);
                o.mode = ViewMode::Textures;
            }
            "--frames" => {
                let raw = it.next().context("--frames requires a count")?;
                o.frames = Some(raw.parse::<u32>()?.max(1));
            }
            "--output" => {
                o.output = Some(it.next().context("--output requires a path")?);
            }
            "--no-hud" => o.hud = false,
            "--vsync" => o.vsync = true,
            "--frozen" => o.frozen = true,
            "--port" => {
                let raw = it.next().context("--port requires a port")?;
                o.port = Some(raw.parse::<u16>()?);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: shaders [--mode split|glsl|tsl|diff|textures|pbr] [--ktx2 FILE] [--headless] [--benchmark] [--save] [--frames N] [--output FILE.ppm] [--no-hud] [--vsync] [--frozen] [--port P]\nDrag to orbit, scroll to zoom, R to reset. Click modes or press 1-5. Space pauses, H hides the HUD.\nGenerated maps use texture-rgba8 (default); add --features pbr for standard materials or e.g. --features texture-bc7,ktx2 for files."
                );
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }
    if o.benchmark && o.frames.is_none() {
        o.frames = Some(60);
    } else if o.headless && o.frames.is_none() {
        o.frames = Some(1);
    }
    Ok(o)
}

pub struct OffscreenTargets {
    pub width: u32,
    pub height: u32,
    pub glsl_tex: w::Texture,
    pub glsl_view: w::TextureView,
    pub tsl_tex: w::Texture,
    pub tsl_view: w::TextureView,
    pub diff_group: w::BindGroup,
}

impl OffscreenTargets {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        width: u32,
        height: u32,
        diff: &DiffPipeline,
    ) -> Self {
        let make = |label| {
            let tex = device.create_texture(&w::TextureDescriptor {
                label: Some(label),
                size: w::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT
                    | w::TextureUsages::TEXTURE_BINDING
                    | w::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (glsl_tex, glsl_view) = make("shader lab offscreen glsl");
        let (tsl_tex, tsl_view) = make("shader lab offscreen tsl");
        let diff_group = diff.bind_group(device, &glsl_view, &tsl_view);
        Self {
            width: width.max(1),
            height: height.max(1),
            glsl_tex,
            glsl_view,
            tsl_tex,
            tsl_view,
            diff_group,
        }
    }
}

pub struct ShaderLab {
    pub opts: Options,
    pub format: w::TextureFormat,
    pub device: w::Device,
    pub queue: w::Queue,
    pub depth: w::TextureView,
    pub offscreen: OffscreenTargets,
    pub diff_pipe: DiffPipeline,
    pub renderer_glsl: Renderer,
    pub renderer_tsl: Renderer,
    pub renderer_builtin: Renderer,
    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
    pub renderer_textured: Option<Renderer>,
    #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
    pub renderer_pbr: Renderer,
    #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
    pub lighting: vela::lighting::LightingPipeline,
    pub compiled_glsl_us: f64,
    pub compiled_tsl_us: f64,
    pub compile_speedup: f64,
    pub glsl_wgsl_bytes: usize,
    pub tsl_wgsl_bytes: usize,
    pub hud: Hud,
    pub controls: controls::Controls,
    pub timer: Option<PassTimer>,
    pub frames: FrameTimes<120>,
    pub gallery: GalleryScene,
    pub view: RenderList,
    pub shadow_list: RenderList,
    pub light: Light,
    pub anim_time: f32,
    pub paused: bool,
    pub camera_override: bool,
    pub last: Option<Instant>,
    pub time: Time,
    pub gpu_ms: Option<f64>,
    pub parity: Option<ParityReport>,
    pub parity_dirty: bool,
    pub rgba_glsl: Vec<u8>,
    pub rgba_tsl: Vec<u8>,
    pub present_label: String,
    pub status: String,
    pub dt_bridge: ShaderDevtools,
}

impl ShaderLab {
    pub fn new(
        opts: Options,
        adapter: &w::Adapter,
        format: w::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let compiled = compile_pair()?;
        let shared_scene = GpuScene::shared(&device);

        let mut renderer_glsl =
            Renderer::with_compiled_shader(&device, format, SHADOW_SIZE, &compiled.glsl)?;
        renderer_glsl.share_gpu_scene(Arc::clone(&shared_scene));

        let mut renderer_tsl =
            Renderer::with_compiled_shader(&device, format, SHADOW_SIZE, &compiled.tsl)?;
        renderer_tsl.share_gpu_scene(Arc::clone(&shared_scene));

        let renderer_builtin = Renderer::with_gpu_scene(&device, format, SHADOW_SIZE, shared_scene);

        let diff_pipe = DiffPipeline::new(&device, format)?;
        let depth = gpu::depth_texture(&device, width.max(1), height.max(1));
        let offscreen = OffscreenTargets::new(&device, format, width, height, &diff_pipe);
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(1536);
        let timer = PassTimer::new(&device, &queue);
        let mut gallery = scene::build_gallery()?;
        gallery.fit_viewport(width, height);
        #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
        let renderer_textured = {
            let shader = vela::shader::create_shader_module(
                &device,
                &textures::compile_atmosphere()?,
                Some("Orbital atmosphere"),
            );
            let renderer =
                textures::gallery_maps(&device, &queue, &mut gallery, opts.map_file.as_deref())?
                    .map(|maps| {
                        Renderer::with_textured_shader(
                            &device,
                            format,
                            SHADOW_SIZE,
                            maps,
                            Arc::clone(&renderer_builtin.scene_gpu),
                            &shader,
                        )
                    });
            if opts.mode == ViewMode::Textures && renderer.is_none() {
                anyhow::bail!(
                    "enable texture-rgba8 for generated maps or supply --ktx2 FILE with the matching format feature"
                );
            }
            renderer
        };
        #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
        let renderer_pbr = Renderer::with_materials_and_scene(
            &device,
            format,
            SHADOW_SIZE,
            textures::generated::pbr(&device, &queue, &mut gallery)?,
            Arc::clone(&renderer_builtin.scene_gpu),
        )?;
        #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
        let lighting = {
            let mut pipe = vela::lighting::LightingPipeline::with_gpu_scene(
                &device,
                &queue,
                format,
                width,
                height,
                SHADOW_SIZE,
                Arc::clone(&renderer_builtin.scene_gpu),
            );
            let table = renderer_pbr
                .pbr
                .as_ref()
                .context("missing PBR table")?
                .table
                .clone();
            pipe.set_materials(table)?;
            #[cfg(feature = "textured-geometry")]
            if let Some(mesh) = gallery.scene.get_mut::<Mesh>(gallery.planet) {
                mesh.set_geometry(mesh.geometry.virtualized(96)?);
            }
            #[cfg(feature = "ibl")]
            {
                let sky: Vec<_> = (0..128 * 64)
                    .map(|i| {
                        let y = (i / 128) as f32 / 64.;
                        let panel = if (28..40).contains(&(i % 128)) && y < 0.4 {
                            4.
                        } else {
                            0.
                        };
                        [0.06 + panel, 0.08 + panel, 0.05 + (1. - y) * 0.32 + panel]
                    })
                    .collect();
                let probe = vela::lighting::ibl::Probe::bake(&sky, [128, 64], 64, 128)
                    .context("bake studio lighting")?;
                anyhow::ensure!(pipe.renderer.set_environment(&queue, Some(&probe)));
            }
            pipe
        };
        let paused = opts.frozen;
        let dt_bridge = ShaderDevtools::start(opts.port, opts.headless);

        let rgba_cap = (width.max(1) as usize) * (height.max(1) as usize) * 4;
        Ok(Self {
            opts,
            format,
            device,
            queue,
            depth,
            offscreen,
            diff_pipe,
            renderer_glsl,
            renderer_tsl,
            renderer_builtin,
            #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
            renderer_textured,
            #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
            renderer_pbr,
            #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
            lighting,
            compiled_glsl_us: compiled.glsl_us,
            compiled_tsl_us: compiled.tsl_us,
            compile_speedup: compiled.speedup(),
            glsl_wgsl_bytes: compiled.glsl.wgsl.len(),
            tsl_wgsl_bytes: compiled.tsl.wgsl.len(),
            hud,
            controls: controls::Controls::default(),
            timer,
            frames: FrameTimes::default(),
            gallery,
            view: RenderList::new(),
            shadow_list: RenderList::new(),
            light: Light::BLACK,
            anim_time: INITIAL_ANIM_TIME,
            paused,
            camera_override: false,
            last: None,
            time: Time::default(),
            gpu_ms: None,
            parity: None,
            parity_dirty: true,
            rgba_glsl: Vec::with_capacity(rgba_cap),
            rgba_tsl: Vec::with_capacity(rgba_cap),
            present_label: "Offscreen".into(),
            status: String::with_capacity(512),
            dt_bridge,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        self.gallery.fit_viewport(w, h);
        self.depth = gpu::depth_texture(&self.device, w, h);
        self.offscreen = OffscreenTargets::new(&self.device, self.format, w, h, &self.diff_pipe);
    }

    pub fn prepare_scene(&mut self, width: u32, height: u32) -> Result<bool> {
        self.gallery.update(self.anim_time, self.camera_override);
        #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
        {
            let enabled = self.opts.mode == ViewMode::Pbr;
            let scene = &mut self.gallery.scene;
            let planet = self.gallery.planet;
            if scene
                .get::<Mesh>(planet)
                .is_some_and(|m| (m.material.metalness != 0.) != enabled)
                && let Some(mesh) = scene.get_mut::<Mesh>(planet)
            {
                mesh.material.emissive = if enabled {
                    Vec3::new(1.6, 0.53, 0.12)
                } else {
                    Vec3::ZERO
                };
                mesh.material.metalness = if enabled { 0.8 } else { 0. };
                if let Some(sky) = scene.get_mut::<Mesh>(self.gallery.sky) {
                    sky.material.metalness = if enabled { 1. } else { 0. };
                    sky.material.emissive = if enabled { Vec3::ONE } else { Vec3::ZERO };
                }
            }
        }
        self.view
            .capture(&mut self.gallery.scene, self.gallery.camera, width, height)?;
        self.light = Light::from_scene(&self.gallery.scene);
        let use_shadow =
            DirectionalLight::primary_from_scene(&self.gallery.scene).is_some_and(|(_, sun)| {
                sun.cast_shadow
                    && SHADOW_SIZE > 1
                    && self.light.radiance.max_element() > 0.0
                    && gpu::build_auto_shadow_view(
                        &mut self.shadow_list,
                        &self.gallery.scene,
                        &self.view,
                        self.light.direction,
                        sun.shadow_extent,
                        SHADOW_SIZE,
                    )
            });
        Ok(use_shadow)
    }

    /// Render full-frame GLSL and TSL to offscreen targets (without HUD), read back pixels,
    /// and compute exact GLSL-vs-TSL visual parity metrics.
    pub fn measure_parity(&mut self) -> Result<ParityReport> {
        let width = self.offscreen.width;
        let height = self.offscreen.height;
        let use_shadow = self.prepare_scene(width, height)?;
        let shadow_ref = use_shadow.then_some(&self.shadow_list);

        self.renderer_glsl.time_seconds = self.anim_time;
        self.renderer_tsl.time_seconds = self.anim_time;
        self.renderer_glsl
            .prepare(&self.queue, &self.view, self.light, shadow_ref)?;
        self.renderer_tsl
            .prepare(&self.queue, &self.view, self.light, shadow_ref)?;

        let clear = self.gallery.scene.background;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer_glsl.draw_shadows(&mut encoder);
        {
            let mut pass = gpu::begin_pass_fast(
                &mut encoder,
                &self.offscreen.glsl_view,
                &self.depth,
                clear,
                None,
            );
            self.renderer_glsl.draw(&mut pass);
        }
        self.renderer_tsl.draw_shadows(&mut encoder);
        {
            let mut pass = gpu::begin_pass_fast(
                &mut encoder,
                &self.offscreen.tsl_view,
                &self.depth,
                clear,
                None,
            );
            self.renderer_tsl.draw(&mut pass);
        }
        self.queue.submit([encoder.finish()]);

        readback::read_texture_rgba(
            &self.device,
            &self.queue,
            &self.offscreen.glsl_tex,
            &mut self.rgba_glsl,
        )?;
        readback::read_texture_rgba(
            &self.device,
            &self.queue,
            &self.offscreen.tsl_tex,
            &mut self.rgba_tsl,
        )?;
        let report = readback::compute_parity(&self.rgba_glsl, &self.rgba_tsl);
        self.parity = Some(report);
        self.parity_dirty = false;
        Ok(report)
    }

    pub fn draw(
        &mut self,
        target: &w::TextureView,
        width: u32,
        height: u32,
        sync_after: bool,
    ) -> Result<()> {
        let frame_start = Instant::now();
        let dt = self.last.replace(frame_start).map(|p| frame_start - p);
        if let Some(d) = dt {
            self.frames.record(d);
            self.time.delta = d;
            self.time.elapsed += d;
        }
        self.time.frame += 1;

        if self.offscreen.width != width || self.offscreen.height != height {
            self.resize(width, height);
        }

        let (step_once, edited) = self
            .dt_bridge
            .poll_command(&mut self.gallery.scene, &mut self.paused);
        if edited == Some(self.gallery.camera)
            && let Ok(tr) = self.gallery.scene.transform(self.gallery.camera)
        {
            let offset = tr.position - scene::CAMERA_TARGET;
            self.gallery.zoom = offset
                .length()
                .clamp(*scene::ZOOM_RANGE.start(), *scene::ZOOM_RANGE.end());
            self.gallery.pitch = offset.y.atan2(offset.x.hypot(offset.z)).clamp(-1.54, 1.54);
            self.gallery.orbit = offset.x.atan2(offset.z).rem_euclid(TAU);
            self.camera_override = true;
        }

        if !self.paused || step_once {
            let step_dt = if self.opts.headless || step_once {
                FIXED_STEP_SECS
            } else {
                dt.unwrap_or(Duration::ZERO).as_secs_f32().min(0.05)
            };
            self.anim_time += step_dt;
            self.time.tick += 1;
        }

        let parity_just_rendered = if self.parity_dirty {
            let _ = self.measure_parity()?;
            true
        } else {
            false
        };

        let use_shadow = self.prepare_scene(width, height)?;

        if let Some(ms) = self.timer.as_mut().and_then(PassTimer::take_ms) {
            self.gpu_ms = Some(ms);
        }

        let summary = self.frames.summary();
        self.update_hud(width, height, summary)?;
        let shadow_ref = use_shadow.then_some(&self.shadow_list);

        let clear = self.gallery.scene.background;
        let mut encoder = self.device.create_command_encoder(&Default::default());

        match self.opts.mode {
            ViewMode::Split => {
                self.renderer_glsl.time_seconds = self.anim_time;
                self.renderer_tsl.time_seconds = self.anim_time;
                self.renderer_glsl
                    .prepare(&self.queue, &self.view, self.light, shadow_ref)?;
                self.renderer_tsl
                    .prepare(&self.queue, &self.view, self.light, shadow_ref)?;
                self.renderer_glsl.draw_shadows(&mut encoder);
                self.renderer_tsl.draw_shadows(&mut encoder);

                let ts = self.timer.as_ref().and_then(PassTimer::writes);
                let mut pass = gpu::begin_pass_fast(&mut encoder, target, &self.depth, clear, ts);
                let split_x = ((width as f32 * self.controls.split).round() as u32).clamp(1, width);
                pass.set_scissor_rect(0, 0, split_x, height);
                self.renderer_glsl.draw(&mut pass);
                if width > split_x {
                    pass.set_scissor_rect(split_x, 0, width - split_x, height);
                    self.renderer_tsl.draw(&mut pass);
                }
                pass.set_scissor_rect(0, 0, width, height);
                if self.opts.hud {
                    self.hud.draw(&self.device, &self.queue, &mut pass);
                }
            }
            ViewMode::Diff => {
                if !parity_just_rendered {
                    self.renderer_glsl.time_seconds = self.anim_time;
                    self.renderer_tsl.time_seconds = self.anim_time;
                    self.renderer_glsl
                        .prepare(&self.queue, &self.view, self.light, shadow_ref)?;
                    self.renderer_tsl
                        .prepare(&self.queue, &self.view, self.light, shadow_ref)?;
                    self.renderer_glsl.draw_shadows(&mut encoder);
                    {
                        let mut pass = gpu::begin_pass_fast(
                            &mut encoder,
                            &self.offscreen.glsl_view,
                            &self.depth,
                            clear,
                            None,
                        );
                        self.renderer_glsl.draw(&mut pass);
                    }
                    self.renderer_tsl.draw_shadows(&mut encoder);
                    {
                        let mut pass = gpu::begin_pass_fast(
                            &mut encoder,
                            &self.offscreen.tsl_view,
                            &self.depth,
                            clear,
                            None,
                        );
                        self.renderer_tsl.draw(&mut pass);
                    }
                }
                let ts = self.timer.as_ref().and_then(PassTimer::writes);
                let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                    label: Some("shader lab diff pass"),
                    timestamp_writes: ts,
                    color_attachments: &[Some(w::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: w::Operations {
                            load: w::LoadOp::Clear(w::Color::BLACK),
                            store: w::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                self.diff_pipe.draw(&mut pass, &self.offscreen.diff_group);
                if self.opts.hud {
                    self.hud
                        .draw_without_depth(&self.device, &self.queue, &mut pass);
                }
            }
            #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
            ViewMode::Pbr => {
                self.lighting.render(
                    &self.queue,
                    &mut self.gallery.scene,
                    self.gallery.camera,
                    target,
                )?;
                self.gpu_ms = self.lighting.extractor.telemetry.timings.total_ms();
                if self.opts.hud {
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("lit gallery HUD"),
                        color_attachments: &[Some(w::RenderPassColorAttachment {
                            view: target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: w::Operations {
                                load: w::LoadOp::Load,
                                store: w::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    self.hud
                        .draw_without_depth(&self.device, &self.queue, &mut pass);
                }
            }
            mode => {
                let renderer = match mode {
                    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
                    ViewMode::Textures => self
                        .renderer_textured
                        .as_mut()
                        .context("no texture loaded")?,
                    #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
                    ViewMode::Pbr => &mut self.renderer_pbr,
                    ViewMode::Tsl => &mut self.renderer_tsl,
                    _ => &mut self.renderer_glsl,
                };
                renderer.time_seconds = self.anim_time;
                renderer.prepare(&self.queue, &self.view, self.light, shadow_ref)?;
                renderer.draw_shadows(&mut encoder);
                let ts = self.timer.as_ref().and_then(PassTimer::writes);
                let mut pass = gpu::begin_pass_fast(&mut encoder, target, &self.depth, clear, ts);
                renderer.draw(&mut pass);
                if self.opts.hud {
                    self.hud.draw(&self.device, &self.queue, &mut pass);
                }
            }
        }

        #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
        let timed = self.opts.mode != ViewMode::Pbr;
        #[cfg(not(all(feature = "advanced-lighting", feature = "texture-rgba8")))]
        let timed = true;
        if timed && let Some(timer) = &mut self.timer {
            timer.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if sync_after {
            self.device.poll(w::PollType::wait_indefinitely())?;
        }

        let cpu_ms = frame_start.elapsed().as_secs_f64() * 1e3;
        let snap = ShaderSnapshot {
            scene: &self.gallery.scene,
            time: self.time,
            camera: self.gallery.camera,
            view: &self.view,
            mode_label: self.opts.mode.label(),
            glsl_compile_us: self.compiled_glsl_us,
            tsl_compile_us: self.compiled_tsl_us,
            glsl_wgsl_bytes: self.glsl_wgsl_bytes,
            tsl_wgsl_bytes: self.tsl_wgsl_bytes,
            gpu_ms: self.gpu_ms,
            wall_ms: summary.mean_ms,
            cpu_ms,
            parity: self.parity,
        };
        self.dt_bridge.publish(self.paused, &snap);
        Ok(())
    }

    pub fn update_hud(
        &mut self,
        width: u32,
        height: u32,
        s: vela::diagnostics::Summary,
    ) -> std::fmt::Result {
        self.status.clear();
        writeln!(
            self.status,
            "Mode: {}   |   t = {:.2}s{}   |   {}",
            self.opts.mode.label(),
            self.anim_time,
            if self.paused { " [PAUSED]" } else { "" },
            self.present_label
        )?;
        writeln!(
            self.status,
            "GLSL #450: {:>6.1} us ({} B)  |  TSL NodeMaterial: {:>5.1} us ({} B)  [{:.1}x faster]",
            self.compiled_glsl_us,
            self.glsl_wgsl_bytes,
            self.compiled_tsl_us,
            self.tsl_wgsl_bytes,
            self.compile_speedup
        )?;
        write!(
            self.status,
            "{:.0} FPS  {:.2} ms (p95 {:.2})",
            s.fps, s.mean_ms, s.p95_ms
        )?;
        if let Some(ms) = self.gpu_ms {
            write!(self.status, "  |  GPU {ms:.3} ms")?;
        }
        if let Some(p) = self.parity {
            write!(
                self.status,
                "  |  PSNR {}  mean {:.3}  max {}",
                p.psnr(),
                p.mean_abs_diff,
                p.max_channel_diff
            )?;
        }
        writeln!(self.status)?;
        write!(
            self.status,
            "1:Split  2:GLSL  3:TSL  D:Diff  Space:Pause  H:HUD  V:VSync  Drag:Orbit  Wheel:Zoom  R:Reset"
        )?;
        self.draw_controls(width, height, s)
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
    let total = opts.frames.unwrap_or(1).max(1);
    let output = opts.output.clone();

    let mut lab = ShaderLab::new(opts, &adapter, format, WIDTH, HEIGHT)?;
    let tex = lab.device.create_texture(&w::TextureDescriptor {
        label: Some("shader lab headless"),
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

    let t0 = Instant::now();
    for i in 0..total {
        lab.draw(&view, WIDTH, HEIGHT, i + 1 == total)?;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "GPU: {} ({:?}) | Mode: {} | {} frame(s) in {:.3}s ({:.2} ms/f)",
        info.name,
        info.backend,
        lab.opts.mode.label(),
        total,
        elapsed,
        elapsed * 1e3 / total as f64
    );
    println!(
        "Compile: GLSL {:.1} us ({} B WGSL) vs TSL {:.1} us ({} B WGSL) -> TSL {:.1}x faster",
        lab.compiled_glsl_us,
        lab.glsl_wgsl_bytes,
        lab.compiled_tsl_us,
        lab.tsl_wgsl_bytes,
        lab.compile_speedup
    );
    if let Some(p) = lab.parity {
        println!(
            "Parity (GLSL vs TSL): PSNR {} | mean |delta| {:.4}/255 | max ch delta {} | non-black {:.1}%",
            p.psnr(),
            p.mean_abs_diff,
            p.max_channel_diff,
            p.non_black_pct
        );
    }
    if let Some(path) = output {
        readback::save_texture_ppm(&lab.device, &lab.queue, &tex, &path)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    if opts.benchmark {
        return benchmark::run_benchmark(opts);
    }
    if opts.headless {
        return run_headless(opts);
    }
    window::run(opts)
}
