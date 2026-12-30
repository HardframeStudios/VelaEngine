//! Saturn compositor plus a survey overlay built from
//! `vela::ui`: survey MFD (top left), telemetry MFD with the frame-time
//! trace (top right), streaming MFD (bottom right) and a clickable control
//! dock (bottom left). The overlay lives in the fixed `WIDTH × HEIGHT` HUD
//! space that `draw` letterboxes into the window.

use super::{
    TEXTURES,
    catalog::PER_PAGE,
    debris::Debris,
    frame_height, frame_width,
    orbits::{Flight, GM, SUN},
};
use anyhow::Result;
use std::fmt::Write;
use vela::hud_kit::{Corner, Spark, anchor, bars, bounds, chip, chrome, segments, space, spark};
use vela::{
    asset::residency::ResidencyManager,
    diagnostics::FrameTimes,
    gpu::wgpu as w,
    hud::Hud,
    input::Actions,
    prelude::*,
    shader::{self, StageMask},
    ui::{Element, Ui, UiInput, button, column, row, text},
    winit::{event::MouseButton, keyboard::KeyCode},
};

/// Highest and lowest time acceleration reachable with `+`/`-`.
pub const RATE_RANGE: [f32; 2] = [1., 5760.];
/// Zoom clamp of `Flight::navigate`, shown as the range gauge.
pub const ZOOM_RANGE: [f32; 2] = [0.025, 1.9];

/// Pointer and menu actions fed from window events in HUD space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointer {
    Click,
    Previous,
    Next,
    Accept,
}

/// Survey commands shared by the keyboard and the control dock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Pause,
    Camera(usize),
    Tour,
    Velocity,
    Slower,
    Faster,
}

impl Command {
    /// The single code path for keys and dock clicks.
    pub fn apply(self, f: &mut Flight) {
        match self {
            Self::Pause => f.paused = !f.paused,
            Self::Camera(i) => f.manual = Some(i),
            Self::Tour => {
                f.manual = None;
                f.orbit_time = None;
                f.azimuth = 0.;
                f.elevation = 0.;
                f.zoom = 1.;
            }
            Self::Velocity => f.velocity = !f.velocity,
            Self::Slower => f.rate = (f.rate * 0.5).max(RATE_RANGE[0]),
            Self::Faster => f.rate = (f.rate * 2.).min(RATE_RANGE[1]),
        }
    }
}

/// Overlay state: input bridge, UI focus and reused readout strings.
pub struct Overlay {
    pub feedback: crate::feedback::Feedback,
    pub actions: Actions<Pointer>,
    pub dock: Ui<Command>,
    pub panels: Ui<Command>,
    pub slots: [String; 13],
    /// Last dock click, taken by the window and applied like a key.
    pub command: Option<Command>,
}

impl Default for Overlay {
    fn default() -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Pointer::Click, MouseButton::Left)
            .bind(Pointer::Previous, KeyCode::PageUp)
            .bind(Pointer::Next, KeyCode::PageDown)
            .bind(Pointer::Accept, KeyCode::Enter);
        Self {
            actions,
            feedback: Default::default(),
            dock: chrome::ui(),
            panels: chrome::ui(),
            slots: std::array::from_fn(|_| String::with_capacity(32)),
            command: None,
        }
    }
}

pub struct Observatory {
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
    pub uniform: w::Buffer,
    pub debris: Debris,
    pub hud: Hud,
    pub frames: FrameTimes<60>,
    pub overlay: Overlay,
}

impl Observatory {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        depth: &w::TextureView,
        ice: &w::TextureView,
        pipe: &vela::lighting::LightingPipeline,
        stream: &vela::asset::instances::InstanceStream,
    ) -> Result<Self> {
        let contract = ShaderContract::new("ring observatory")
            .uniform(0, 0, "cam", StageMask::FRAGMENT, Some(112))
            .texture_2d(0, 1, "scene_depth", StageMask::FRAGMENT, false)
            .texture_2d(0, 2, "ice", StageMask::FRAGMENT, false)
            .vertex_entry("vertex")
            .fragment_entry("fragment");
        let compiled = shader::compile_glsl_str(include_str!("saturn.glsl"), &[], contract)?;
        let module = shader::create_shader_module(device, &compiled, Some("Saturn"));
        let layout = shader::bind_group_layout_from_contract(device, &compiled.contract, 0, None);
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("Saturn and eclipse composite"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: vela_shader::pipeline_cache!(device),
        });
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("survey camera"),
            size: 112,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(depth),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(ice),
                },
            ],
        });
        let mut hud = Hud::with_depth_format(device, format, None);
        hud.glyphs.reserve(1536);
        Ok(Self {
            pipeline,
            group,
            debris: Debris::new(device, format, depth, &uniform, pipe, stream)?,
            uniform,
            hud,
            frames: FrameTimes::default(),
            overlay: Overlay::default(),
        })
    }

    pub fn prepare(
        &mut self,
        list: &RenderList,
        flight: &Flight,
        manager: &ResidencyManager,
    ) -> Result<()> {
        let [x, y, z, w] = Mat4::from(list.view.inverse()).to_cols_array_2d();
        let optics = [
            list.projection.x_axis.x.recip(),
            list.projection.y_axis.y.recip(),
            list.near,
            list.far,
        ];
        let light = SUN.normalize().extend(flight.seconds as f32).to_array();
        let mode = [
            GM,
            f32::from(flight.velocity),
            PER_PAGE as f32,
            frame_height() as f32,
        ];
        manager.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&[x, y, z, w, optics, light, mode]),
        );
        self.hud.begin(WIDTH, HEIGHT);
        let o = &mut self.overlay;
        if flight.hud {
            overlay(
                &mut self.hud,
                o,
                Readout {
                    flight,
                    list,
                    manager,
                    frames: &self.frames,
                    debris: [self.debris.drawn, self.debris.classified],
                },
            )?;
        }
        o.actions.end_frame();
        o.slots.iter_mut().for_each(String::clear);
        Ok(())
    }

    pub fn draw(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        manager: &ResidencyManager,
    ) {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("orbital survey"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let size = target.texture().size();
        let (w, h) = (size.width as f32, size.height as f32);
        let scale = (w / frame_width() as f32).min(h / frame_height() as f32);
        let (vw, vh) = (
            (frame_width() as f32 * scale).min(w),
            (frame_height() as f32 * scale).min(h),
        );
        pass.set_viewport((w - vw) * 0.5, (h - vh) * 0.5, vw, vh, 0., 1.);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
        if !self.hud.glyphs.is_empty() {
            self.hud
                .draw_without_depth(&manager.device, &manager.queue, &mut pass);
        }
    }
}

/// Fixed-width DIM caption followed by an INK reading.
pub fn line<'a, M>(caption: &'a str, reading: &'a str, k: f32) -> [Element<'a, M>; 2] {
    [
        chrome::label(caption, k).width(48. * k),
        chrome::value(reading, k),
    ]
}

/// Borrowed survey state the overlay reads each frame.
pub struct Readout<'a> {
    pub flight: &'a Flight,
    pub list: &'a RenderList,
    pub manager: &'a ResidencyManager,
    pub frames: &'a FrameTimes<60>,
    /// Debris instances drawn and classified on the GPU.
    pub debris: [u32; 2],
}

/// Lay out the four MFDs. Text stays at the font's native scale inside the
/// fixed HUD space; the window letterbox scales it with the frame.
pub fn overlay(hud: &mut Hud, o: &mut Overlay, r: Readout<'_>) -> std::fmt::Result {
    let Readout {
        flight,
        list,
        manager,
        frames,
        debris,
    } = r;
    let input = o.actions.ui_input(
        Pointer::Click,
        Pointer::Previous,
        Pointer::Next,
        Pointer::Accept,
    );
    let k = 1.;
    let px = 1.;
    let margin = 14.;
    let screen = [WIDTH as f32, HEIGHT as f32];
    let [
        mode,
        cam,
        rate,
        clock,
        zoom,
        fps,
        ms,
        mesh,
        lod,
        inst,
        tex,
        cpu,
        gpu,
    ] = &mut o.slots;
    let line = |caption, reading| line(caption, reading, k);

    // Survey MFD: what the camera is doing and how fast the rings turn.
    let manual = flight.manual.is_some();
    mode.push_str(if manual { "MANUAL" } else { "TOUR" });
    write!(cam, "{}", flight.camera + 1)?;
    write!(rate, "X{:.0}", flight.time_scale())?;
    let t = flight.seconds.max(0.) as u64;
    write!(clock, "{:03}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)?;
    write!(zoom, "{:.3}", flight.zoom)?;
    let [lo, hi] = ZOOM_RANGE;
    let range = segments::<Command, 16>(
        (flight.zoom / lo).ln() / (hi / lo).ln(),
        [168. * k, 4. * k],
        2. * k,
        chrome::INK,
        chrome::OFF,
    );
    let rows = [
        line("MODE", mode),
        line("CAM", cam),
        line("RATE", rate),
        line("T+", clock),
        line("ZOOM", zoom),
        line(
            "MAP",
            if flight.velocity {
                "VELOCITY"
            } else {
                "ALBEDO"
            },
        ),
    ];
    let [r0, r1, r2, r3, r4, r5] = &rows;
    let survey_header = [
        text("SATURN").scale(2. * k).color(chrome::LIT),
        chrome::label(if flight.paused { "HOLD" } else { "LIVE" }, k).color(if flight.paused {
            chrome::AMBER
        } else {
            chrome::DIM
        }),
    ];
    let survey = [
        row(&survey_header).gap(12. * k),
        chrome::label("RING SURVEY  A-B", k),
        chrome::divider(168. * k, px),
        row(r0),
        row(r1),
        row(r2),
        row(r3),
        row(r4),
        row(&range).gap(2. * k),
        row(r5),
    ];
    let survey = column(&survey)
        .gap(5. * k)
        .padding(9. * k)
        .background(chrome::GLASS);
    let at = anchor(survey.size, screen, Corner::TopLeft, margin);
    o.panels.show(hud, at, UiInput::default(), survey);
    chrome::bevel(hud, bounds(at, survey.size), px);

    // Telemetry MFD: frame pacing and what the GPU actually drew.
    let timing = frames.summary();
    if timing.samples == 0 {
        fps.push_str("  --");
        ms.push_str("--.-- MS");
    } else {
        write!(fps, "{:>4.0}", timing.fps)?;
        write!(ms, "{:>5.2} MS  P95 {:>5.2}", timing.mean_ms, timing.p95_ms)?;
    }
    let view = list.stats;
    write!(
        mesh,
        "{:>6}/{}",
        view.considered - view.culled,
        view.considered
    )?;
    write!(lod, "{:>6}", view.simplified)?;
    let [drawn, classified] = debris;
    write!(inst, "{drawn:>6}/{classified}")?;
    let cells = spark::<Command, 60>(
        frames,
        Spark {
            size: [240. * k, 26. * k],
            ceiling: 33.3,
            alarm: 16.7,
            color: chrome::INK,
            hot: chrome::AMBER,
            track: chrome::WELL,
        },
    );
    let graph = bars(&cells);
    let rows = [line("MESH", mesh), line("LOD", lod), line("INST", inst)];
    let [r0, r1, r2] = &rows;
    let telemetry_header = [
        chrome::label("FPS", k),
        text(fps).scale(3. * k).color(chrome::LIT),
        chrome::value(ms, k),
    ];
    let telemetry = [
        row(&telemetry_header).gap(8. * k),
        row(&graph).gap(0.),
        row(r0),
        row(r1),
        row(r2),
    ];
    let telemetry = column(&telemetry)
        .gap(6. * k)
        .padding(9. * k)
        .background(chrome::GLASS);
    let at = anchor(telemetry.size, screen, Corner::TopRight, margin);
    o.panels.show(hud, at, UiInput::default(), telemetry);
    chrome::bevel(hud, bounds(at, telemetry.size), px);

    // Streaming MFD: residency against each budget.
    let stats = manager.stats;
    let pages = &manager.pages;
    let fraction = |used: u64, cap: u64| used as f32 / cap.max(1) as f32;
    write!(tex, "{:>5}/{TEXTURES}", stats.resident)?;
    write!(
        cpu,
        "{:>5}/{} KIB",
        pages.stats.bytes / 1024,
        pages.budget / 1024
    )?;
    write!(
        gpu,
        "{:>5}/{} KIB",
        stats.texture_bytes / 1024,
        manager.budget.texture_bytes / 1024
    )?;
    let gauge =
        |value, on| segments::<Command, 20>(value, [168. * k, 4. * k], 2. * k, on, chrome::OFF);
    let gauges = [
        gauge(
            fraction(stats.resident as u64, TEXTURES as u64),
            chrome::INK,
        ),
        gauge(
            fraction(pages.stats.bytes as u64, pages.budget as u64),
            chrome::BLUE,
        ),
        gauge(
            fraction(stats.texture_bytes, manager.budget.texture_bytes),
            chrome::RED,
        ),
    ];
    let [g0, g1, g2] = &gauges;
    let rows = [line("TEX", tex), line("CPU", cpu), line("GPU", gpu)];
    let [r0, r1, r2] = &rows;
    let stream = [
        chrome::label("STREAM", k),
        chrome::divider(168. * k, px),
        row(r0),
        row(g0).gap(2. * k),
        row(r1),
        row(g1).gap(2. * k),
        row(r2),
        row(g2).gap(2. * k),
    ];
    let stream = column(&stream)
        .gap(5. * k)
        .padding(9. * k)
        .background(chrome::GLASS);
    let at = anchor(stream.size, screen, Corner::BottomRight, margin);
    o.panels.show(hud, at, UiInput::default(), stream);
    chrome::bevel(hud, bounds(at, stream.size), px);

    // Control dock: the same commands as Space, 1, 2, A, K and +/-.
    let tab = |label, command| button(label, command).scale(k).padding(5. * k);
    let [slow, fast] = RATE_RANGE;
    let dock = [
        tab(
            if flight.paused { "RESUME" } else { "PAUSE" },
            Command::Pause,
        ),
        space(4. * k, 1.),
        chrome::label("CAM", k).padding(5. * k),
        tab("1", Command::Camera(0)).disabled(flight.manual == Some(0)),
        tab("2", Command::Camera(1)).disabled(flight.manual == Some(1)),
        tab("TOUR", Command::Tour).disabled(!manual),
        space(4. * k, 1.),
        tab(
            if flight.velocity {
                "ALBEDO"
            } else {
                "VELOCITY"
            },
            Command::Velocity,
        ),
        space(4. * k, 1.),
        chrome::label("RATE", k).padding(5. * k),
        tab("-", Command::Slower).disabled(flight.rate <= slow),
        tab("+", Command::Faster).disabled(flight.rate >= fast),
        space(6. * k, 1.),
        chip("DRAG", k, chrome::INK, chrome::WELL).padding(5. * k),
        chrome::label("ORBIT", k).padding(5. * k),
        chip("WHEEL", k, chrome::INK, chrome::WELL).padding(5. * k),
        chrome::label("ZOOM", k).padding(5. * k),
        chip("H", k, chrome::INK, chrome::WELL).padding(5. * k),
        chrome::label("HUD", k).padding(5. * k),
    ];
    let dock = row(&dock)
        .gap(6. * k)
        .padding(6. * k)
        .background(chrome::GLASS);
    let at = anchor(dock.size, screen, Corner::BottomLeft, margin);
    o.command = o.dock.show(hud, at, input, dock).or(o.command);
    chrome::bevel(hud, bounds(at, dock.size), px);
    Ok(())
}
