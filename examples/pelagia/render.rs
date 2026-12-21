use super::tank::*;
use super::{
    asteroid::{Asteroid, PARCELS},
    surface::Surface,
};
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::{self, effects::Sprites, liquid::LiquidPass, wgpu as w},
    hud::Hud,
    prelude::*,
    shader::{ShaderContract, compile_glsl_str},
};

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    pub liquid: LiquidPass,
    pub surface: Surface,
    pub sprites: Sprites,
    pub sky: w::RenderPipeline,
    pub depth: w::TextureView,
    pub hud: Hud,
}
impl Renderer {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        body: &Asteroid,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let surface = Surface::new(&device, format, body)?;
        let sprites = Sprites::new(&device, format, 39000).context("sprite capacity")?;
        let compiled = compile_glsl_str(
            include_str!("observatory.glsl"),
            &[],
            ShaderContract::new("observatory")
                .vertex_entry("sky")
                .fragment_entry("night"),
        )?;
        let module = compiled.create_shader_module(&device, Some("observatory"));
        let sky = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("observatory"),
            layout: None,
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("night"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: gpu::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            cache: None,
            multiview_mask: None,
        });
        let depth = Self::depth(&device, size);
        let mut liquid = LiquidPass::new(
            &device,
            format,
            depth.texture().size(),
            (PARCELS + super::cavity::BULK) as u32,
        )
        .context("liquid stream")?;
        liquid.shutter = 0.032;
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(640);
        Ok(Self {
            device,
            queue,
            surface,
            liquid,
            sprites,
            sky,
            depth,
            hud,
        })
    }
    pub fn depth(device: &w::Device, [width, height]: [u32; 2]) -> w::TextureView {
        device
            .create_texture(&w::TextureDescriptor {
                label: Some("pelagia depth"),
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format: gpu::DEPTH_FORMAT,
                usage: w::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default())
    }
    pub fn draw(&mut self, target: &w::TextureView, view: &RenderList, tank: &Tank) -> Result<()> {
        let size = target.texture().size();
        if self.depth.texture().size() != size {
            self.depth = Self::depth(&self.device, [size.width, size.height]);
        }
        let wet = tank.body.cavity.open() || !tank.body.liquid.parcels.is_empty();
        if wet {
            self.liquid.resize(&self.device, size);
            let spray = &tank.body.liquid;
            let bulk = &tank.body.cavity.water;
            ensure!(
                self.liquid.upload_layers(&self.queue, view, &[spray, bulk]),
                "liquid upload rejected: {} spray, {} bulk, parallel projection: {}",
                spray.parcels.len(),
                bulk.parcels.len(),
                view.parallel.is_some()
            );
        }
        self.sprites.instances.clear();
        self.surface
            .upload(&self.queue, view, &tank.body, tank.time);
        for e in &tank.body.fx.emitters {
            self.sprites.append(&e.pool.live, e.style);
        }
        tank.body.barrage.glow(&mut self.sprites);
        self.sprites.upload(&self.queue, view);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: if wet { &self.liquid.scene } else { target },
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::BLACK),
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Clear(0.),
                        store: if wet {
                            w::StoreOp::Store
                        } else {
                            w::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
            self.surface.draw(&mut pass);
            self.sprites.draw(&mut pass);
            if !wet {
                self.hud.draw(&self.device, &self.queue, &mut pass);
            }
        }
        if wet {
            self.liquid.accumulate(&mut encoder, &self.depth);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::BLACK),
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.liquid.draw(&mut pass);
            self.hud.draw(&self.device, &self.queue, &mut pass);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

pub fn telemetry(
    h: &mut Hud,
    tank: &Tank,
    view: &RenderList,
    [width, height]: [u32; 2],
    fps: Option<f32>,
) {
    let (w, b) = (width as f32, height as f32);
    let s = (w / 1450.).min(b / 810.).min(2.5);
    let unit = |v: f32| v * s;
    let m = unit(32.);
    let ink = [1, 3, 8, 207];
    let white = [223, 241, 255, 255];
    let muted = [110, 151, 192, 255];
    let aqua = [66, 206, 255, 255];
    let warm = [255, 144, 62, 255];
    let f = &tank.body.cavity;
    let (status, tint) = if tank.paused {
        ("PAUSED", warm)
    } else if f.open() {
        ("DISPERSING", warm)
    } else if !f.drives.is_empty() {
        ("PENETRATING", warm)
    } else if !tank.body.barrage.flight.is_empty() || tank.body.shots.iter().any(|shot| !shot.hit) {
        ("IN FLIGHT", aqua)
    } else if tank.body.shots.iter().any(|s| s.hit && s.age < 1.2) {
        ("SPLASH", aqua)
    } else {
        ("LIQUID WATER", aqua)
    };
    if !f.open() && f.drives.is_empty() && !tank.paused {
        let p = view.view_projection().project_point3(tank.body.mass.center);
        let (x, y) = ((1. + p.x) * w * 0.5, (1. - p.y) * b * 0.5);
        // An aiming reference in screen space, not a target lock.
        for (dx, dy) in [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)] {
            let u = x + dx * unit(18.);
            let v = y + dy * unit(18.);
            for (d, t) in [(3.5, [2, 9, 20, 157]), (1.5, [154, 227, 255, 224])] {
                h.rect(
                    [u - unit(4. + 4. * dx), v - unit(d / 2.), unit(8.), unit(d)],
                    t,
                );
                h.rect(
                    [u - unit(d / 2.), v - unit(4. + 4. * dy), unit(d), unit(8.)],
                    t,
                );
            }
        }
        h.rect([x - unit(28.), y + unit(27.), unit(56.), unit(17.)], ink);
        h.text([x - unit(20.), y + unit(31.)], 1.25 * s, aqua, "CORE");
    }
    h.rect([m, m, unit(242.), unit(76.)], ink);
    h.rect([m, m, unit(3.), unit(76.)], tint);
    h.text([m + unit(18.), m + unit(13.)], 3. * s, white, "PELAGIA");
    h.text([m + unit(19.), m + unit(49.)], 1.5 * s, tint, status);
    let x = w - m - unit(256.);
    h.rect([x, m, unit(256.), unit(106.)], ink);
    let x = x + unit(16.);
    let y = m + unit(14.);
    let parcels = f.water.parcels.len() + tank.body.liquid.parcels.len();
    let volume = tank.body.mass.volume
        + tank.body.liquid.parcels.len() as f32 * super::asteroid::SPACING.powi(3);
    h.text([x, y], 1.5 * s, muted, "WATER");
    use std::fmt::Write as _;
    let mut line = String::with_capacity(32);
    let _ = write!(line, "{volume:.1} M3");
    h.text([x + unit(115.), y], 1.5 * s, aqua, &line);
    h.rect([x, y + unit(24.), unit(224.), unit(1.5)], muted);
    line.clear();
    let _ = write!(line, "{parcels:04} PBF  {:05} FX", tank.live() - parcels);
    h.text([x, y + unit(40.)], 1.5 * s, white, &line);
    line.clear();
    match fps {
        Some(v) => {
            let _ = write!(line, "{v:3.0} FPS  {:4.2} MS", tank.sim_ms);
        }
        None => {
            let _ = write!(line, "FIXED  {:4.2} MS", tank.sim_ms);
        }
    }
    h.text([x, y + unit(68.)], 1.5 * s, muted, &line);
    let y = b - m - unit(48.);
    let mut x = (w - unit(1110.)) * 0.5;
    h.rect([x, y, unit(1110.), unit(48.)], ink);
    x += unit(18.);
    for (key, label, width) in [
        ("LMB", "WATER", 161.),
        ("B", "SALVO", 132.),
        ("RMB", "ORBIT", 155.),
        ("WHEEL", "ZOOM", 170.),
        ("SPACE", if tank.paused { "PLAY" } else { "PAUSE" }, 194.),
        ("R", "RESET", 140.),
        ("H", "HUD", 110.),
    ] {
        let key_w = unit(16. + 12. * key.len() as f32);
        let tint = if key == "B" || (key == "R" && f.open()) {
            warm
        } else {
            aqua
        };
        h.rect([x, y + unit(11.), key_w, unit(26.)], [9, 22, 39, 245]);
        h.text([x + unit(8.), y + unit(18.)], 1.5 * s, tint, key);
        h.text(
            [x + key_w + unit(10.), y + unit(18.)],
            1.5 * s,
            white,
            label,
        );
        x += unit(width);
    }
}
