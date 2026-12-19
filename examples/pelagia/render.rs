use super::tank::*;
use super::{
    asteroid::{Asteroid, DRIFT},
    cryosphere::Cryosphere,
};
use anyhow::{Context, Result};
use vela::{
    gpu::{
        self,
        effects::{Sprites, WaterPatch},
        wgpu as w,
    },
    hud::Hud,
    prelude::*,
    shader::{ShaderContract, compile_glsl_str},
};

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    pub patch: WaterPatch,
    pub cryosphere: Cryosphere,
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
        let mut patch =
            WaterPatch::new(&device, format, [N as u32; 2], DX).context("water capacity")?;
        patch.origin = ORIGIN;
        patch.grid = 0.37;
        patch.sides = true;
        let cryosphere = Cryosphere::new(&device, format, body)?;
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
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(640);
        Ok(Self {
            device,
            queue,
            patch,
            cryosphere,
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
    pub fn draw(&mut self, target: &w::TextureView, view: &RenderList, tank: &Tank) {
        let size = target.texture().size();
        if self.depth.texture().size() != size {
            self.depth = Self::depth(&self.device, [size.width, size.height]);
        }
        self.sprites.instances.clear();
        if tank.mode == DRIFT {
            self.cryosphere
                .upload(&self.queue, view, &tank.body, tank.time);
            let snow = &tank.body.fx.emitters[1];
            self.sprites.append(&snow.pool.live, snow.style);
        } else {
            for (y, row) in self
                .patch
                .cells
                .as_chunks_mut::<N>()
                .0
                .iter_mut()
                .enumerate()
            {
                let start = tank.ripples.index(0, y);
                for (x, cell) in row.iter_mut().enumerate() {
                    let i = start + x;
                    let dye = tank.flow.density(Vec2::new(x as f32, y as f32) * DX);
                    *cell = [tank.ripples.elevation[i], tank.ripples.velocity[i], dye, 0.];
                }
            }
            self.patch
                .upload(&self.queue, view, &tank.water, tank.time, true);
            for e in &tank.fx.emitters {
                self.sprites.append(&e.pool.live, e.style);
            }
        }
        self.sprites.upload(&self.queue, view);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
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
                        load: w::LoadOp::Clear(0.),
                        store: w::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
            if tank.mode == DRIFT {
                self.cryosphere.draw(&mut pass);
            } else {
                self.patch.draw(&mut pass);
            }
            self.sprites.draw(&mut pass);
            self.hud.draw(&self.device, &self.queue, &mut pass);
        }
        self.queue.submit([encoder.finish()]);
    }
}

pub fn telemetry(h: &mut Hud, tank: &Tank, [width, height]: [u32; 2], fps: Option<f32>) {
    let (w, b) = (width as f32, height as f32);
    let s = (w / 1500.).min(b / 850.).clamp(0.62, 2.5);
    let cyan = [84, 235, 232, 255];
    let muted = [138, 172, 203, 255];
    let white = [228, 246, 255, 255];
    let amber = [255, 190, 105, 255];
    let m = 36. * s;
    h.rect([m, m, 4. * s, 57. * s], cyan);
    h.text([m + 17. * s, m], 3.5 * s, white, "P E L A G I A");
    h.text(
        [m + 17. * s, m + 43. * s],
        1.5 * s,
        cyan,
        "HYDRODYNAMICS   /   01",
    );
    let x = w - m - 228. * s;
    h.text([x, m], 1.5 * s, muted, "AETHERLOOM  /  LIVE");
    h.text(
        [x, m + 26. * s],
        2. * s,
        white,
        &format!("{:05} TRACERS", tank.live()),
    );
    h.text(
        [x, m + 53. * s],
        1.5 * s,
        amber,
        &match fps {
            Some(fps) => format!("{:03} FPS   {:4.2} MS", fps.round() as u32, tank.sim_ms),
            None => format!("FIXED   {:4.2} MS", tank.sim_ms),
        },
    );
    if tank.mode == DRIFT {
        h.text(
            [m, b - m - 56. * s],
            1.65 * s,
            cyan,
            &format!(
                "HIT {:02}   MISS {:02}   LIQUID {:04}",
                tank.body.hits,
                tank.body.misses,
                tank.body.liquid.parcels.len()
            ),
        );
        h.text(
            [m, b - m - 15. * s],
            1.5 * s,
            white,
            "LMB  THROW WATER    RMB  ORBIT    SPACE  HOLD    H  HUD",
        );
        h.text([x, b - m - 56. * s], 1.65 * s, cyan, "04   /   ICE DRIFT");
        h.text([x, b - m - 15. * s], 1.5 * s, muted, "1 2 3   WAVE LAB");
        return;
    }
    h.text(
        [m, b - m - 80. * s],
        1.5 * s,
        muted,
        "WAVE BASIN   /   12 M",
    );
    h.text([m, b - m - 54. * s], 2.5 * s, cyan, MODES[tank.mode]);
    h.text(
        [m, b - m - 15. * s],
        1.5 * s,
        white,
        "1 2 3   WATER    4   DRIFT    J   JETS    SPACE   HOLD    H   HUD",
    );
    h.text([x, b - m - 15. * s], 1.5 * s, muted, "LMB   PULSE");
    h.text([x, b - m - 91. * s], 1.5 * s, cyan, "ELEVATION   /   X");
    for (i, v) in tank.ripples.elevation[tank.ripples.index(0, N / 2)..][..N]
        .iter()
        .step_by(2)
        .enumerate()
    {
        let len = (v * 520.).clamp(-24., 24.);
        h.rect(
            [
                x + i as f32 * 1.75 * s,
                b - m - (51. + len.max(0.)) * s,
                1.5 * s,
                (1. + len.abs()) * s,
            ],
            if len < 0. { muted } else { cyan },
        );
    }
}
