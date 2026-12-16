use super::{
    COUNT, HEIGHT, WIDTH,
    orbits::{Flight, GM, SUN},
};
use anyhow::Result;
use std::{f32::consts::TAU, fmt::Write};
use vela::{
    asset::residency::ResidencyManager,
    gpu::wgpu as w,
    hud::Hud,
    prelude::*,
    shader::{self, StageMask},
};

pub struct Observatory {
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
    pub uniform: w::Buffer,
    pub hud: Hud,
    pub text: String,
}

impl Observatory {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        depth: &w::TextureView,
        ice: &w::TextureView,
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
            label: Some("Saturn and optically thin ring plane"),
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
        hud.glyphs.reserve(600);
        Ok(Self {
            pipeline,
            group,
            uniform,
            hud,
            text: String::with_capacity(96),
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
        let mode = [GM, f32::from(flight.velocity), f32::from(flight.hud), 0.];
        manager.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&[x, y, z, w, optics, light, mode]),
        );
        let hud = &mut self.hud;
        hud.begin(WIDTH, HEIGHT);
        if !flight.hud {
            return Ok(());
        }
        let white = [228, 240, 255, 255];
        let cyan = [55, 209, 239, 255];
        let gold = [255, 155, 56, 255];
        let gray = [115, 151, 178, 255];
        let bg = [1, 3, 6, 223];
        // Mission insignia, a tilted orbit and its primary.
        for i in 0..96 {
            let (s, c) = (i as f32 * TAU / 96.).sin_cos();
            hud.rect([72. + 32. * c, 64. + 9. * s - 11. * c, 2., 2.], gold);
            hud.rect([72. + 19. * c, 64. + 19. * s, 2., 2.], white);
        }
        hud.text([122., 42.], 3., white, "SATURN");
        hud.text([123., 77.], 1.5, cyan, "VELA / RING SURVEY");
        let name = ["01   ORBITAL SURVEY", "02   RING SKIMMER"][flight.camera];
        hud.text([1256., 45.], 2., white, name);
        let text = &mut self.text;
        text.clear();
        let seconds = flight.seconds as u64;
        write!(
            text,
            "T+ {:02}:{:02}:{:02}  ",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )?;
        if flight.paused {
            text.push_str("PAUSED");
        } else {
            write!(text, "{:>4} X", flight.rate)?;
        }
        hud.text([1256., 75.], 2., gold, text);
        // Circular test orbit at the probe's cylindrical radius. Not the
        // velocity of the art-directed camera itself.
        let r = list.eye.x.hypot(list.eye.z);
        let speed = (GM / r).sqrt();
        hud.rect([44., 760., 466., 98.], bg);
        hud.rect([44., 760., 3., 98.], gold);
        hud.text([65., 777.], 1.5, gold, "KEPLER  /  CIRCULAR REFERENCE");
        text.clear();
        write!(
            text,
            "{:>6.2} KM/S   {:>5.2} H",
            speed * 1000.,
            TAU * r / speed / 3600.
        )?;
        hud.text([64., 802.], 2., white, text);
        text.clear();
        write!(text, "R = {:.0} KM  /  V = SQRT(GM/R)", r * 1000.)?;
        hud.text([65., 832.], 1.5, gray, text);
        hud.rect([1090., 760., 466., 98.], bg);
        hud.rect([1553., 760., 3., 98.], cyan);
        let stats = manager.stats;
        text.clear();
        write!(
            text,
            "{COUNT} ICE / {:4} IN VIEW / {:4} GPU",
            list.visible.len(),
            stats.resident
        )?;
        hud.text([1110., 777.], 1.5, white, text);
        let pages = &manager.pages;
        for (y, key, used, max) in [
            (804., "CPU", pages.stats.bytes as u64, pages.budget as u64),
            (
                830.,
                "GPU",
                stats.texture_bytes,
                manager.budget.texture_bytes,
            ),
        ] {
            text.clear();
            write!(text, "{key} {:>4}/{:>4} KIB", used / 1024, max / 1024)?;
            hud.text([1110., y], 1.5, gray, text);
            hud.rect([1328., y + 2., 204., 7.], [9, 21, 28, 255]);
            hud.rect(
                [1328., y + 2., 204. * used as f32 / max.max(1) as f32, 7.],
                cyan,
            );
        }
        if flight.velocity {
            hud.rect([570., 760., 460., 98.], bg);
            hud.text([591., 777.], 1.5, white, "ORBITAL SPEED   /   KM/S");
            // Same three linear RGB stops as velocityMap in saturn.glsl.
            for i in 0..104 {
                let t = i as f32 / 103.;
                let rgb = Vec3::new(9., 38., 242.)
                    .lerp(Vec3::new(4., 242., 214.), (2. * t).min(1.))
                    .lerp(Vec3::new(255., 66., 10.), (2. * t - 1.).max(0.));
                hud.rect(
                    [592. + 4. * i as f32, 804., 4., 10.],
                    [rgb.x as u8, rgb.y as u8, rgb.z as u8, 255],
                );
            }
            hud.text(
                [592., 830.],
                1.5,
                gray,
                "16.5           18.5           20.5",
            );
        } else {
            hud.rect([597., 796., 406., 62.], bg);
            hud.text([616., 809.], 1.5, white, "K  VELOCITY MAP    1/2  CAMERA");
            hud.text([616., 833.], 1.5, gray, "ICE SIZE AND THICKNESS ENLARGED");
        }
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
        let scale = (w / WIDTH as f32).min(h / HEIGHT as f32);
        let (vw, vh) = (
            (WIDTH as f32 * scale).min(w),
            (HEIGHT as f32 * scale).min(h),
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
