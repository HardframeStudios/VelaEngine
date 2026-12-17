use super::{
    TEXTURES,
    catalog::PER_PAGE,
    debris::Debris,
    frame_height, frame_width,
    orbits::{Flight, GM, SUN},
};
use anyhow::Result;
use std::fmt::Write;
use vela::{
    asset::residency::ResidencyManager,
    diagnostics::FrameTimes,
    gpu::wgpu as w,
    hud::Hud,
    prelude::*,
    shader::{self, StageMask},
};

pub struct Observatory {
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
    pub uniform: w::Buffer,
    pub debris: Debris,
    pub hud: Hud,
    pub frames: FrameTimes<60>,
    pub text: String,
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
        hud.glyphs.reserve(160);
        Ok(Self {
            pipeline,
            group,
            debris: Debris::new(device, format, depth, &uniform, pipe, stream)?,
            uniform,
            hud,
            frames: FrameTimes::default(),
            text: String::with_capacity(192),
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
        let hud = &mut self.hud;
        hud.begin(frame_width(), frame_height());
        if !flight.hud {
            return Ok(());
        }
        let text = &mut self.text;
        text.clear();
        let timing = self.frames.summary();
        if timing.samples == 0 {
            text.push_str("FPS --     FRAME -- MS");
        } else {
            write!(
                text,
                "FPS {:>4.0}   FRAME {:>5.2} MS",
                timing.fps, timing.mean_ms
            )?;
        }
        let view = list.stats;
        let pages = &manager.pages;
        let stats = manager.stats;
        write!(
            text,
            "\nMESH VIS {:>5}/{}\nLOW LOD  {:>5}\nGPU INST {:>6}/{}\nRESIDENT {:>5}/{TEXTURES} TEX\nCPU PAGE {:>5}/{} KiB\nGPU TEX  {:>5}/{} KiB",
            view.considered - view.culled,
            view.considered,
            view.simplified,
            self.debris.drawn,
            self.debris.classified,
            stats.resident,
            pages.stats.bytes / 1024,
            pages.budget / 1024,
            stats.texture_bytes / 1024,
            manager.budget.texture_bytes / 1024,
        )?;
        let columns = text.lines().map(str::len).max().unwrap_or_default();
        hud.rect([16., 16., 24. + columns as f32 * 12., 132.], [1, 3, 6, 215]);
        hud.text([28., 27.], 1.5, [220, 239, 255, 255], text);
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
