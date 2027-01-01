//! Garden's optional spatial resolve. Keep the HUD, picking and the surface at
//! display resolution; only the lighting path (including LOD and SCI) scales.
use anyhow::Result;
use std::num::NonZeroU32;
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, gpu_layouts::create_resolve_pipeline, gpu_timers::SLOT_POST},
    vela_shader::{ShaderContract, StageMask, compile_glsl_str},
};

#[derive(Clone, Copy, Debug, Default)]
pub enum RenderHeight {
    #[default]
    Native,
    Auto,
    Limit(NonZeroU32),
}

pub struct Resolution {
    pub limit: u32,
    pub budget: Option<super::budget::Budget>,
    pub enabled: bool,
    pub resolve: Option<Resolve>,
}

impl Resolution {
    pub fn new(height: RenderHeight) -> Self {
        Self {
            limit: match height {
                RenderHeight::Limit(limit) => limit.get(),
                _ => super::HEIGHT,
            },
            budget: matches!(height, RenderHeight::Auto).then(super::budget::Budget::default),
            enabled: !matches!(height, RenderHeight::Native),
            resolve: None,
        }
    }

    pub fn extent(&self, [width, height]: [u32; 2]) -> [u32; 2] {
        if self.enabled
            && let Some(budget) = &self.budget
        {
            return budget.extent([width, height]);
        }
        if !self.enabled || height <= self.limit {
            return [width, height];
        }
        let scaled = u64::from(width) * u64::from(self.limit) + u64::from(height / 2);
        [(scaled / u64::from(height)).max(1) as u32, self.limit]
    }

    pub fn prepare(
        &mut self,
        device: &w::Device,
        format: w::TextureFormat,
        display: [u32; 2],
        scene: [u32; 2],
    ) -> Result<Option<&Resolve>> {
        if scene == display {
            return Ok(None);
        }
        if let Some(resolve) = &mut self.resolve {
            let texture = resolve.color.texture();
            if [texture.width(), texture.height()] != scene {
                (resolve.color, resolve.group) =
                    Resolve::frame(device, &resolve.pipeline, format, scene);
            }
        } else {
            self.resolve = Some(Resolve::new(device, format, scene)?);
        }
        Ok(self.resolve.as_ref())
    }
}

pub struct Resolve {
    pub pipeline: w::RenderPipeline,
    pub color: w::TextureView,
    pub group: w::BindGroup,
}

impl Resolve {
    pub fn new(device: &w::Device, format: w::TextureFormat, size: [u32; 2]) -> Result<Self> {
        let shader = compile_glsl_str(
            include_str!("resolution.glsl"),
            &[],
            ShaderContract::new("Garden spatial resolve")
                .texture_2d(0, 0, "scene_rgb", StageMask::FRAGMENT, true)
                .sampler(0, 1, "scene_sampler", StageMask::FRAGMENT)
                .vertex_entry("resolve_vs")
                .fragment_entry("resolve_fs"),
        )?;
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("Garden spatial resolve"),
            bind_group_layouts: &[Some(
                &shader.contract.create_bind_group_layout(device, 0, None),
            )],
            immediate_size: 0,
        });
        let pipeline = create_resolve_pipeline(
            device,
            &layout,
            &shader.create_shader_module(device, None),
            format,
        );
        let (color, group) = Self::frame(device, &pipeline, format, size);
        Ok(Self {
            pipeline,
            color,
            group,
        })
    }

    pub fn frame(
        device: &w::Device,
        pipeline: &w::RenderPipeline,
        format: w::TextureFormat,
        [width, height]: [u32; 2],
    ) -> (w::TextureView, w::BindGroup) {
        let color = device
            .create_texture(&w::TextureDescriptor {
                label: Some("Garden scaled scene"),
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Garden spatial resolve"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&color),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&sampler),
                },
            ],
        });
        (color, group)
    }

    pub fn draw(
        &self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        lighting: &mut LightingPipeline,
    ) {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Garden spatial resolve"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            timestamp_writes: lighting
                .renderer
                .timers
                .as_mut()
                .and_then(|t| t.render_writes(SLOT_POST)),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
