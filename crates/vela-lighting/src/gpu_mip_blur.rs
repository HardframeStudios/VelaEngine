//! Far-only color pyramid. The base attachment doubles as the sharp image;
//! the two disjoint subresources cost another 5/16 of its storage.
use crate::gpu_targets::{HDR_FORMAT, ScreenTargets};
use wgpu as w;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/mip_blur.wgsl"));

pub struct MipPass {
    pub pipeline: w::ComputePipeline,
    pub group: w::BindGroup,
}

impl MipPass {
    pub fn new(device: &w::Device, screen: &ScreenTargets) -> Self {
        let label = Some("vela-lighting far color mips");
        // SAFETY: build-time GLSL validation against mip_blur_contract. Each
        // invocation owns its output rectangle and reads only level zero.
        let module =
            unsafe { crate::gpu_layouts::create_trusted_shader_module(device, label, SHADER) };
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("mip_blur_cs"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            cache: vela_shader::pipeline_cache!(device),
        });
        let group = Self::bind(device, &pipeline, screen);
        Self { pipeline, group }
    }

    pub fn bind(
        device: &w::Device,
        pipeline: &w::ComputePipeline,
        screen: &ScreenTargets,
    ) -> w::BindGroup {
        let level = |base_mip_level| {
            screen.hdr_texture.create_view(&w::TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let views = [&screen.hdr_view, &level(1), &level(2)];
        let entries: [_; 3] = std::array::from_fn(|i| w::BindGroupEntry {
            binding: i as u32,
            resource: w::BindingResource::TextureView(views[i]),
        });
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting far color levels"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub fn encode(
        &self,
        encoder: &mut w::CommandEncoder,
        screen: &ScreenTargets,
        timestamp_writes: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting far color mips"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(
            (screen.width / 4).div_ceil(8),
            (screen.height / 4).div_ceil(8),
            1,
        );
    }
}

impl ScreenTargets {
    /// Both sides must fit a complete 4x4 footprint. A size or mode change
    /// invalidates views; ordinary frames reuse the texture and bind group.
    pub fn set_mip_scratch(&mut self, device: &w::Device) -> bool {
        if self.hdr_texture.mip_level_count() == 3 {
            return false;
        }
        self.hdr_texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting filtered scene"),
            size: w::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 3,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: w::TextureUsages::RENDER_ATTACHMENT
                | w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::STORAGE_BINDING
                | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.hdr_view = self.hdr_texture.create_view(&w::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        self.hdr_generation =
            crate::gpu_targets::NEXT_HDR_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }
}
