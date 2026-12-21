//! Far-only color pyramid. The base attachment doubles as the sharp image;
//! the two disjoint subresources cost another 5/16 of its storage.
use crate::gpu_targets::{HDR_FORMAT, ScreenTargets};
use wgpu as w;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/mip_blur.wgsl"));

pub struct MipPass {
    pub pipeline: w::ComputePipeline,
    pub group: w::BindGroup,
    /// Optional second reduction (mip 2 -> mips 3 & 4) when `hdr_texture` has 5 mip levels.
    pub group_coarse: Option<w::BindGroup>,
}

pub fn required_mip_levels(hdr_on: bool, s: &crate::LightingSettings, w: u32, h: u32) -> u32 {
    if !hdr_on || s.debug_view != crate::DebugView::Lit || w.min(h) < 4 {
        return 0;
    }
    let dist = !s.hdr.linear_output && s.hdr.mip_blur.is_some_and(|blur| blur.parameters()[1] > 0.);
    let lin = s.hdr.linear_output
        && (s.hdr.hdr_blur_mips || s.hdr.hdr_blur_mips_after_effects || s.hdr.mip_blur.is_some());
    if lin {
        if w.min(h) >= 16 { 5 } else { 3 }
    } else if dist {
        3
    } else {
        0
    }
}

impl MipPass {
    pub fn new(device: &w::Device, screen: &ScreenTargets) -> Self {
        let label = Some("vela-lighting far color mips");
        // SAFETY: build-time GLSL validation against mip_blur_contract. Each
        // invocation owns its output rectangle and reads only its source level.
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
        let (group, group_coarse) = Self::bind_levels(device, &pipeline, screen);
        Self {
            pipeline,
            group,
            group_coarse,
        }
    }

    pub fn rebind(&mut self, device: &w::Device, screen: &ScreenTargets) {
        let (group, group_coarse) = Self::bind_levels(device, &self.pipeline, screen);
        self.group = group;
        self.group_coarse = group_coarse;
    }

    pub fn bind_stage(
        device: &w::Device,
        pipeline: &w::ComputePipeline,
        screen: &ScreenTargets,
        src_mip: u32,
    ) -> w::BindGroup {
        let level = |base_mip_level| {
            screen.hdr_texture.create_view(&w::TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let src = if src_mip == 0 {
            screen.hdr_view.clone()
        } else {
            level(src_mip)
        };
        let l1 = level(src_mip + 1);
        let l2 = level(src_mip + 2);
        let views = [&src, &l1, &l2];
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

    pub fn bind_levels(
        device: &w::Device,
        pipeline: &w::ComputePipeline,
        screen: &ScreenTargets,
    ) -> (w::BindGroup, Option<w::BindGroup>) {
        let fine = Self::bind_stage(device, pipeline, screen, 0);
        let coarse = (screen.hdr_texture.mip_level_count() >= 5)
            .then(|| Self::bind_stage(device, pipeline, screen, 2));
        (fine, coarse)
    }

    pub fn bind(
        device: &w::Device,
        pipeline: &w::ComputePipeline,
        screen: &ScreenTargets,
    ) -> w::BindGroup {
        Self::bind_stage(device, pipeline, screen, 0)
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
        if let Some(coarse) = &self.group_coarse {
            pass.set_bind_group(0, coarse, &[]);
            pass.dispatch_workgroups(
                (screen.width / 16).max(1).div_ceil(8),
                (screen.height / 16).max(1).div_ceil(8),
                1,
            );
        }
    }
}

impl ScreenTargets {
    /// Both sides must fit a complete 4x4 footprint. A size or mode change
    /// invalidates views; ordinary frames reuse the texture and bind group.
    pub fn set_mip_scratch(&mut self, device: &w::Device) -> bool {
        self.set_mip_scratch_levels(device, 3)
    }

    /// Allocate `levels` (3 or 5) HDR blur-mip levels on `hdr_texture`.
    pub fn set_mip_scratch_levels(&mut self, device: &w::Device, levels: u32) -> bool {
        let levels = levels.clamp(3, 5);
        if self.hdr_texture.mip_level_count() == levels
            && self.hdr_texture.width() == self.width
            && self.hdr_texture.height() == self.height
        {
            return false;
        }
        self.hdr_texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting filtered scene"),
            size: w::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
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
        self.hdr_pyramid_view = self.hdr_texture.create_view(&Default::default());
        self.hdr_generation =
            crate::gpu_targets::NEXT_HDR_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }
}
