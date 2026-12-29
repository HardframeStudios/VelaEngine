//! Single-pass `Rg32Uint` Visibility Buffer resolve pipeline with fused ACES tonemapping.

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_layouts::INSTANCE_STRIDE,
    gpu_timers::SLOT_LIGHTING,
};
use glam::Vec3;
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

/// Exact CPU match of `common.glsl::tonemap` for zero-cost `LoadOp::Clear` sky background.
#[inline]
pub fn tonemap_aces_cpu(radiance: Vec3) -> Vec3 {
    let c = radiance.max(Vec3::ZERO);
    (c * (c * 2.51 + Vec3::splat(0.03))) / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14))
}

/// Bind group layout (`@group(2)`) for `vis_resolve_fs` in `forward_lit.glsl`.
pub fn create_vis_resolve_bgl(device: &w::Device) -> w::BindGroupLayout {
    crate::passes::vis_resolve_contract().create_bind_group_layout(
        device,
        2,
        Some("vela-lighting vis resolve bgl"),
    )
}

/// Bind group binding the `Rg32Uint` visibility buffer and `Depth32Float` depth buffer.
pub fn build_vis_resolve_bg(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    screen: &crate::gpu_targets::ScreenTargets,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting vis resolve bg"),
        layout,
        entries: &[
            #[cfg(feature = "materials")]
            w::BindGroupEntry {
                binding: 12,
                resource: w::BindingResource::TextureView(&screen.surface_view),
            },
            w::BindGroupEntry {
                binding: 10,
                resource: w::BindingResource::TextureView(&screen.vis_view),
            },
            w::BindGroupEntry {
                binding: 11,
                resource: w::BindingResource::TextureView(&screen.depth_view),
            },
        ],
    })
}

/// Create the fullscreen single-pass Visibility Buffer resolve + fused ACES tonemap pipeline.
pub fn create_vis_resolve_pipeline(
    device: &w::Device,
    lit_bgl: &w::BindGroupLayout,
    instances_bgl: &w::BindGroupLayout,
    vis_bgl: &w::BindGroupLayout,
    shader: &w::ShaderModule,
    surface_format: w::TextureFormat,
) -> w::RenderPipeline {
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela-lighting vis resolve pl"),
        bind_group_layouts: &[Some(lit_bgl), Some(instances_bgl), Some(vis_bgl)],
        immediate_size: 0,
    });
    create_resolve_pipeline(device, &layout, shader, surface_format)
}

/// [`create_vis_resolve_pipeline`] with a finished layout.
pub fn create_resolve_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    surface_format: w::TextureFormat,
) -> w::RenderPipeline {
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting vis resolve"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("vis_resolve_vs"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("vis_resolve_fs"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            targets: &[Some(surface_format.into())],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Visibility buffer resolve resources owned by [`LitRenderer`].
pub struct VisResolveState {
    pub bgl: w::BindGroupLayout,
    pub bg: w::BindGroup,
    pub pipeline: LazyRender,
    pub shader: w::ShaderModule,
    /// Writes the HDR intermediate instead of the target. No thread builds it ahead.
    pub filtered_pipeline: LazyRender,
    #[cfg(feature = "mip-blur")]
    pub mips: Option<crate::gpu_mip_blur::MipPass>,
    #[cfg(feature = "mip-blur")]
    pub mip_pipelines: crate::gpu_mip_blur::MipPipelines,
    #[cfg(feature = "mip-blur")]
    pub defer_mips: bool,
    /// When `true`, mip generation is strictly manual (`HdrBlurMips::Manual`).
    #[cfg(feature = "mip-blur")]
    pub manual_mips: bool,
    /// Tracks whether `encode_hdr_blur_mips*` already ran this frame so trailing post-effects
    /// mip generation skips duplicate compute dispatches.
    #[cfg(feature = "mip-blur")]
    pub mips_encoded: std::cell::Cell<bool>,
    /// Use raw linear-HDR reduction (`mip_blur_linear_cs`, bypassing alpha premultiplication).
    #[cfg(feature = "mip-blur")]
    pub linear_mips: bool,
    pub edge_aa: bool,
    pub linear_output: bool,
    pub dummy_instances: w::Buffer,
    pub dummy_instances_bg: w::BindGroup,
    pub last_exposure: f32,
}

impl VisResolveState {
    /// Whether this frame goes through the HDR intermediate, as far as its settings say.
    pub fn needs_intermediate(&self) -> bool {
        #[cfg(feature = "mip-blur")]
        let blurred = self.mips.is_some();
        #[cfg(not(feature = "mip-blur"))]
        let blurred = false;
        self.linear_output || self.edge_aa || blurred
    }

    /// The resolve into the HDR intermediate, or straight into the target.
    pub fn resolve_into(&self, intermediate: bool) -> &LazyRender {
        if intermediate {
            &self.filtered_pipeline
        } else {
            &self.pipeline
        }
    }

    pub fn new(
        device: &w::Device,
        lit_bgl: &w::BindGroupLayout,
        instances_bgl: &w::BindGroupLayout,
        lit_mod: &w::ShaderModule,
        surface_format: w::TextureFormat,
        screen: &crate::gpu_targets::ScreenTargets,
    ) -> Self {
        let bgl = create_vis_resolve_bgl(device);
        let resolve = |format| {
            let (lit_bgl, instances_bgl) = (lit_bgl.clone(), instances_bgl.clone());
            let (bgl, module) = (bgl.clone(), lit_mod.clone());
            LazyPipeline::slow(device, move |device| {
                create_vis_resolve_pipeline(device, &lit_bgl, &instances_bgl, &bgl, &module, format)
            })
        };
        let pipeline = resolve(surface_format);
        let filtered_pipeline = resolve(crate::gpu_targets::HDR_FORMAT);
        let bg = build_vis_resolve_bg(device, &bgl, screen);
        let dummy_instances = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting vis dummy instances"),
            size: INSTANCE_STRIDE,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_instances_bg = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting vis dummy instances bg"),
            layout: instances_bgl,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: dummy_instances.as_entire_binding(),
            }],
        });
        Self {
            bgl,
            bg,
            pipeline,
            shader: lit_mod.clone(),
            filtered_pipeline,
            #[cfg(feature = "mip-blur")]
            mips: None,
            #[cfg(feature = "mip-blur")]
            mip_pipelines: crate::gpu_mip_blur::MipPipelines::new(device),
            #[cfg(feature = "mip-blur")]
            defer_mips: false,
            #[cfg(feature = "mip-blur")]
            manual_mips: false,
            #[cfg(feature = "mip-blur")]
            mips_encoded: std::cell::Cell::new(false),
            #[cfg(feature = "mip-blur")]
            linear_mips: false,
            edge_aa: false,
            linear_output: false,
            dummy_instances,
            dummy_instances_bg,
            last_exposure: 1.0,
        }
    }

    pub fn rebuild_bg(&mut self, device: &w::Device, screen: &crate::gpu_targets::ScreenTargets) {
        self.bg = build_vis_resolve_bg(device, &self.bgl, screen);
    }
}

impl LitRenderer {
    /// Resolve directly to the target unless edge filtering or a linear HDR
    /// consumer needs the intermediate. Both share one float pipeline.
    #[cfg(feature = "hdr")]
    pub fn encode_vis_resolve(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        self.encode_vis_resolve_into(encoder, Some(target), stream, clear);
    }

    #[cfg(feature = "hdr")]
    pub fn encode_vis_resolve_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        #[cfg(feature = "mip-blur")]
        let blur = self.vis_resolve.mips.is_some();
        #[cfg(not(feature = "mip-blur"))]
        let blur = false;
        let distance_blur = blur && !self.vis_resolve.linear_output;
        let filter = (self.vis_resolve.edge_aa || distance_blur) && target.is_some();
        let (output, pipeline) = match target {
            Some(target) if !filter && !self.vis_resolve.linear_output => {
                (target, &self.vis_resolve.pipeline)
            }
            _ => (&self.screen.hdr_view, &self.vis_resolve.filtered_pipeline),
        };
        #[cfg(feature = "baked-light")]
        let baked = self.baked.get().and_then(|b| Some((b, b.resolve()?)));
        #[cfg(feature = "baked-light")]
        let pipeline = match baked {
            Some((baked, _)) if std::ptr::eq(pipeline, &self.vis_resolve.pipeline) => {
                &baked.resolve_pipeline
            }
            Some((baked, _)) => &baked.filtered_pipeline,
            None => pipeline,
        };
        #[cfg(feature = "surface-shader")]
        if let Some(surface) = &mut self.surface {
            surface.bind(&self.device, &self.screen);
        }
        #[cfg(feature = "surface-shader")]
        let surface = self.surface.as_ref();
        #[cfg(feature = "surface-shader")]
        let pipeline = surface.map_or(pipeline, |surface| {
            #[cfg(feature = "baked-light")]
            let baked = baked.is_some();
            #[cfg(not(feature = "baked-light"))]
            let baked = false;
            surface.pipeline(std::ptr::eq(output, &self.screen.hdr_view), baked)
        });
        let tc = if self.vis_resolve.linear_output {
            clear.min(Vec3::splat(65504.))
        } else {
            tonemap_aces_cpu(clear * self.vis_resolve.last_exposure)
        };
        let clear_color = w::Color {
            r: tc.x as f64,
            g: tc.y as f64,
            b: tc.z as f64,
            a: if distance_blur { 0.0 } else { 1.0 },
        };
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_LIGHTING));
        let inst_bg = stream
            .buffers
            .map_or(&self.vis_resolve.dummy_instances_bg, |b| {
                #[cfg(feature = "materials")]
                {
                    b.resolve_instances
                }
                #[cfg(not(feature = "materials"))]
                {
                    b.instances
                }
            });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting vis resolve"),
            timestamp_writes: ts,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(clear_color),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        #[cfg(all(feature = "vertex-colors", not(feature = "materials")))]
        let pipeline =
            if let Some(tint) = self.active_colors().and_then(|colors| colors.tint.as_ref()) {
                pass.set_bind_group(3, &tint.group, &[]);
                if std::ptr::eq(output, &self.screen.hdr_view) {
                    &tint.filtered
                } else {
                    &tint.direct
                }
            } else {
                pipeline
            };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.lit_bg, &[]);
        pass.set_bind_group(1, inst_bg, &[]);
        let screen = &self.vis_resolve.bg;
        #[cfg(feature = "surface-shader")]
        let screen = surface.map_or(screen, |s| s.group.as_ref().map_or(screen, |(_, g)| g));
        pass.set_bind_group(2, screen, &[]);
        #[cfg(feature = "baked-light")]
        if let Some((_, group)) = baked {
            pass.set_bind_group(3, group, &[]);
        }
        pass.draw(0..3, 0..1);
        drop(pass);
        #[cfg(feature = "mip-blur")]
        {
            self.vis_resolve.mips_encoded.set(false);
            if !self.vis_resolve.defer_mips
                && !self.vis_resolve.manual_mips
                && let Some(mips) = &self.vis_resolve.mips
            {
                let ts = self
                    .timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(crate::gpu_timers::SLOT_MIP_BLUR));
                mips.encode_mode(encoder, &self.screen, ts, self.vis_resolve.linear_mips);
                self.vis_resolve.mips_encoded.set(true);
            }
        }
        if filter && let Some(target) = target {
            self.encode_tonemap(encoder, target);
        }
    }

    /// Generate/refresh the HDR blur-mip pyramid (`ScreenViews::hdr_pyramid_view` & `hdr_blur_view`)
    /// with GPU timing. Marks the frame's mips encoded so trailing deferred dispatch is skipped.
    #[cfg(all(feature = "hdr", feature = "mip-blur"))]
    pub fn encode_hdr_blur_mips(&mut self, encoder: &mut w::CommandEncoder) {
        if let Some(mips) = &self.vis_resolve.mips {
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(crate::gpu_timers::SLOT_MIP_BLUR));
            mips.encode_mode(encoder, &self.screen, ts, self.vis_resolve.linear_mips);
            self.vis_resolve.mips_encoded.set(true);
        }
    }

    /// Generate/refresh the HDR blur-mip pyramid from an immutable renderer reference
    /// (e.g. mid-`effects` between custom linear-HDR passes). Marks the frame's mips encoded
    /// so trailing post-effects generation skips duplicate compute dispatches.
    #[cfg(all(feature = "hdr", feature = "mip-blur"))]
    pub fn encode_hdr_blur_mips_untimed(&self, encoder: &mut w::CommandEncoder) {
        if let Some(mips) = &self.vis_resolve.mips {
            mips.encode_mode(encoder, &self.screen, None, self.vis_resolve.linear_mips);
            self.vis_resolve.mips_encoded.set(true);
        }
    }
}
