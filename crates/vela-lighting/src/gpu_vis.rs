//! Single-pass `Rg32Uint` Visibility Buffer resolve pipeline with fused ACES tonemapping.

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_layouts::INSTANCE_STRIDE,
    gpu_timers::SLOT_LIGHTING,
};
use glam::Vec3;
use wgpu as w;

/// Exact CPU match of `common.glsl::tonemap` for zero-cost `LoadOp::Clear` sky background.
#[inline]
pub fn tonemap_aces_cpu(radiance: Vec3) -> Vec3 {
    let c = radiance.max(Vec3::ZERO);
    (c * (c * 2.51 + Vec3::splat(0.03))) / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14))
}

/// Bind group layout (`@group(2)`) for `vis_resolve_fs` in `forward_lit.glsl`.
pub fn create_vis_resolve_bgl(device: &w::Device) -> w::BindGroupLayout {
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting vis resolve bgl"),
        entries: &[
            w::BindGroupLayoutEntry {
                binding: 10,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Uint,
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            #[cfg(feature = "materials")]
            w::BindGroupLayoutEntry {
                binding: 12,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Uint,
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 11,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Float { filterable: false },
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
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

/// What one resolve pipeline is specialised for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolveKey {
    pub format: w::TextureFormat,
    pub debug_view: u32,
    pub stages: u32,
    pub volume_stages: u32,
}

/// Create the fullscreen single-pass Visibility Buffer resolve + fused ACES tonemap pipeline.
pub fn create_vis_resolve_pipeline(
    device: &w::Device,
    lit_bgl: &w::BindGroupLayout,
    instances_bgl: &w::BindGroupLayout,
    vis_bgl: &w::BindGroupLayout,
    shader: &w::ShaderModule,
    key: ResolveKey,
) -> w::RenderPipeline {
    let constants = [
        ("0", f64::from(key.debug_view)),
        ("1", f64::from(key.stages)),
        ("2", f64::from(key.volume_stages)),
    ];
    let compilation_options = w::PipelineCompilationOptions {
        constants: &constants,
        ..crate::gpu_layouts::FAST_PIPELINE_OPTIONS
    };
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela-lighting vis resolve pl"),
        bind_group_layouts: &[Some(lit_bgl), Some(instances_bgl), Some(vis_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting vis resolve"),
        layout: Some(&layout),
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
            compilation_options,
            targets: &[Some(key.format.into())],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Visibility buffer resolve resources owned by [`LitRenderer`].
pub struct VisResolveState {
    pub bgl: w::BindGroupLayout,
    pub bg: w::BindGroup,
    /// One pipeline per stage combination seen, newest last.
    pub variants: Vec<(ResolveKey, w::RenderPipeline)>,
    pub debug_view: u32,
    pub shader: w::ShaderModule,
    pub edge_aa: bool,
    pub linear_output: bool,
    pub dummy_instances: w::Buffer,
    pub dummy_instances_bg: w::BindGroup,
    pub last_exposure: f32,
}

impl VisResolveState {
    pub fn new(
        device: &w::Device,
        instances_bgl: &w::BindGroupLayout,
        lit_mod: &w::ShaderModule,
        screen: &crate::gpu_targets::ScreenTargets,
    ) -> Self {
        let bgl = create_vis_resolve_bgl(device);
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
            variants: Vec::with_capacity(4),
            debug_view: 0,
            shader: lit_mod.clone(),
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
        let (output, format) = if self.vis_resolve.edge_aa || self.vis_resolve.linear_output {
            (&self.screen.hdr_view, crate::gpu_targets::HDR_FORMAT)
        } else {
            (target, self.surface_format)
        };
        let key = ResolveKey {
            format,
            debug_view: self.vis_resolve.debug_view,
            stages: self.active_stages,
            volume_stages: self.volumetric.active_vol_mask,
        };
        if !self.vis_resolve.variants.iter().any(|(k, _)| *k == key) {
            let pipeline = create_vis_resolve_pipeline(
                &self.device,
                &self.lit_bgl,
                &self.instances_bgl,
                &self.vis_resolve.bgl,
                &self.vis_resolve.shader,
                key,
            );
            self.vis_resolve.variants.push((key, pipeline));
        }
        let Some((_, pipeline)) = self.vis_resolve.variants.iter().find(|(k, _)| *k == key) else {
            return;
        };
        let tc = if self.vis_resolve.linear_output {
            clear.min(Vec3::splat(65504.))
        } else {
            tonemap_aces_cpu(clear * self.vis_resolve.last_exposure)
        };
        let clear_color = w::Color {
            r: tc.x as f64,
            g: tc.y as f64,
            b: tc.z as f64,
            a: 1.0,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.lit_bg, &[]);
        pass.set_bind_group(1, inst_bg, &[]);
        pass.set_bind_group(2, &self.vis_resolve.bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        if self.vis_resolve.edge_aa {
            self.encode_tonemap(encoder, target);
        }
    }
}
