//! Depth-only Z-prepass + Equal-Z Forward+ clustered shading (optional 4x hardware MSAA).
//!
//! Solid opaque meshes and virtual clusters run with `fragment: None` in the Z-prepass
//! (zero visibility/surface G-buffer writes, double-speed hardware Z-only rasterization).
//! Under 4x MSAA, multisampled depth and HDR targets use `StoreOp::Discard` on the color pass
//! with direct hardware resolve into `screen.hdr_view` to stay in Apple Silicon TBDR SRAM.
//! What is drawn later at one sample (transparency, clouds, effects, post) then gets
//! `screen.depth_view` from a 1x prepass of its own, only in frames that have it. God rays alone
//! take one of the four samples: see [`crate::gpu_msaa_depth`].
//! Frames whose motion is tracked draw the prepass of the visibility buffer instead of the
//! depth-only one: see [`crate::gpu_surface_ids`].

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_cull::GpuClusterCuller,
    gpu_layouts::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module, mesh_vertex_buffers},
    gpu_passes::FrameCullFlags,
    gpu_passes::{draw_mesh_stream, draw_whole_indirect, draw_whole_part},
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets, VIS_FORMAT},
    gpu_timers::{
        SLOT_LIGHTING, SLOT_OCCLUSION_LATE, SLOT_PREPASS, SLOT_PREPASS_LATE, SLOT_PYRAMID,
        SLOT_TONEMAP,
    },
    gpu_vis::tonemap_aces_cpu,
};
use glam::Vec3;
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

/// Build-time Naga-validated WGSL compiled from `src/shaders/z_prepass.glsl`.
pub const Z_PREPASS_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/z_prepass.wgsl"));

pub fn create_2d_view(
    device: &w::Device,
    label: &str,
    size: [u32; 2],
    sample_count: u32,
    format: w::TextureFormat,
    usage: w::TextureUsages,
) -> w::TextureView {
    let extent = w::Extent3d {
        width: size[0].max(1),
        height: size[1].max(1),
        depth_or_array_layers: 1,
    };
    device
        .create_texture(&w::TextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: 1,
            sample_count,
            dimension: w::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub fn color_att<'a>(
    view: &'a w::TextureView,
    resolve_target: Option<&'a w::TextureView>,
    load: w::LoadOp<w::Color>,
    store: w::StoreOp,
) -> Option<w::RenderPassColorAttachment<'a>> {
    Some(w::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target,
        ops: w::Operations { load, store },
    })
}

pub fn depth_att<'a>(
    view: &'a w::TextureView,
    load: w::LoadOp<f32>,
    store: w::StoreOp,
) -> Option<w::RenderPassDepthStencilAttachment<'a>> {
    Some(w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations { load, store }),
        stencil_ops: None,
    })
}

/// Multisampled (4x) depth and HDR color scratch targets for TBDR-friendly Forward+ MSAA.
pub struct MsaaTargets {
    pub width: u32,
    pub height: u32,
    pub read_depth: bool,
    pub depth_view: w::TextureView,
    pub hdr_view: w::TextureView,
    pub depth_group: std::sync::OnceLock<w::BindGroup>,
}

impl MsaaTargets {
    /// `read_depth` lets a shader read the depth. Tiled GPUs may keep such a texture in a slower
    /// form, so only frames that read it ask for it.
    pub fn new(device: &w::Device, width: u32, height: u32, read_depth: bool) -> Self {
        let size = [width.max(1), height.max(1)];
        let usage = w::TextureUsages::RENDER_ATTACHMENT;
        let depth_usage = if read_depth {
            usage | w::TextureUsages::TEXTURE_BINDING
        } else {
            usage
        };
        Self {
            width: size[0],
            height: size[1],
            read_depth,
            depth_view: create_2d_view(device, "fp msaa depth", size, 4, DEPTH_FORMAT, depth_usage),
            hdr_view: create_2d_view(device, "fp msaa hdr", size, 4, HDR_FORMAT, usage),
            depth_group: Default::default(),
        }
    }
}

/// Unified descriptor for Forward+ mesh, virtual-cluster, sky, and tonemap render pipelines.
pub struct FpPipeSpec<'a> {
    pub label: &'static str,
    pub layout: &'a w::PipelineLayout,
    pub shader: &'a w::ShaderModule,
    pub vs_entry: &'static str,
    pub fs_entry: Option<&'static str>,
    pub mesh_buffers: bool,
    pub color: Option<w::ColorTargetState>,
    pub depth: Option<(bool, w::CompareFunction)>,
    pub sample_count: u32,
    pub fs_options: w::PipelineCompilationOptions<'static>,
}

pub fn create_fp_pipeline(device: &w::Device, spec: FpPipeSpec<'_>) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    let target = [spec.color];
    let targets = if target[0].is_some() {
        &target[..]
    } else {
        &[]
    };
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(spec.layout),
        vertex: w::VertexState {
            module: spec.shader,
            entry_point: Some(spec.vs_entry),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: if spec.mesh_buffers { &buffers } else { &[] },
        },
        primitive: Default::default(),
        depth_stencil: spec.depth.map(|(write, cmp)| w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(cmp),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: w::MultisampleState {
            count: spec.sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: spec.fs_entry.map(|entry| w::FragmentState {
            module: spec.shader,
            entry_point: Some(entry),
            compilation_options: spec.fs_options,
            targets,
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Depth-only Z-prepass pipeline quartet (solid zero-fragment + cutout) for one sample count.
pub struct ZPrepassSet {
    pub solid: LazyRender,
    pub cutout: LazyRender,
    pub virtual_solid: LazyRender,
    pub virtual_cutout: LazyRender,
}

/// Forward+ HDR color pipeline pair (whole meshes + virtual clusters).
pub struct ForwardColorPair {
    pub whole: LazyRender,
    pub clusters: LazyRender,
}

/// Per-frame GPU-cull and shading execution plan for [`LitRenderer::encode_forward_plus_into`].
#[derive(Clone, Copy)]
pub struct ForwardPlusPlan {
    pub msaa_samples: u32,
    pub z_prepass: bool,
    /// Under MSAA: fill the 1x `screen.depth_view` too, something reads it.
    pub scene_depth: bool,
    /// Under MSAA: god rays are its only reader, one of the samples will do.
    pub resolve_depth: bool,
    /// Write `screen.vis_view` together with the 1x depth.
    pub surface_ids: bool,
    pub has_gpu_clusters: bool,
    pub has_whole_occ: bool,
    pub has_flat_occ: bool,
    pub has_dag_occ: bool,
    pub has_cluster_occ: bool,
    pub use_two_phase: bool,
    pub raw_hdr_output: bool,
    pub vol_sky: bool,
    pub msaa_deferred_sky: bool,
}

impl ForwardPlusPlan {
    /// What of the culled lists a prepass draws.
    pub fn cull_flags(&self) -> FrameCullFlags {
        FrameCullFlags {
            has_gpu_clusters: self.has_gpu_clusters,
            has_cluster_occ: self.use_two_phase && self.has_cluster_occ,
            has_whole_occ: self.use_two_phase && self.has_whole_occ,
            run_two_phase: self.use_two_phase,
        }
    }
}

/// Lazily initialized GPU pipelines, MSAA targets, and cached bind groups for Forward+.
pub struct ForwardPlusState {
    /// `[0]` = 1x MSAA, `[1]` = 4x MSAA.
    pub z_prepass: [ZPrepassSet; 2],
    /// `[0]` = 1x no-prepass, `[1]` = 4x Equal-Z, `[2]` = 4x no-prepass.
    pub color_pairs: [ForwardColorPair; 3],
    /// `[0]` = 1x MSAA sky (`depth == 0.0`), `[1]` = 4x MSAA sky (`depth == 0.0`).
    pub sky_hdr: [LazyRender; 2],
    pub sky_surface_1x: LazyRender,
    pub tonemap_bgl: w::BindGroupLayout,
    pub tonemap_bg: Option<w::BindGroup>,
    pub tonemap_hdr_gen: u64,
    pub tonemap_raw: LazyRender,
    pub msaa_composite: LazyRender,
    pub depth_resolve: crate::gpu_msaa_depth::DepthResolve,
    pub dummy_vis_bg: w::BindGroup,
    pub cached_wraps: bool,
    pub cached_parallax: bool,
    pub msaa: Option<MsaaTargets>,
}

impl ForwardPlusState {
    pub fn from_renderer(r: &LitRenderer) -> Self {
        let device = &r.device;
        #[cfg(feature = "materials")]
        let mesh_bgl = &r.mesh_bgl;
        #[cfg(not(feature = "materials"))]
        let mesh_bgl = &r.instances_bgl;
        let virtual_bgl = &r.culler.layouts.virtual_bgl;
        // SAFETY: Build-time Naga-validated GLSL matching `z_prepass_contract()`.
        let z_mod = unsafe {
            create_trusted_shader_module(device, Some("vela-lighting z_prepass"), Z_PREPASS_SHADER)
        };
        let make_pl = |label, bgls: &[Option<&w::BindGroupLayout>]| {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: bgls,
                immediate_size: 0,
            })
        };
        let prepass_bgl = crate::contracts::prepass_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting fp prepass bgl"),
        );
        let z_pl = [
            make_pl("fp z_prepass pl", &[Some(&prepass_bgl), Some(mesh_bgl)]),
            make_pl(
                "fp z_prepass virtual pl",
                &[Some(&prepass_bgl), Some(mesh_bgl), Some(virtual_bgl)],
            ),
        ];
        let make_z = |clusters: bool, cutout: bool, sample_count: u32| {
            let (layout, shader, wraps) = (
                z_pl[usize::from(clusters)].clone(),
                z_mod.clone(),
                r.map_wraps.clone(),
            );
            LazyPipeline::new(device, move |device| {
                create_fp_pipeline(
                    device,
                    FpPipeSpec {
                        label: if clusters {
                            "vela-lighting z_prepass virtual"
                        } else {
                            "vela-lighting z_prepass"
                        },
                        layout: &layout,
                        shader: &shader,
                        vs_entry: match (clusters, cutout) {
                            (false, false) => "z_prepass_solid_vs",
                            (false, true) => "z_prepass_vs",
                            (true, false) => "z_prepass_vs_virtual_solid",
                            (true, true) => "z_prepass_vs_virtual",
                        },
                        fs_entry: cutout.then_some("z_prepass_cutout_fs"),
                        mesh_buffers: !clusters,
                        color: None,
                        depth: Some((true, w::CompareFunction::Greater)),
                        sample_count,
                        fs_options: wraps.options(),
                    },
                )
            })
        };
        let z_prepass = [1, 4].map(|n| ZPrepassSet {
            solid: make_z(false, false, n),
            cutout: make_z(false, true, n),
            virtual_solid: make_z(true, false, n),
            virtual_cutout: make_z(true, true, n),
        });

        let lit_pl = [
            make_pl("fp lit pl", &[Some(&r.lit_bgl), Some(mesh_bgl)]),
            make_pl(
                "fp lit virtual pl",
                &[Some(&r.lit_bgl), Some(mesh_bgl), Some(virtual_bgl)],
            ),
        ];
        let make_lit = |clusters: bool, write: bool, cmp: w::CompareFunction, sample_count: u32| {
            let (layout, shader, wraps) = (
                lit_pl[usize::from(clusters)].clone(),
                r.vis_resolve.shader.clone(),
                r.map_wraps.clone(),
            );
            LazyPipeline::slow(device, move |device| {
                create_fp_pipeline(
                    device,
                    FpPipeSpec {
                        label: if clusters {
                            "vela-lighting forward_plus virtual"
                        } else {
                            "vela-lighting forward_plus"
                        },
                        layout: &layout,
                        shader: &shader,
                        vs_entry: if clusters { "vertex_virtual" } else { "vertex" },
                        fs_entry: Some("fragment"),
                        mesh_buffers: !clusters,
                        color: Some(HDR_FORMAT.into()),
                        depth: Some((write, cmp)),
                        sample_count,
                        fs_options: wraps.surface_options(),
                    },
                )
            })
        };
        let color_pairs = [
            (true, w::CompareFunction::Greater, 1),
            (false, w::CompareFunction::GreaterEqual, 4),
            (true, w::CompareFunction::Greater, 4),
        ]
        .map(|(w_en, cmp, n)| ForwardColorPair {
            whole: make_lit(false, w_en, cmp, n),
            clusters: make_lit(true, w_en, cmp, n),
        });

        let sky_pl = make_pl(
            "fp sky pl",
            &[
                Some(&r.lit_bgl),
                Some(&r.instances_bgl),
                Some(&r.vis_resolve.bgl),
            ],
        );
        let make_sky = |format, depth_eq_zero: bool, sample_count, write_mask| {
            let (layout, shader) = (sky_pl.clone(), r.vis_resolve.shader.clone());
            LazyPipeline::slow(device, move |device| {
                create_fp_pipeline(
                    device,
                    FpPipeSpec {
                        label: "vela-lighting fp sky",
                        layout: &layout,
                        shader: &shader,
                        vs_entry: "vis_resolve_vs",
                        fs_entry: Some("vis_resolve_fs"),
                        mesh_buffers: false,
                        color: Some(w::ColorTargetState {
                            format,
                            blend: None,
                            write_mask,
                        }),
                        depth: depth_eq_zero.then_some((false, w::CompareFunction::Equal)),
                        sample_count,
                        fs_options: FAST_PIPELINE_OPTIONS,
                    },
                )
            })
        };
        let sky_hdr = [1, 4].map(|n| make_sky(HDR_FORMAT, true, n, w::ColorWrites::COLOR));
        let sky_surface_1x = make_sky(r.surface_format, false, 1, w::ColorWrites::ALL);

        let tonemap_bgl = crate::forward_plus_contracts::z_prepass_contract()
            .pass(
                "fp_tonemap",
                |e| e.starts_with("fp_"),
                |b| b.group == 0 && matches!(b.binding, 1 | 2),
            )
            .create_bind_group_layout(device, 0, Some("vela-lighting fp tonemap bgl"));
        let tonemap_pl = make_pl("fp tonemap pl", &[Some(&tonemap_bgl)]);
        let make_tonemap = |fs_entry: &'static str, blend| {
            let (layout, shader, format) = (tonemap_pl.clone(), z_mod.clone(), r.surface_format);
            LazyPipeline::new(device, move |device| {
                create_fp_pipeline(
                    device,
                    FpPipeSpec {
                        label: fs_entry,
                        layout: &layout,
                        shader: &shader,
                        vs_entry: "fp_tonemap_vs",
                        fs_entry: Some(fs_entry),
                        mesh_buffers: false,
                        color: Some(w::ColorTargetState {
                            format,
                            blend,
                            write_mask: w::ColorWrites::ALL,
                        }),
                        depth: None,
                        sample_count: 1,
                        fs_options: FAST_PIPELINE_OPTIONS,
                    },
                )
            })
        };
        let tonemap_raw = make_tonemap("fp_tonemap_fs", None);
        let msaa_composite =
            make_tonemap("fp_msaa_composite_fs", Some(w::BlendState::ALPHA_BLENDING));

        let ro = w::TextureUsages::TEXTURE_BINDING;
        let d_vis = create_2d_view(device, "fp dummy vis", [1, 1], 1, VIS_FORMAT, ro);
        let d_dep = create_2d_view(device, "fp dummy depth", [1, 1], 1, DEPTH_FORMAT, ro);
        #[cfg(feature = "materials")]
        let d_srf = create_2d_view(
            device,
            "fp dummy surface",
            [1, 1],
            1,
            crate::gpu_targets::SURFACE_FORMAT,
            ro,
        );
        let dummy_vis_bg = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting fp dummy vis bg"),
            layout: &r.vis_resolve.bgl,
            entries: &[
                #[cfg(feature = "materials")]
                w::BindGroupEntry {
                    binding: 12,
                    resource: w::BindingResource::TextureView(&d_srf),
                },
                w::BindGroupEntry {
                    binding: 10,
                    resource: w::BindingResource::TextureView(&d_vis),
                },
                w::BindGroupEntry {
                    binding: 11,
                    resource: w::BindingResource::TextureView(&d_dep),
                },
            ],
        });

        Self {
            z_prepass,
            color_pairs,
            sky_hdr,
            sky_surface_1x,
            tonemap_bgl,
            tonemap_bg: None,
            tonemap_hdr_gen: 0,
            tonemap_raw,
            msaa_composite,
            depth_resolve: crate::gpu_msaa_depth::DepthResolve::new(device, &z_mod),
            dummy_vis_bg,
            cached_wraps: r.map_wraps.get(),
            cached_parallax: r.map_wraps.parallax(),
            msaa: None,
        }
    }

    pub fn renew_for_wraps(&mut self) {
        for set in &mut self.z_prepass {
            set.cutout = set.cutout.again();
            set.virtual_cutout = set.virtual_cutout.again();
        }
        self.renew_for_parallax();
    }

    pub fn renew_for_parallax(&mut self) {
        for pair in &mut self.color_pairs {
            pair.whole = pair.whole.again();
            pair.clusters = pair.clusters.again();
        }
    }

    pub fn ensure_tonemap_bg(
        &mut self,
        device: &w::Device,
        resolve_uniform: &w::Buffer,
        screen: &ScreenTargets,
    ) {
        if self.tonemap_bg.is_some() && self.tonemap_hdr_gen == screen.hdr_generation {
            return;
        }
        self.tonemap_bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting fp tonemap bg"),
            layout: &self.tonemap_bgl,
            entries: &[
                w::BindGroupEntry {
                    binding: 1,
                    resource: resolve_uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(&screen.hdr_view),
                },
            ],
        }));
        self.tonemap_hdr_gen = screen.hdr_generation;
    }
}

impl LitRenderer {
    pub fn draw_fp_sky<'a>(
        &'a self,
        pass: &mut w::RenderPass<'a>,
        fp: &'a ForwardPlusState,
        pipeline: &'a LazyRender,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.lit_bg, &[]);
        pass.set_bind_group(1, &self.vis_resolve.dummy_instances_bg, &[]);
        pass.set_bind_group(2, &fp.dummy_vis_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn build_forward_plus_plan(&self) -> ForwardPlusPlan {
        let cfg = self.render_config.forward_plus;
        let msaa_samples = if cfg.msaa_samples >= 4 { 4 } else { 1 };
        let surface_ids = self.reads_surface_ids && self.vis_resolve.linear_output;
        // The ids come with a depth, no reason to draw it again.
        let z_prepass = cfg.z_prepass || (surface_ids && msaa_samples == 1);
        let gpu_cull = !self.used_legacy_occlusion;
        let has_flat = gpu_cull && self.culler.main_clusters.active_clusters > 0;
        let has_dag = gpu_cull && self.culler.main_clusters.active_dag_tiles > 0;
        let occ_on = gpu_cull && self.occlusion.is_some();
        let has_whole_occ = occ_on
            && self.culler.whole_insts.active_batches > 0
            && self.culler.whole_insts.active_instances > 0;
        let (has_flat_occ, has_dag_occ) = (occ_on && has_flat, occ_on && has_dag);
        let has_cluster_occ = has_flat_occ || has_dag_occ;
        let use_two_phase = (has_cluster_occ || has_whole_occ) && msaa_samples == 1 && z_prepass;
        #[cfg(feature = "mip-blur")]
        let distance_blur = self.vis_resolve.mips.is_some() && !self.vis_resolve.linear_output;
        #[cfg(not(feature = "mip-blur"))]
        let distance_blur = false;
        let raw_hdr_output =
            self.vis_resolve.linear_output || (!self.vis_resolve.edge_aa && !distance_blur);
        let vol_sky = (self.active_stages & crate::STAGE_VOLUMETRICS) != 0;
        let god_rays = (self.active_stages & crate::STAGE_GOD_RAYS) != 0;
        let scene_depth = msaa_samples == 4
            && (self.vis_resolve.linear_output
                || self.clouds_read_depth
                || (god_rays && !z_prepass));
        ForwardPlusPlan {
            msaa_samples,
            z_prepass,
            scene_depth,
            resolve_depth: msaa_samples == 4 && god_rays && !scene_depth,
            surface_ids,
            has_gpu_clusters: has_flat || has_dag,
            has_whole_occ,
            has_flat_occ,
            has_dag_occ,
            has_cluster_occ,
            use_two_phase,
            raw_hdr_output,
            vol_sky,
            msaa_deferred_sky: msaa_samples == 4 && !raw_hdr_output && vol_sky,
        }
    }

    pub fn encode_forward_plus_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        let mut fp = self
            .forward_plus
            .take()
            .unwrap_or_else(|| ForwardPlusState::from_renderer(self));
        self.run_forward_plus_passes(&mut fp, encoder, target, main_stream, clear);
        self.forward_plus = Some(fp);
    }

    pub fn run_forward_plus_passes(
        &mut self,
        fp: &mut ForwardPlusState,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        let plan = self.build_forward_plus_plan();
        self.render_stats = crate::RenderMethodStats {
            method: crate::RenderMethod::ForwardPlus,
            used_hdr_scratch: true,
            used_tile_compute: false,
            used_solid_hsr: true,
            msaa_samples: plan.msaa_samples,
            gbuffer_bytes_per_px: match (plan.surface_ids, plan.z_prepass) {
                (true, _) if cfg!(feature = "materials") => 28,
                (true, _) => 12,
                (false, true) => 4,
                (false, false) => 0,
            },
        };
        if (self.screen.hdr_texture.width() != self.screen.width
            || self.screen.hdr_texture.height() != self.screen.height)
            && self.screen.set_hdr_scratch(&self.device, true)
        {
            self.rebuild_bind_groups();
        }
        let (wraps, parallax) = (self.map_wraps.get(), self.map_wraps.parallax());
        if fp.cached_wraps != wraps {
            fp.cached_wraps = wraps;
            fp.cached_parallax = parallax;
            fp.renew_for_wraps();
        } else if fp.cached_parallax != parallax {
            fp.cached_parallax = parallax;
            fp.renew_for_parallax();
        }
        if plan.msaa_samples == 4 {
            let (w, h) = (self.screen.width.max(1), self.screen.height.max(1));
            if fp
                .msaa
                .as_ref()
                .is_none_or(|m| [m.width, m.height] != [w, h] || m.read_depth != plan.resolve_depth)
            {
                fp.msaa = Some(MsaaTargets::new(&self.device, w, h, plan.resolve_depth));
            }
        } else {
            fp.msaa = None;
        }
        if plan.scene_depth {
            let single = ForwardPlusPlan {
                msaa_samples: 1,
                ..plan
            };
            self.encode_fp_z_prepass(fp, encoder, main_stream, single, false);
        }
        self.surface_ids.written.set(plan.surface_ids);
        if plan.z_prepass {
            self.encode_fp_z_prepass(fp, encoder, main_stream, plan, false);
            if plan.use_two_phase {
                self.encode_fp_two_phase_late_cull(encoder, plan);
                self.encode_fp_z_prepass(fp, encoder, main_stream, plan, true);
            }
            if plan.resolve_depth {
                self.encode_msaa_depth_resolve(fp, encoder);
            }
        }
        if !plan.use_two_phase
            && let Some(occ) = &mut self.occlusion
        {
            occ.pyramid.valid = false;
        }
        #[cfg(feature = "clustered-lights")]
        self.encode_light_grid(encoder);
        #[cfg(feature = "volumetric-fog")]
        self.encode_fp_volumetrics(encoder, plan);

        self.encode_fp_color_pass(fp, encoder, main_stream, clear, plan);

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
        if !self.vis_resolve.linear_output
            && let Some(target) = target
        {
            self.encode_fp_tonemap(fp, encoder, target, plan);
        }
    }

    pub fn encode_fp_z_prepass(
        &mut self,
        fp: &ForwardPlusState,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        plan: ForwardPlusPlan,
        late: bool,
    ) {
        if plan.surface_ids && plan.msaa_samples == 1 {
            self.encode_prepass_gpu_cull(encoder, stream, plan.cull_flags(), late);
            return;
        }
        let depth_view = if plan.msaa_samples == 4 {
            let Some(msaa) = fp.msaa.as_ref() else {
                return;
            };
            &msaa.depth_view
        } else {
            &self.screen.depth_view
        };
        let slot = if late {
            SLOT_PREPASS_LATE
        } else {
            SLOT_PREPASS
        };
        let ts = self.timers.as_mut().and_then(|t| t.render_writes(slot));
        let load = if late {
            w::LoadOp::Load
        } else {
            w::LoadOp::Clear(0.0)
        };
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some(if late {
                "vela-lighting z_prepass late"
            } else {
                "vela-lighting z_prepass"
            }),
            timestamp_writes: ts,
            depth_stencil_attachment: depth_att(depth_view, load, w::StoreOp::Store),
            ..Default::default()
        });
        let z_set = &fp.z_prepass[usize::from(plan.msaa_samples == 4)];
        pass.set_bind_group(0, &self.prepass_bg, &[]);
        if plan.use_two_phase && plan.has_whole_occ {
            let batches = &self.culler.whole_insts;
            for (cutout, pipe) in [(false, &z_set.solid), (true, &z_set.cutout)] {
                if !batches.part(cutout).is_empty() {
                    pass.set_pipeline(pipe);
                    draw_whole_part(&mut pass, stream, batches, late, cutout);
                }
            }
        } else if !late && !stream.is_empty() {
            pass.set_pipeline(if stream.solid {
                &z_set.solid
            } else {
                &z_set.cutout
            });
            draw_mesh_stream(&mut pass, stream);
        }
        let draw_virtual = if late {
            plan.has_cluster_occ
        } else {
            plan.has_gpu_clusters
        };
        if draw_virtual && let Some(buffers) = stream.buffers {
            pass.set_bind_group(1, buffers.instances, &[]);
            let slot = &self.culler.main_clusters;
            for (cutout, pipe) in [(false, &z_set.virtual_solid), (true, &z_set.virtual_cutout)] {
                if slot.coverage.has(cutout) {
                    pass.set_pipeline(pipe);
                    GpuClusterCuller::draw_virtual_part(&mut pass, slot, late, cutout);
                }
            }
        }
    }

    pub fn encode_fp_two_phase_late_cull(
        &mut self,
        encoder: &mut w::CommandEncoder,
        plan: ForwardPlusPlan,
    ) {
        let depth_view = self.screen.depth_view.clone();
        let source = (
            &depth_view,
            [self.screen.width, self.screen.height],
            self.screen.generation,
        );
        let cam = self.frame_cam;
        let ts_pyr = self
            .timers
            .as_mut()
            .and_then(|t| t.compute_writes(SLOT_PYRAMID));
        if let Some(occ) = &mut self.occlusion {
            occ.pyramid
                .build_cached_timed(&self.device, encoder, source, cam.clip, ts_pyr);
            occ.pyramid
                .set_camera_params(cam.view, cam.proj, cam.near, cam.is_ortho);
        }
        let ts_late = self
            .timers
            .as_mut()
            .and_then(|t| t.compute_writes(SLOT_OCCLUSION_LATE));
        let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting fp gpu cull late"),
            timestamp_writes: ts_late,
        });
        let main = &self.culler.main_clusters;
        if plan.has_flat_occ {
            self.culler.encode_cluster_late_cull(&mut cpass, main);
        }
        if plan.has_dag_occ {
            self.culler.dag.encode_late_pass(&mut cpass, main);
        }
        if plan.has_whole_occ {
            self.culler.encode_whole_late_into(&mut cpass);
        }
        if plan.has_dag_occ {
            self.culler.dag.encode_late_group_pass(&mut cpass, main);
        }
        if plan.has_cluster_occ {
            self.culler.encode_cluster_late_compact(&mut cpass, main);
        }
    }

    #[cfg(feature = "volumetric-fog")]
    pub fn encode_fp_volumetrics(
        &mut self,
        encoder: &mut w::CommandEncoder,
        plan: ForwardPlusPlan,
    ) {
        if plan.scene_depth || plan.resolve_depth || (plan.msaa_samples == 1 && plan.z_prepass) {
            self.encode_volume_depth(encoder, plan.use_two_phase);
            return;
        }
        if (self.active_stages & (crate::STAGE_GOD_RAYS | crate::STAGE_FROXEL_FOG)) == 0 {
            return;
        }
        let _clear = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting fp vol depth clear"),
            depth_stencil_attachment: depth_att(
                &self.screen.depth_view,
                w::LoadOp::Clear(0.0),
                w::StoreOp::Store,
            ),
            ..Default::default()
        });
        drop(_clear);
        self.encode_volumetrics(encoder);
        if let Some(occ) = &mut self.occlusion {
            occ.pyramid.valid = false;
        }
    }

    pub fn encode_fp_color_pass(
        &mut self,
        fp: &ForwardPlusState,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
        plan: ForwardPlusPlan,
    ) {
        let clear_raw = clear.min(Vec3::splat(65504.0));
        let clear_color = if plan.msaa_deferred_sky {
            w::Color::TRANSPARENT
        } else if !plan.raw_hdr_output && plan.vol_sky {
            let tc = tonemap_aces_cpu(clear * self.vis_resolve.last_exposure);
            w::Color {
                r: tc.x as f64,
                g: tc.y as f64,
                b: tc.z as f64,
                a: 0.0,
            }
        } else {
            w::Color {
                r: clear_raw.x as f64,
                g: clear_raw.y as f64,
                b: clear_raw.z as f64,
                a: 1.0,
            }
        };
        let depth_load = if plan.z_prepass {
            w::LoadOp::Load
        } else {
            w::LoadOp::Clear(0.0)
        };
        let (color_view, resolve, color_store, depth_view, depth_store) = if plan.msaa_samples == 4
        {
            let Some(msaa) = fp.msaa.as_ref() else {
                return;
            };
            (
                &msaa.hdr_view,
                Some(&self.screen.hdr_view),
                w::StoreOp::Discard,
                &msaa.depth_view,
                w::StoreOp::Discard,
            )
        } else {
            (
                &self.screen.hdr_view,
                None,
                w::StoreOp::Store,
                &self.screen.depth_view,
                w::StoreOp::Store,
            )
        };
        let (whole_pipe, virtual_pipe) = match (plan.msaa_samples, plan.z_prepass) {
            (4, true) => (&fp.color_pairs[1].whole, &fp.color_pairs[1].clusters),
            (4, false) => (&fp.color_pairs[2].whole, &fp.color_pairs[2].clusters),
            (_, true) => (&self.lit_hdr_pipeline, &self.culler.lit_hdr_virtual),
            (_, false) => (&fp.color_pairs[0].whole, &fp.color_pairs[0].clusters),
        };
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_LIGHTING));
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some(if plan.msaa_samples == 4 {
                "vela-lighting forward_plus msaa4"
            } else {
                "vela-lighting forward_plus"
            }),
            timestamp_writes: ts,
            color_attachments: &[color_att(
                color_view,
                resolve,
                w::LoadOp::Clear(clear_color),
                color_store,
            )],
            depth_stencil_attachment: depth_att(depth_view, depth_load, depth_store),
            ..Default::default()
        });
        pass.set_pipeline(whole_pipe);
        pass.set_bind_group(0, &self.lit_bg, &[]);
        if plan.use_two_phase && plan.has_whole_occ {
            draw_whole_indirect(&mut pass, stream, &self.culler.whole_insts, false);
            draw_whole_indirect(&mut pass, stream, &self.culler.whole_insts, true);
        } else {
            draw_mesh_stream(&mut pass, stream);
        }
        if plan.has_gpu_clusters
            && let Some(buffers) = stream.buffers
        {
            pass.set_pipeline(virtual_pipe);
            pass.set_bind_group(0, &self.lit_bg, &[]);
            pass.set_bind_group(1, buffers.instances, &[]);
            GpuClusterCuller::draw_virtual_slot(&mut pass, &self.culler.main_clusters, false);
            if plan.use_two_phase && plan.has_cluster_occ {
                GpuClusterCuller::draw_virtual_slot(&mut pass, &self.culler.main_clusters, true);
            }
        }
        if plan.vol_sky && !plan.msaa_deferred_sky {
            let sky = &fp.sky_hdr[usize::from(plan.msaa_samples == 4)];
            self.draw_fp_sky(&mut pass, fp, sky);
        }
    }

    pub fn encode_fp_tonemap(
        &mut self,
        fp: &mut ForwardPlusState,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        plan: ForwardPlusPlan,
    ) {
        if plan.raw_hdr_output {
            self.encode_tonemap(encoder, target);
            return;
        }
        fp.ensure_tonemap_bg(&self.device, &self.resolve_uniform, &self.screen);
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_TONEMAP));
        // SAFETY: Fullscreen triangle(s) overwrite every pixel of `target`.
        let load = w::LoadOp::DontCare(unsafe { w::LoadOpDontCare::enabled() });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting forward_plus tonemap"),
            timestamp_writes: ts,
            color_attachments: &[color_att(target, None, load, w::StoreOp::Store)],
            ..Default::default()
        });
        if plan.msaa_deferred_sky {
            self.draw_fp_sky(&mut pass, fp, &fp.sky_surface_1x);
            if let Some(bg) = fp.tonemap_bg.as_ref() {
                pass.set_pipeline(&fp.msaa_composite);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
        } else if let Some(bg) = fp.tonemap_bg.as_ref() {
            pass.set_pipeline(&fp.tonemap_raw);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
