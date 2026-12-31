//! Multi-stage wgpu 30 lighting renderer supporting additive Cargo features
//! across Stages 1-6 (CSM, static/movable shadow cache, HDR split + prepass,
//! cosine-domain GTAO + bent normals, early-out contact shadows, and Forward+ clusters).

#[cfg(feature = "baked-light")]
pub use crate::gpu_baked::{BakedInputs, BakedState};
pub use crate::gpu_cull::*;
pub use crate::gpu_layouts::*;
pub use crate::gpu_occlusion::*;
pub use crate::gpu_prewarm::*;
pub use crate::gpu_pyramid::*;
pub use crate::gpu_targets::reverse_z_shadow_sampler;
pub use crate::gpu_volumetric::*;
pub use crate::volumetric_layouts::*;

#[cfg(feature = "clustered-lights")]
use crate::cluster::GpuLocalLight;
use crate::{
    LightingSettings, OcclusionStats, PassTimings,
    gpu_map_wraps::MapWraps,
    gpu_targets::{FallbackResources, ScreenTargets, ShadowTargets},
    gpu_timers::StageTimers,
};
#[cfg(feature = "hdr")]
use crate::{gpu_targets::HDR_FORMAT, gpu_vis::VisResolveState};
#[cfg(any(
    feature = "gtao",
    feature = "contact-shadows",
    feature = "clustered-lights"
))]
use vela_shader::LazyCompute;
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

/// World-to-unit spheres in light space; last column carries optical depth
/// per local radius and interface transmission. Only affects directional light.
#[cfg(feature = "transmission-shadows")]
#[repr(C)]
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OpticalShadows {
    pub count: [u32; 4],
    pub casters: [[[f32; 4]; 4]; 16],
}

/// Optional in-frame filter. Read the current contact mask, and publish the result
/// back to `screen.contact_view` in a separate pass before lighting samples it.
#[cfg(feature = "contact-filter")]
pub type ContactFilter = dyn FnMut(&mut w::CommandEncoder, &ScreenTargets) + Send + Sync;

/// Multi-stage GPU renderer implementing Stages 1-6 via additive Cargo features.
pub struct LitRenderer {
    pub device: w::Device,
    pub surface_format: w::TextureFormat,
    pub shadow_targets: ShadowTargets,
    pub screen: ScreenTargets,
    pub fallback: FallbackResources,
    pub shadow_sampler: w::Sampler,
    #[cfg(feature = "ibl")]
    pub environment: crate::gpu_ibl::Environment,
    #[cfg(feature = "local-shadows")]
    pub local_shadows: crate::gpu_local_shadows::LocalShadowGpu,
    #[cfg(feature = "spot-cookies")]
    pub spot_cookies: Option<w::TextureView>,
    #[cfg(feature = "materials")]
    pub mesh_bgl: w::BindGroupLayout,
    #[cfg(feature = "hdr-transparency")]
    pub blend_pipeline: LazyRender,
    /// Group 0 of the transparent passes, [`Self::lit_bgl`] without the occlusion textures.
    #[cfg(feature = "hdr-transparency")]
    pub blend_lit_bgl: w::BindGroupLayout,
    /// See [`Self::prepare_blend`].
    #[cfg(feature = "hdr-transparency")]
    pub blend_lit_bg: Option<w::BindGroup>,
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub blend_ssr_bgl: w::BindGroupLayout,
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub blend_ssr_bg: Option<w::BindGroup>,
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub blend_ssr_key: (u64, u64),
    pub linear_sampler: w::Sampler,
    pub lit_uniform: w::Buffer,
    #[cfg(feature = "transmission-shadows")]
    pub optical_shadows: OpticalShadows,
    /// Set to `Some(Occlusion::new(&device))` to cull the draw candidates of the
    /// main stream against the depth pyramid. Needs the HDR prepass stage.
    pub occlusion: Option<Occlusion>,
    /// Stage 2 GPU-driven cluster culler, triangle compactor, whole-instance occluder,
    /// and virtual-pulling render pipelines.
    pub culler: GpuClusterCuller,
    /// True when the GPU supports [`w::Features::INDIRECT_FIRST_INSTANCE`] for GPU-driven culling.
    pub supports_gpu_cull: bool,
    /// Active frame camera matrices paired with the main pass and depth pyramid.
    pub frame_cam: CullCamera,
    /// True when the last frame encoded the legacy `Occlusion` candidate path instead of `culler`.
    pub used_legacy_occlusion: bool,
    pub lit_bgl: w::BindGroupLayout,
    /// Layout of group 1 of every mesh pipeline: the caller's instance storage buffer.
    pub instances_bgl: w::BindGroupLayout,
    pub lit_bg: w::BindGroup,
    /// Set by [`Self::set_map_wraps`].
    pub map_wraps: MapWraps,
    pub lit_ldr_pipeline: LazyRender,
    #[cfg(feature = "hdr")]
    pub lit_hdr_pipeline: LazyRender,
    #[cfg(feature = "csm")]
    pub shadow_uniform: w::Buffer,
    #[cfg(feature = "csm")]
    pub shadow_stride: u32,
    #[cfg(feature = "csm")]
    pub shadow_bg: w::BindGroup,
    #[cfg(feature = "csm")]
    pub shadow_pipeline: LazyRender,
    #[cfg(feature = "csm")]
    pub shadow_masked: LazyRender,
    #[cfg(feature = "hdr")]
    pub prepass_uniform: w::Buffer,
    #[cfg(feature = "hdr")]
    pub prepass_bg: w::BindGroup,
    #[cfg(feature = "hdr")]
    pub prepass_pipeline: crate::gpu_coverage::PrepassPipelines,
    #[cfg(feature = "hdr")]
    pub resolve_uniform: w::Buffer,
    #[cfg(feature = "hdr")]
    pub resolve_bgl: w::BindGroupLayout,
    #[cfg(feature = "hdr")]
    pub resolve_bg: w::BindGroup,
    #[cfg(feature = "hdr")]
    pub resolve_pipeline: LazyRender,
    #[cfg(feature = "hdr")]
    pub vis_resolve: VisResolveState,
    #[cfg(feature = "gtao")]
    pub gtao_uniform: w::Buffer,
    #[cfg(feature = "gtao")]
    pub gtao_bgl: w::BindGroupLayout,
    #[cfg(feature = "gtao")]
    pub gtao_filter_bgl: w::BindGroupLayout,
    #[cfg(feature = "gtao")]
    pub gtao_bg: w::BindGroup,
    #[cfg(feature = "gtao")]
    pub gtao_filter_bg: w::BindGroup,
    #[cfg(feature = "gtao")]
    pub gtao_pipeline: LazyCompute,
    #[cfg(feature = "gtao")]
    pub gtao_filter_pipeline: LazyCompute,
    #[cfg(feature = "gtao")]
    pub gtao_spatial_filter: bool,
    #[cfg(feature = "gtao")]
    pub gtao_downsample: u32,
    #[cfg(feature = "contact-shadows")]
    pub contact_uniform: w::Buffer,
    #[cfg(feature = "contact-shadows")]
    pub contact_bgl: w::BindGroupLayout,
    #[cfg(feature = "contact-shadows")]
    pub contact_bg: w::BindGroup,
    #[cfg(feature = "contact-shadows")]
    pub contact_pipeline: LazyCompute,
    #[cfg(feature = "contact-filter")]
    pub contact_filter: Option<Box<ContactFilter>>,
    #[cfg(feature = "clustered-lights")]
    pub grid_uniform: w::Buffer,
    #[cfg(feature = "clustered-lights")]
    pub lights_buffer: w::Buffer,
    #[cfg(feature = "clustered-lights")]
    pub lights_capacity: u32,
    #[cfg(feature = "clustered-lights")]
    pub cell_headers: w::Buffer,
    #[cfg(feature = "clustered-lights")]
    pub cell_capacity: u32,
    #[cfg(feature = "clustered-lights")]
    pub cell_indices: w::Buffer,
    #[cfg(feature = "clustered-lights")]
    pub indices_capacity: u32,
    #[cfg(feature = "clustered-lights")]
    pub grid_allocator: w::Buffer,
    #[cfg(feature = "clustered-lights")]
    pub grid_demand: crate::gpu_grid_demand::GridDemand,
    #[cfg(feature = "clustered-lights")]
    pub grid_bgl: w::BindGroupLayout,
    #[cfg(feature = "clustered-lights")]
    pub grid_bg: w::BindGroup,
    #[cfg(feature = "clustered-lights")]
    pub grid_reset_pipeline: LazyCompute,
    #[cfg(feature = "clustered-lights")]
    pub grid_inject_pipeline: LazyCompute,
    #[cfg(feature = "clustered-lights")]
    pub active_grid_dims: [u32; 3],
    #[cfg(feature = "clustered-lights")]
    pub active_local_lights: u32,
    #[cfg(feature = "clustered-lights")]
    pub uploaded_lights: Vec<GpuLocalLight>,
    pub active_stages: u32,
    pub render_method: crate::RenderMethod,
    pub render_config: crate::RenderMethodConfig,
    pub render_stats: crate::RenderMethodStats,
    #[cfg(feature = "render-hybrid")]
    pub hybrid_compute_resolve: bool,
    #[cfg(feature = "render-hybrid")]
    pub discrete_gpu: bool,
    #[cfg(any(
        feature = "render-deferred-tiled",
        feature = "render-vis-compute",
        feature = "render-vrs-coarse"
    ))]
    pub lit_compute_bgl: w::BindGroupLayout,
    #[cfg(any(
        feature = "render-deferred-tiled",
        feature = "render-vis-compute",
        feature = "render-vrs-coarse"
    ))]
    pub lit_compute_bg: w::BindGroup,
    #[cfg(feature = "render-forward-plus")]
    pub forward_plus: Option<crate::gpu_forward_plus::ForwardPlusState>,
    #[cfg(feature = "render-deferred-tiled")]
    pub deferred_tiled: Option<crate::gpu_deferred_tiled::DeferredTiledState>,
    #[cfg(feature = "render-vis-compute")]
    pub vis_compute: Option<crate::gpu_vis_compute::VisComputeState>,
    #[cfg(feature = "render-vrs-coarse")]
    pub vrs_coarse: Option<crate::gpu_vrs_coarse::VrsCoarseState>,
    #[cfg(feature = "render-sw-raster")]
    pub sw_raster: Option<crate::gpu_sw_raster::SwRasterState>,
    #[cfg(feature = "render-visibility-true")]
    pub true_vis: Option<crate::gpu_true_vis::TrueVisState>,
    pub frame_index: u32,
    /// Rotate GTAO, contact and shaft samples only when the caller accumulates frames.
    /// Without temporal filtering this makes stationary foliage shimmer.
    pub temporal_jitter: bool,
    pub volumetric: VolumetricGpuState,
    pub timers: Option<StageTimers>,
    /// See [`Self::baked_light`].
    #[cfg(feature = "baked-light")]
    pub baked: std::sync::OnceLock<crate::gpu_baked::BakedState>,
    /// See [`Self::set_surface_shader`].
    #[cfg(feature = "surface-shader")]
    pub surface: Option<crate::gpu_surface::SurfaceState>,
}

impl LitRenderer {
    /// Builds every pipeline the passes use, side by side. In a browser, which has no
    /// threads for that, this is [`Self::deferred`].
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        surface_format: w::TextureFormat,
        width: u32,
        height: u32,
        shadow_size: u32,
    ) -> Self {
        let renderer = Self::deferred(device, queue, surface_format, width, height, shadow_size);
        if cfg!(not(target_arch = "wasm32")) {
            renderer.constructor_pipelines().build();
        }
        renderer
    }

    /// Without building pipelines. Compile [`Self::frame_pipelines`] before the first
    /// frame, or the frame stops at each one it meets.
    pub fn deferred(
        device: &w::Device,
        queue: &w::Queue,
        surface_format: w::TextureFormat,
        width: u32,
        height: u32,
        shadow_size: u32,
    ) -> Self {
        let shadow_size = if cfg!(feature = "csm") {
            shadow_size.max(1)
        } else {
            1
        };
        let shadow_targets = ShadowTargets::new(device, shadow_size);
        let screen = ScreenTargets::new(device, width, height, 2);
        let fallback = FallbackResources::new(device, queue);
        let shadow_sampler = crate::gpu_targets::reverse_z_shadow_sampler(device);
        #[cfg(feature = "ibl")]
        let environment = crate::gpu_ibl::Environment::none(device);
        let linear_sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting linear"),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            #[cfg(any(feature = "ibl", feature = "mip-blur"))]
            mipmap_filter: w::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let lit_uniform = uniform_buffer(
            device,
            "vela-lighting lit uniform",
            size_of::<LitFrameUniform>() as u64,
        );
        let lit_bgl = create_lit_bgl(device);
        #[cfg(any(
            feature = "render-deferred-tiled",
            feature = "render-vis-compute",
            feature = "render-vrs-coarse"
        ))]
        let lit_compute_bgl = create_lit_compute_bgl(device);
        let row_bgl = create_instances_bgl(device);
        #[cfg(feature = "materials")]
        let instances_bgl = crate::contracts::prepass_contract().create_bind_group_layout(
            device,
            1,
            Some("vela lit materials"),
        );
        #[cfg(not(feature = "materials"))]
        let instances_bgl = row_bgl.clone();
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::forward_lit_contract().
        let lit_mod = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting forward_lit"),
                FORWARD_LIT_SHADER,
            )
        };
        let lit_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting lit layout"),
            bind_group_layouts: &[Some(&lit_bgl), Some(&instances_bgl)],
            immediate_size: 0,
        });
        let map_wraps = MapWraps::default();
        let lit = |format, depth_write, depth_compare| {
            let (layout, module) = (lit_layout.clone(), lit_mod.clone());
            let wraps = map_wraps.clone();
            LazyPipeline::slow(device, move |device| {
                create_lit_pipeline_spec(
                    device,
                    LitPipelineSpec {
                        layout: &layout,
                        shader: &module,
                        fragment_entry: "fragment",
                        format,
                        depth_write,
                        depth_compare,
                        blend: None,
                        options: wraps.options(),
                    },
                )
            })
        };
        #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
        let blend_ssr_bgl = crate::gpu_layouts::create_blend_ssr_bgl(device);
        #[cfg(feature = "hdr-transparency")]
        let blend_lit_bgl = crate::gpu_layouts::create_blend_lit_bgl(device);
        #[cfg(feature = "hdr-transparency")]
        let blend_pipeline = {
            #[cfg(feature = "ssr")]
            let screen = Some(&blend_ssr_bgl);
            #[cfg(not(feature = "ssr"))]
            let screen = None;
            let blend_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting blend layout"),
                bind_group_layouts: &[Some(&blend_lit_bgl), Some(&instances_bgl), screen],
                immediate_size: 0,
            });
            let (module, wraps) = (lit_mod.clone(), map_wraps.clone());
            LazyPipeline::slow(device, move |device| {
                create_lit_pipeline_spec(
                    device,
                    LitPipelineSpec {
                        layout: &blend_layout,
                        shader: &module,
                        fragment_entry: "blend_fs",
                        format: HDR_FORMAT,
                        depth_write: false,
                        depth_compare: w::CompareFunction::Greater,
                        blend: Some(crate::gpu_layouts::TRANSPARENT_BLEND),
                        options: wraps.options(),
                    },
                )
            })
        };
        let lit_ldr_pipeline = lit(surface_format, true, w::CompareFunction::Greater);
        #[cfg(feature = "hdr")]
        let lit_hdr_pipeline = lit(HDR_FORMAT, false, w::CompareFunction::GreaterEqual);
        #[cfg(feature = "csm")]
        let (
            shadow_uniform,
            shadow_stride,
            shadow_bgl,
            shadow_bg,
            shadow_mod,
            shadow_pipeline,
            shadow_masked,
        ) = {
            let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
            let stride = (size_of::<ShadowViewUniform>() as u32).next_multiple_of(align);
            let buf = uniform_buffer(device, "vela-lighting shadow views", (stride * 8) as u64);
            let bgl = crate::contracts::shadow_depth_contract().create_bind_group_layout(
                device,
                0,
                Some("vela-lighting shadow bgl"),
            );
            let bg = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting shadow bg"),
                layout: &bgl,
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::Buffer(w::BufferBinding {
                        buffer: &buf,
                        offset: 0,
                        size: w::BufferSize::new(size_of::<ShadowViewUniform>() as u64),
                    }),
                }],
            });
            let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting shadow pl"),
                bind_group_layouts: &[Some(&bgl), Some(&instances_bgl)],
                immediate_size: 0,
            });
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::shadow_depth_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting shadow_depth"),
                    SHADOW_DEPTH_SHADER,
                )
            };
            let shadow = |masked| {
                let (layout, module) = (pl.clone(), sm.clone());
                let wraps = map_wraps.clone();
                LazyPipeline::new(device, move |device| {
                    shadow_depth_pipeline(device, &layout, &module, masked, wraps.options())
                })
            };
            let (pipe, masked) = (shadow(false), shadow(true));
            (buf, stride, bgl, bg, sm, pipe, masked)
        };
        #[cfg(feature = "local-shadows")]
        let local_shadows = crate::gpu_local_shadows::LocalShadowGpu::new(device, &shadow_bgl);

        #[cfg(feature = "hdr")]
        let (prepass_uniform, prepass_bgl, prepass_bg, prepass_mod, prepass_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting prepass uniform",
                size_of::<PrepassUniform>() as u64,
            );
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::prepass_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting prepass"),
                    PREPASS_SHADER,
                )
            };
            let bgl = crate::contracts::prepass_contract().create_bind_group_layout(
                device,
                0,
                Some("vela-lighting prepass bgl"),
            );
            let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting prepass pl"),
                bind_group_layouts: &[Some(&bgl), Some(&instances_bgl)],
                immediate_size: 0,
            });
            let pipe = crate::gpu_coverage::PrepassPipelines::new(
                device,
                &pl,
                &sm,
                &map_wraps,
                Default::default(),
            );
            let bg = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting prepass bg"),
                layout: &bgl,
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bgl, bg, sm, pipe)
        };

        let culler = GpuClusterCuller::new(
            device,
            VirtualPipelineLayouts {
                surface_format,
                lit_bgl: &lit_bgl,
                lit_mod: &lit_mod,
                instances_bgl: &instances_bgl,
                map_wraps: &map_wraps,
                #[cfg(feature = "hdr")]
                prepass_bgl: &prepass_bgl,
                #[cfg(feature = "hdr")]
                prepass_mod: &prepass_mod,
                #[cfg(feature = "csm")]
                shadow_bgl: &shadow_bgl,
                #[cfg(feature = "csm")]
                shadow_mod: &shadow_mod,
            },
        );
        let supports_gpu_cull = device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE);

        #[cfg(feature = "hdr")]
        let (resolve_uniform, resolve_bgl, resolve_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting resolve uniform",
                size_of::<ResolveUniform>() as u64,
            );
            let bgl = create_resolve_bgl(device);
            let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting resolve pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::tonemap_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting tonemap"),
                    TONEMAP_SHADER,
                )
            };
            let pipe = LazyPipeline::new(device, move |device| {
                create_resolve_pipeline(device, &pl, &sm, surface_format)
            });
            (buf, bgl, pipe)
        };
        #[cfg(feature = "hdr")]
        let vis_resolve = VisResolveState::new(
            device,
            &lit_bgl,
            &row_bgl,
            &lit_mod,
            surface_format,
            &screen,
        );

        #[cfg(feature = "gtao")]
        let (gtao_uniform, gtao_bgl, gtao_filter_bgl, gtao_pipeline, gtao_filter_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting gtao uniform",
                size_of::<GtaoUniform>() as u64,
            );
            let bgl = create_gtao_bgl(device, false);
            let fbgl = create_gtao_bgl(device, true);
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::gtao_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting gtao"),
                    GTAO_SHADER,
                )
            };
            let p1 = lazy_compute_with_group(device, "vela-lighting gtao_cs", &bgl, &sm, "gtao_cs");
            let p2 = lazy_compute_with_group(
                device,
                "vela-lighting gtao_filter_cs",
                &fbgl,
                &sm,
                "gtao_filter_cs",
            );
            (buf, bgl, fbgl, p1, p2)
        };

        #[cfg(feature = "contact-shadows")]
        let (contact_uniform, contact_bgl, contact_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting contact uniform",
                size_of::<ContactUniform>() as u64,
            );
            let bgl = create_gtao_bgl(device, false);
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::contact_shadows_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting contact"),
                    CONTACT_SHADER,
                )
            };
            let pipe = lazy_compute_with_group(
                device,
                "vela-lighting contact_shadows_cs",
                &bgl,
                &sm,
                "contact_shadows_cs",
            );
            (buf, bgl, pipe)
        };

        #[cfg(feature = "clustered-lights")]
        let (
            grid_uniform,
            lights_buffer,
            lights_capacity,
            cell_headers,
            cell_capacity,
            cell_indices,
            indices_capacity,
            grid_allocator,
            grid_bgl,
            grid_reset_pipeline,
            grid_inject_pipeline,
        ) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting grid uniform",
                size_of::<GridUniform>() as u64,
            );
            let lcap = 1024u32;
            let ccap = 65_536u32;
            let icap = 1_048_576u32;
            let lb = storage_buffer(
                device,
                "vela-lighting local lights",
                (lcap as u64) * size_of::<GpuLocalLight>() as u64,
            );
            let hb = storage_buffer(device, "vela-lighting cell headers", (ccap as u64) * 8);
            let ib = storage_buffer(device, "vela-lighting cell indices", (icap as u64) * 4);
            let ab = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela-lighting grid allocator"),
                size: 16,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bgl = create_grid_bgl(device);
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::light_grid_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting light_grid"),
                    LIGHT_GRID_SHADER,
                )
            };
            let reset = lazy_compute_with_group(
                device,
                "vela-lighting light_grid_reset",
                &bgl,
                &sm,
                "light_grid_reset_cs",
            );
            let inject = lazy_compute_with_group(
                device,
                "vela-lighting light_grid_inject",
                &bgl,
                &sm,
                "light_grid_injection_cs",
            );
            (buf, lb, lcap, hb, ccap, ib, icap, ab, bgl, reset, inject)
        };

        #[cfg(feature = "gtao")]
        let (gtao_bg, gtao_filter_bg) = (
            build_ao_bg(
                device,
                &gtao_bgl,
                &gtao_uniform,
                &screen.depth_view,
                &screen.vis_view,
                &screen.gtao_raw_view,
                None,
            ),
            build_ao_bg(
                device,
                &gtao_filter_bgl,
                &gtao_uniform,
                &screen.depth_view,
                &screen.vis_view,
                &screen.gtao_filtered_view,
                Some(&screen.gtao_raw_view),
            ),
        );

        #[cfg(feature = "contact-shadows")]
        let contact_bg = build_ao_bg(
            device,
            &contact_bgl,
            &contact_uniform,
            &screen.depth_view,
            &screen.vis_view,
            &screen.contact_view,
            None,
        );

        #[cfg(feature = "clustered-lights")]
        let grid_bg = build_grid_bg(
            device,
            &grid_bgl,
            &grid_uniform,
            &lights_buffer,
            &cell_headers,
            &cell_indices,
            &grid_allocator,
        );

        let volumetric = VolumetricGpuState::new(device);

        let mk_lit_bg = |layout: &w::BindGroupLayout| {
            #[cfg(feature = "gtao")]
            let gtao_v = &screen.gtao_filtered_view;
            #[cfg(not(feature = "gtao"))]
            let gtao_v = &fallback.gtao_view;

            #[cfg(feature = "contact-shadows")]
            let contact_v = &screen.contact_view;
            #[cfg(not(feature = "contact-shadows"))]
            let contact_v = &fallback.white_view;

            #[cfg(feature = "clustered-lights")]
            let (lb, hb, ib) = (&lights_buffer, &cell_headers, &cell_indices);
            #[cfg(not(feature = "clustered-lights"))]
            let (lb, hb, ib) = (
                &fallback.dummy_lights,
                &fallback.dummy_headers,
                &fallback.dummy_indices,
            );

            build_lit_bg(LitBindInputs {
                device,
                layout,
                uniform: &lit_uniform,
                shadow_array: &shadow_targets.array_view,
                shadow_sampler: &shadow_sampler,
                gtao_view: gtao_v,
                contact_view: contact_v,
                #[cfg(feature = "ibl")]
                environment: &environment,
                #[cfg(feature = "local-shadows")]
                local_shadows: &local_shadows,
                #[cfg(feature = "spot-cookies")]
                spot_cookies: &fallback.white_array_view,
                linear_sampler: &linear_sampler,
                lights: lb,
                headers: hb,
                indices: ib,
                fog_uniform: &volumetric.fog_ubo,
                lfv_instances: &volumetric.lfv_instances,
                lfv_tiles: &volumetric.lfv_tiles,
                froxel_lut: volumetric.froxel_lut_view(),
                god_rays_view: volumetric.god_rays_view(),
                half_depth_view: volumetric.half_depth_view(),
            })
        };
        let lit_bg = mk_lit_bg(&lit_bgl);
        #[cfg(any(
            feature = "render-deferred-tiled",
            feature = "render-vis-compute",
            feature = "render-vrs-coarse"
        ))]
        let lit_compute_bg = mk_lit_bg(&lit_compute_bgl);

        #[cfg(feature = "hdr")]
        let resolve_bg = {
            #[cfg(feature = "gtao")]
            let gtao_v = &screen.gtao_filtered_view;
            #[cfg(not(feature = "gtao"))]
            let gtao_v = &fallback.gtao_view;

            #[cfg(feature = "contact-shadows")]
            let contact_v = &screen.contact_view;
            #[cfg(not(feature = "contact-shadows"))]
            let contact_v = &fallback.white_view;

            build_resolve_bg(
                device,
                &resolve_bgl,
                &resolve_uniform,
                &screen.hdr_view,
                gtao_v,
                contact_v,
                &linear_sampler,
            )
        };

        let timers = StageTimers::new(device, queue);

        Self {
            device: device.clone(),
            surface_format,
            shadow_targets,
            screen,
            fallback,
            shadow_sampler,
            linear_sampler,
            lit_uniform,
            #[cfg(feature = "transmission-shadows")]
            optical_shadows: OpticalShadows::default(),
            occlusion: supports_gpu_cull.then(|| Occlusion::new(device)),
            culler,
            supports_gpu_cull,
            frame_cam: CullCamera {
                scissor: None,
                clip: glam::Mat4::IDENTITY,
                view: glam::Mat4::IDENTITY,
                proj: glam::Mat4::IDENTITY,
                eye: glam::Vec3::ZERO,
                lod_scale: 1.0,
                near: 0.1,
                is_ortho: false,
                size: [width.max(1), height.max(1)],
            },
            used_legacy_occlusion: false,
            lit_bgl,
            instances_bgl: row_bgl,
            #[cfg(feature = "materials")]
            mesh_bgl: instances_bgl,
            #[cfg(feature = "ibl")]
            environment,
            #[cfg(feature = "local-shadows")]
            local_shadows,
            #[cfg(feature = "spot-cookies")]
            spot_cookies: None,
            #[cfg(feature = "hdr-transparency")]
            blend_pipeline,
            #[cfg(feature = "hdr-transparency")]
            blend_lit_bgl,
            #[cfg(feature = "hdr-transparency")]
            blend_lit_bg: None,
            #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
            blend_ssr_bgl,
            #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
            blend_ssr_bg: None,
            #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
            blend_ssr_key: (0, 0),
            lit_bg,
            map_wraps,
            lit_ldr_pipeline,
            #[cfg(feature = "hdr")]
            lit_hdr_pipeline,
            #[cfg(feature = "csm")]
            shadow_uniform,
            #[cfg(feature = "csm")]
            shadow_stride,
            #[cfg(feature = "csm")]
            shadow_bg,
            #[cfg(feature = "csm")]
            shadow_pipeline,
            #[cfg(feature = "csm")]
            shadow_masked,
            #[cfg(feature = "hdr")]
            prepass_uniform,
            #[cfg(feature = "hdr")]
            prepass_bg,
            #[cfg(feature = "hdr")]
            prepass_pipeline,
            #[cfg(feature = "hdr")]
            resolve_uniform,
            #[cfg(feature = "hdr")]
            resolve_bgl,
            #[cfg(feature = "hdr")]
            resolve_bg,
            #[cfg(feature = "hdr")]
            resolve_pipeline,
            #[cfg(feature = "hdr")]
            vis_resolve,
            #[cfg(feature = "gtao")]
            gtao_uniform,
            #[cfg(feature = "gtao")]
            gtao_bgl,
            #[cfg(feature = "gtao")]
            gtao_filter_bgl,
            #[cfg(feature = "gtao")]
            gtao_bg,
            #[cfg(feature = "gtao")]
            gtao_filter_bg,
            #[cfg(feature = "gtao")]
            gtao_pipeline,
            #[cfg(feature = "gtao")]
            gtao_filter_pipeline,
            #[cfg(feature = "gtao")]
            gtao_spatial_filter: true,
            #[cfg(feature = "gtao")]
            gtao_downsample: 2,
            #[cfg(feature = "contact-shadows")]
            contact_uniform,
            #[cfg(feature = "contact-shadows")]
            contact_bgl,
            #[cfg(feature = "contact-shadows")]
            contact_bg,
            #[cfg(feature = "contact-shadows")]
            contact_pipeline,
            #[cfg(feature = "contact-filter")]
            contact_filter: None,
            #[cfg(feature = "clustered-lights")]
            grid_uniform,
            #[cfg(feature = "clustered-lights")]
            lights_buffer,
            #[cfg(feature = "clustered-lights")]
            lights_capacity,
            #[cfg(feature = "clustered-lights")]
            cell_headers,
            #[cfg(feature = "clustered-lights")]
            cell_capacity,
            #[cfg(feature = "clustered-lights")]
            cell_indices,
            #[cfg(feature = "clustered-lights")]
            indices_capacity,
            #[cfg(feature = "clustered-lights")]
            grid_allocator,
            #[cfg(feature = "clustered-lights")]
            grid_demand: crate::gpu_grid_demand::GridDemand::new(device),
            #[cfg(feature = "clustered-lights")]
            grid_bgl,
            #[cfg(feature = "clustered-lights")]
            grid_bg,
            #[cfg(feature = "clustered-lights")]
            grid_reset_pipeline,
            #[cfg(feature = "clustered-lights")]
            grid_inject_pipeline,
            #[cfg(feature = "clustered-lights")]
            active_grid_dims: [0; 3],
            #[cfg(feature = "clustered-lights")]
            active_local_lights: 0,
            #[cfg(feature = "clustered-lights")]
            uploaded_lights: Vec::with_capacity(lights_capacity as usize),
            active_stages: LightingSettings::compiled_stage_mask(),
            render_method: crate::RenderMethod::default(),
            render_config: crate::RenderMethodConfig::default(),
            render_stats: crate::RenderMethodStats::default(),
            #[cfg(feature = "render-hybrid")]
            hybrid_compute_resolve: false,
            #[cfg(feature = "render-hybrid")]
            discrete_gpu: device.adapter_info().device_type == w::DeviceType::DiscreteGpu,
            #[cfg(any(
                feature = "render-deferred-tiled",
                feature = "render-vis-compute",
                feature = "render-vrs-coarse"
            ))]
            lit_compute_bgl,
            #[cfg(any(
                feature = "render-deferred-tiled",
                feature = "render-vis-compute",
                feature = "render-vrs-coarse"
            ))]
            lit_compute_bg,
            #[cfg(feature = "render-forward-plus")]
            forward_plus: None,
            #[cfg(feature = "render-deferred-tiled")]
            deferred_tiled: None,
            #[cfg(feature = "render-vis-compute")]
            vis_compute: None,
            #[cfg(feature = "render-vrs-coarse")]
            vrs_coarse: None,
            #[cfg(feature = "render-sw-raster")]
            sw_raster: None,
            #[cfg(feature = "render-visibility-true")]
            true_vis: None,
            frame_index: 0,
            temporal_jitter: false,
            volumetric,
            timers,
            #[cfg(feature = "baked-light")]
            baked: std::sync::OnceLock::new(),
            #[cfg(feature = "surface-shader")]
            surface: None,
        }
    }

    pub fn depth_view(&self) -> &w::TextureView {
        &self.screen.depth_view
    }

    pub fn poll_timings(&mut self) -> PassTimings {
        self.timers
            .as_mut()
            .map_or_else(PassTimings::default, StageTimers::poll)
    }

    pub fn poll_occlusion_stats(&mut self) -> OcclusionStats {
        if self.used_legacy_occlusion {
            self.occlusion
                .as_mut()
                .map_or_else(OcclusionStats::default, Occlusion::poll_stats)
        } else if self.supports_gpu_cull {
            self.culler.poll_stats()
        } else {
            OcclusionStats::default()
        }
    }

    /// Resize screen targets, shadow arrays, or light-grid buffers lazily as needed.
    /// Ensure the offscreen linear HDR target is allocated at `(width, height)`
    /// right away (never a 1x1 placeholder) and return its `hdr_generation`.
    #[cfg(feature = "hdr")]
    pub fn prepare_hdr(&mut self, width: u32, height: u32) -> u64 {
        let w = width.max(1);
        let h = height.max(1);
        let mut dirty = false;
        if self.screen.width != w || self.screen.height != h {
            #[cfg(feature = "gtao")]
            let ds = self.gtao_downsample;
            #[cfg(not(feature = "gtao"))]
            let ds = 2u32;
            self.screen = ScreenTargets::new(&self.device, w, h, ds);
            dirty = true;
        }
        #[cfg(feature = "mip-blur")]
        {
            self.vis_resolve.mips = None;
        }
        dirty |= self.screen.set_hdr_scratch(&self.device, true);
        if dirty {
            self.rebuild_bind_groups();
        }
        self.screen.hdr_generation
    }
}

#[path = "gpu_rebind.rs"]
pub mod rebind;
