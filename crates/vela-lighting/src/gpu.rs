//! Multi-stage wgpu 30 lighting renderer supporting additive Cargo features
//! across Stages 1-6 (CSM, static/movable shadow cache, HDR split + prepass,
//! cosine-domain GTAO + bent normals, early-out contact shadows, and Forward+ clusters).

pub use crate::gpu_cull::*;
pub use crate::gpu_layouts::*;
pub use crate::gpu_occlusion::*;
pub use crate::gpu_pyramid::*;
pub use crate::gpu_targets::reverse_z_shadow_sampler;
pub use crate::gpu_volumetric::*;
pub use crate::volumetric_layouts::*;

#[cfg(feature = "clustered-lights")]
use crate::cluster::GpuLocalLight;
use crate::{
    LightingSettings, OcclusionStats, PassTimings,
    gpu_targets::{FallbackResources, ScreenTargets, ShadowTargets},
    gpu_timers::StageTimers,
};
#[cfg(feature = "hdr")]
use crate::{gpu_targets::HDR_FORMAT, gpu_vis::VisResolveState};
use vela_shader::Background;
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
    pub blend_pipeline: w::RenderPipeline,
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
    pub lit_ldr_pipeline: w::RenderPipeline,
    #[cfg(feature = "hdr")]
    pub lit_hdr_pipeline: w::RenderPipeline,
    #[cfg(feature = "csm")]
    pub shadow_uniform: w::Buffer,
    #[cfg(feature = "csm")]
    pub shadow_stride: u32,
    #[cfg(feature = "csm")]
    pub shadow_bg: w::BindGroup,
    #[cfg(feature = "csm")]
    pub shadow_pipeline: w::RenderPipeline,
    #[cfg(feature = "csm")]
    pub shadow_masked: w::RenderPipeline,
    #[cfg(feature = "hdr")]
    pub prepass_uniform: w::Buffer,
    #[cfg(feature = "hdr")]
    pub prepass_bg: w::BindGroup,
    #[cfg(feature = "hdr")]
    pub prepass_pipeline: w::RenderPipeline,
    #[cfg(feature = "hdr")]
    pub resolve_uniform: w::Buffer,
    #[cfg(feature = "hdr")]
    pub resolve_bgl: w::BindGroupLayout,
    #[cfg(feature = "hdr")]
    pub resolve_bg: w::BindGroup,
    #[cfg(feature = "hdr")]
    pub resolve_pipeline: w::RenderPipeline,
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
    pub gtao_pipeline: w::ComputePipeline,
    #[cfg(feature = "gtao")]
    pub gtao_filter_pipeline: w::ComputePipeline,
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
    pub contact_pipeline: w::ComputePipeline,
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
    pub grid_bgl: w::BindGroupLayout,
    #[cfg(feature = "clustered-lights")]
    pub grid_bg: w::BindGroup,
    #[cfg(feature = "clustered-lights")]
    pub grid_reset_pipeline: w::ComputePipeline,
    #[cfg(feature = "clustered-lights")]
    pub grid_inject_pipeline: w::ComputePipeline,
    #[cfg(feature = "clustered-lights")]
    pub active_grid_dims: [u32; 3],
    #[cfg(feature = "clustered-lights")]
    pub active_local_lights: u32,
    #[cfg(feature = "clustered-lights")]
    pub uploaded_lights: Vec<GpuLocalLight>,
    pub active_stages: u32,
    pub frame_index: u32,
    /// Rotate GTAO, contact and shaft samples only when the caller accumulates frames.
    /// Without temporal filtering this makes stationary foliage shimmer.
    pub temporal_jitter: bool,
    pub volumetric: VolumetricGpuState,
    pub timers: Option<StageTimers>,
}

impl LitRenderer {
    pub fn new(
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
        let environment = crate::gpu_ibl::Environment::new(device, 1);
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
        // Every pipeline whose fragment stage is the lighting model costs the driver
        // most of a second. They compile side by side while the rest is set up.
        let lit_job = |format, depth_write, depth_compare, blend| {
            let (device, layout, module) = (device.clone(), lit_layout.clone(), lit_mod.clone());
            Background::spawn(move || {
                create_lit_pipeline(
                    &device,
                    &layout,
                    &module,
                    format,
                    depth_write,
                    depth_compare,
                    blend,
                )
            })
        };
        #[cfg(feature = "hdr-transparency")]
        let blend_pipeline = lit_job(
            HDR_FORMAT,
            false,
            w::CompareFunction::Greater,
            Some(w::BlendState::ALPHA_BLENDING),
        );
        let lit_ldr_pipeline = lit_job(surface_format, true, w::CompareFunction::Greater, None);
        #[cfg(feature = "hdr")]
        let lit_hdr_pipeline = lit_job(HDR_FORMAT, false, w::CompareFunction::GreaterEqual, None);
        #[cfg(feature = "hdr")]
        let (vis_resolve_bgl, vis_resolve_pipeline) = {
            let bgl = crate::gpu_vis::create_vis_resolve_bgl(device);
            let (device, lit_bgl, instances_bgl, vis_bgl, module) = (
                device.clone(),
                lit_bgl.clone(),
                row_bgl.clone(),
                bgl.clone(),
                lit_mod.clone(),
            );
            let pipeline = Background::spawn(move || {
                crate::gpu_vis::create_vis_resolve_pipeline(
                    &device,
                    &lit_bgl,
                    &instances_bgl,
                    &vis_bgl,
                    &module,
                    surface_format,
                )
            });
            (bgl, pipeline)
        };

        #[cfg(feature = "csm")]
        let (shadow_uniform, shadow_stride, shadow_bgl, shadow_bg, shadow_pipeline, shadow_masked) = {
            let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
            let stride = (size_of::<ShadowViewUniform>() as u32).next_multiple_of(align);
            let buf = uniform_buffer(device, "vela-lighting shadow views", (stride * 8) as u64);
            let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("vela-lighting shadow bgl"),
                entries: &[w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: w::BufferSize::new(size_of::<ShadowViewUniform>() as u64),
                    },
                    count: None,
                }],
            });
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
            let pipe = create_shadow_pipeline(device, &pl, &sm);
            let masked = shadow_depth_pipeline(device, &pl, &sm, true);
            (buf, stride, bgl, bg, pipe, masked)
        };
        #[cfg(feature = "local-shadows")]
        let local_shadows = crate::gpu_local_shadows::LocalShadowGpu::new(device, &shadow_bgl);

        #[cfg(feature = "hdr")]
        let (prepass_uniform, prepass_bgl, prepass_bg, prepass_pipeline) = {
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
            let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("vela-lighting prepass bgl"),
                entries: &[w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting prepass pl"),
                bind_group_layouts: &[Some(&bgl), Some(&instances_bgl)],
                immediate_size: 0,
            });
            let pipe = create_prepass_pipeline(device, &pl, &sm);
            let bg = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting prepass bg"),
                layout: &bgl,
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bgl, bg, pipe)
        };

        let culler = GpuClusterCuller::new(
            device,
            VirtualPipelineLayouts {
                surface_format,
                lit_bgl: &lit_bgl,
                instances_bgl: &instances_bgl,
                #[cfg(feature = "hdr")]
                prepass_bgl: &prepass_bgl,
                #[cfg(feature = "csm")]
                shadow_bgl: &shadow_bgl,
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
            let pipe = create_resolve_pipeline(device, &pl, &sm, surface_format);
            (buf, bgl, pipe)
        };
        #[cfg(feature = "hdr")]
        let vis_resolve = VisResolveState::with_pipeline(
            device,
            &row_bgl,
            &lit_mod,
            &screen,
            vis_resolve_bgl,
            vis_resolve_pipeline.finish(),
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
            let p1 = create_compute_pipeline(device, "vela-lighting gtao_cs", &bgl, &sm, "gtao_cs");
            let p2 = create_compute_pipeline(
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
            let pipe = create_compute_pipeline(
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
            let ab = storage_buffer(device, "vela-lighting grid allocator", 16);
            let bgl = create_grid_bgl(device);
            // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::light_grid_contract().
            let sm = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting light_grid"),
                    LIGHT_GRID_SHADER,
                )
            };
            let reset = create_compute_pipeline(
                device,
                "vela-lighting light_grid_reset",
                &bgl,
                &sm,
                "light_grid_reset_cs",
            );
            let inject = create_compute_pipeline(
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

        let lit_bg = {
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

            #[cfg(feature = "shadow-cache")]
            let static_arr = &shadow_targets.static_array_view;
            #[cfg(not(feature = "shadow-cache"))]
            let static_arr = &shadow_targets.active_array_view;

            build_lit_bg(LitBindInputs {
                device,
                layout: &lit_bgl,
                uniform: &lit_uniform,
                shadow_array: &shadow_targets.active_array_view,
                static_shadow_array: static_arr,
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
            blend_pipeline: blend_pipeline.finish(),
            lit_bg,
            lit_ldr_pipeline: lit_ldr_pipeline.finish(),
            #[cfg(feature = "hdr")]
            lit_hdr_pipeline: lit_hdr_pipeline.finish(),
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
            frame_index: 0,
            temporal_jitter: false,
            volumetric,
            timers,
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

    pub fn ensure_targets(&mut self, inputs: &FrameInputs<'_>) {
        let mut dirty = false;
        let w = inputs.width.max(1);
        let h = inputs.height.max(1);

        #[cfg(feature = "gtao")]
        let ds = inputs.settings.gtao.downsample_factor.clamp(1, 2);
        #[cfg(not(feature = "gtao"))]
        let ds = 2u32;

        #[cfg(feature = "gtao")]
        let ds_changed = self.gtao_downsample != ds
            || self.gtao_spatial_filter != inputs.settings.gtao.spatial_filter;
        #[cfg(not(feature = "gtao"))]
        let ds_changed = false;

        if self.screen.width != w || self.screen.height != h || ds_changed {
            self.screen = ScreenTargets::new(&self.device, w, h, ds);
            #[cfg(feature = "gtao")]
            {
                self.gtao_downsample = ds;
                self.gtao_spatial_filter = inputs.settings.gtao.spatial_filter;
            }
            dirty = true;
        }

        #[cfg(feature = "hdr")]
        {
            let settings = &inputs.settings;
            let hdr_on = settings.hdr.enabled && settings.stage_enabled(crate::STAGE_HDR);
            let hdr_scratch = hdr_on
                && (settings.hdr.linear_output
                    || (settings.hdr.edge_aa && settings.debug_view == crate::DebugView::Lit));
            #[cfg(feature = "mip-blur")]
            let mip_levels = crate::gpu_mip_blur::required_mip_levels(hdr_on, settings, w, h);
            #[cfg(not(feature = "mip-blur"))]
            let mip_levels = 0u32;
            if mip_levels == 0 {
                dirty |= self.screen.set_hdr_scratch(&self.device, hdr_scratch);
                #[cfg(feature = "mip-blur")]
                {
                    self.vis_resolve.mips = None;
                }
            }
            #[cfg(feature = "mip-blur")]
            if mip_levels > 0
                && (self.screen.set_mip_scratch_levels(&self.device, mip_levels)
                    || self.vis_resolve.mips.is_none())
            {
                use crate::gpu_mip_blur::MipPass;
                if let Some(mips) = &mut self.vis_resolve.mips {
                    mips.rebind(&self.device, &self.screen);
                } else {
                    self.vis_resolve.mips = Some(MipPass::new(&self.device, &self.screen));
                }
                dirty = true;
            }
        }

        #[cfg(feature = "csm")]
        {
            let target_shadow = if inputs.settings.stage_enabled(crate::STAGE_CSM) {
                inputs.settings.csm.shadow_size.max(1)
            } else {
                1
            };
            if self.shadow_targets.size != target_shadow {
                self.shadow_targets = ShadowTargets::new(&self.device, target_shadow);
                dirty = true;
            }
        }

        #[cfg(feature = "clustered-lights")]
        {
            let limits = self.device.limits();
            let storage_limit = limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
            let max_lights = ((storage_limit / size_of::<GpuLocalLight>() as u64) as u32).max(1);
            let need_lights = (inputs.local_lights.len() as u32).clamp(1, max_lights);
            if need_lights > self.lights_capacity {
                self.lights_capacity = need_lights
                    .checked_next_power_of_two()
                    .unwrap_or(max_lights)
                    .min(max_lights);
                self.lights_buffer = storage_buffer(
                    &self.device,
                    "vela-lighting local lights",
                    (self.lights_capacity as u64) * size_of::<GpuLocalLight>() as u64,
                );
                self.uploaded_lights.clear();
                dirty = true;
            }
            let max_cells = ((storage_limit / 8) as u32).max(1);
            let need_cells = inputs
                .settings
                .light_grid
                .total_cells(w, h)
                .clamp(1, max_cells);
            if need_cells > self.cell_capacity {
                self.cell_capacity = need_cells
                    .checked_next_power_of_two()
                    .unwrap_or(max_cells)
                    .min(max_cells);
                self.cell_headers = storage_buffer(
                    &self.device,
                    "vela-lighting cell headers",
                    (self.cell_capacity as u64) * 8,
                );
                dirty = true;
            }
            let max_entries = ((storage_limit / 4) as u32).max(1);
            let need_entries = inputs
                .settings
                .light_grid
                .max_culled_entries
                .clamp(1024.min(max_entries), max_entries);
            if need_entries > self.indices_capacity {
                self.indices_capacity = need_entries
                    .checked_next_power_of_two()
                    .unwrap_or(max_entries)
                    .min(max_entries);
                self.cell_indices = storage_buffer(
                    &self.device,
                    "vela-lighting cell indices",
                    (self.indices_capacity as u64) * 4,
                );
                dirty = true;
            }
        }

        let vol_mask = inputs.settings.stages & LightingSettings::compiled_stage_mask();
        let shared_pyr = self.occlusion.is_some();
        if let Some(occ) = &mut self.occlusion
            && (vol_mask & (crate::STAGE_GOD_RAYS | crate::STAGE_FROXEL_FOG)) != 0
        {
            let ext = [w, h];
            if occ.pyramid.source != ext || occ.pyramid.texture.is_none() {
                occ.pyramid.resize(&self.device, ext);
                dirty = true;
            }
        }
        if self
            .volumetric
            .ensure_resources(&self.device, inputs, vol_mask, shared_pyr)
        {
            dirty = true;
        }

        if dirty {
            self.rebuild_bind_groups();
        }
    }
}

#[path = "gpu_rebind.rs"]
pub mod rebind;
