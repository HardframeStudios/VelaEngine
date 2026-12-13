//! Multi-stage wgpu 30 lighting renderer supporting additive Cargo features
//! across Stages 1-6 (CSM, static/movable shadow cache, HDR split + prepass,
//! cosine-domain GTAO + bent normals, early-out contact shadows, and Forward+ clusters).

pub use crate::gpu_layouts::*;

#[cfg(feature = "clustered-lights")]
use crate::STAGE_CLUSTERED_LIGHTS;
#[cfg(feature = "csm")]
use crate::STAGE_CSM;
#[cfg(feature = "shadow-cache")]
use crate::STAGE_SHADOW_CACHE;
#[cfg(feature = "clustered-lights")]
use crate::cluster::GpuLocalLight;
#[cfg(feature = "hdr")]
use crate::gpu_targets::HDR_FORMAT;
use crate::{
    LightingSettings, PassTimings, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO, STAGE_HDR,
    gpu_targets::{FallbackResources, ScreenTargets, ShadowTargets},
    gpu_timers::StageTimers,
};
use glam::{Mat4, Vec3};
use wgpu as w;

/// Multi-stage GPU renderer implementing Stages 1-6 via additive Cargo features.
pub struct LitRenderer {
    pub device: w::Device,
    pub surface_format: w::TextureFormat,
    pub shadow_targets: ShadowTargets,
    pub screen: ScreenTargets,
    pub fallback: FallbackResources,
    pub shadow_sampler: w::Sampler,
    pub linear_sampler: w::Sampler,
    pub lit_uniform: w::Buffer,
    pub lit_bgl: w::BindGroupLayout,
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
    pub active_stages: u32,
    pub frame_index: u32,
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
        let shadow_sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting shadow cmp"),
            compare: Some(w::CompareFunction::GreaterEqual),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting linear"),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });

        let lit_uniform = uniform_buffer(
            device,
            "vela-lighting lit uniform",
            size_of::<LitFrameUniform>() as u64,
        );
        let lit_bgl = create_lit_bgl(device);
        let lit_mod = shader_module(device, "vela-lighting forward_lit", FORWARD_LIT_SHADER);
        let lit_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting lit layout"),
            bind_group_layouts: &[Some(&lit_bgl)],
            immediate_size: 0,
        });
        let lit_ldr_pipeline = create_lit_pipeline(
            device,
            &lit_layout,
            &lit_mod,
            surface_format,
            true,
            w::CompareFunction::Greater,
        );
        #[cfg(feature = "hdr")]
        let lit_hdr_pipeline = create_lit_pipeline(
            device,
            &lit_layout,
            &lit_mod,
            HDR_FORMAT,
            false,
            w::CompareFunction::GreaterEqual,
        );

        #[cfg(feature = "csm")]
        let (shadow_uniform, shadow_stride, shadow_bg, shadow_pipeline) = {
            let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
            let stride = (size_of::<ShadowViewUniform>() as u32).next_multiple_of(align);
            let buf = uniform_buffer(device, "vela-lighting shadow views", (stride * 4) as u64);
            let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("vela-lighting shadow bgl"),
                entries: &[w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX,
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
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let sm = shader_module(device, "vela-lighting shadow_depth", SHADOW_DEPTH_SHADER);
            let pipe = create_shadow_pipeline(device, &pl, &sm);
            (buf, stride, bg, pipe)
        };

        #[cfg(feature = "hdr")]
        let (prepass_uniform, prepass_bg, prepass_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting prepass uniform",
                size_of::<PrepassUniform>() as u64,
            );
            let sm = shader_module(device, "vela-lighting prepass", PREPASS_SHADER);
            let pipe = create_prepass_pipeline(device, &sm);
            let bg = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting prepass bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg, pipe)
        };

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
            let sm = shader_module(device, "vela-lighting tonemap", TONEMAP_SHADER);
            let pipe = create_resolve_pipeline(device, &pl, &sm, surface_format);
            (buf, bgl, pipe)
        };

        #[cfg(feature = "gtao")]
        let (gtao_uniform, gtao_bgl, gtao_filter_bgl, gtao_pipeline, gtao_filter_pipeline) = {
            let buf = uniform_buffer(
                device,
                "vela-lighting gtao uniform",
                size_of::<GtaoUniform>() as u64,
            );
            let bgl = create_gtao_bgl(device, false);
            let fbgl = create_gtao_bgl(device, true);
            let sm = shader_module(device, "vela-lighting gtao", GTAO_SHADER);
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
            let sm = shader_module(device, "vela-lighting contact", CONTACT_SHADER);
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
            let sm = shader_module(device, "vela-lighting light_grid", LIGHT_GRID_SHADER);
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
                &screen.normal_view,
                &screen.gtao_raw_view,
                None,
            ),
            build_ao_bg(
                device,
                &gtao_filter_bgl,
                &gtao_uniform,
                &screen.depth_view,
                &screen.normal_view,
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
            &screen.normal_view,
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
                linear_sampler: &linear_sampler,
                lights: lb,
                headers: hb,
                indices: ib,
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
            lit_bgl,
            lit_bg,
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
            active_stages: LightingSettings::compiled_stage_mask(),
            frame_index: 0,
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

    pub fn rebuild_bind_groups(&mut self) {
        #[cfg(feature = "gtao")]
        {
            self.gtao_bg = build_ao_bg(
                &self.device,
                &self.gtao_bgl,
                &self.gtao_uniform,
                &self.screen.depth_view,
                &self.screen.normal_view,
                &self.screen.gtao_raw_view,
                None,
            );
            self.gtao_filter_bg = build_ao_bg(
                &self.device,
                &self.gtao_filter_bgl,
                &self.gtao_uniform,
                &self.screen.depth_view,
                &self.screen.normal_view,
                &self.screen.gtao_filtered_view,
                Some(&self.screen.gtao_raw_view),
            );
        }
        #[cfg(feature = "contact-shadows")]
        {
            self.contact_bg = build_ao_bg(
                &self.device,
                &self.contact_bgl,
                &self.contact_uniform,
                &self.screen.depth_view,
                &self.screen.normal_view,
                &self.screen.contact_view,
                None,
            );
        }
        #[cfg(feature = "clustered-lights")]
        {
            self.grid_bg = build_grid_bg(
                &self.device,
                &self.grid_bgl,
                &self.grid_uniform,
                &self.lights_buffer,
                &self.cell_headers,
                &self.cell_indices,
                &self.grid_allocator,
            );
        }

        #[cfg(feature = "gtao")]
        let gtao_v = if self.gtao_spatial_filter {
            &self.screen.gtao_filtered_view
        } else {
            &self.screen.gtao_raw_view
        };
        #[cfg(not(feature = "gtao"))]
        let gtao_v = &self.fallback.gtao_view;

        #[cfg(feature = "contact-shadows")]
        let contact_v = &self.screen.contact_view;
        #[cfg(not(feature = "contact-shadows"))]
        let contact_v = &self.fallback.white_view;

        #[cfg(feature = "clustered-lights")]
        let (lb, hb, ib) = (&self.lights_buffer, &self.cell_headers, &self.cell_indices);
        #[cfg(not(feature = "clustered-lights"))]
        let (lb, hb, ib) = (
            &self.fallback.dummy_lights,
            &self.fallback.dummy_headers,
            &self.fallback.dummy_indices,
        );

        #[cfg(feature = "shadow-cache")]
        let static_arr = &self.shadow_targets.static_array_view;
        #[cfg(not(feature = "shadow-cache"))]
        let static_arr = &self.shadow_targets.active_array_view;

        self.lit_bg = build_lit_bg(LitBindInputs {
            device: &self.device,
            layout: &self.lit_bgl,
            uniform: &self.lit_uniform,
            shadow_array: &self.shadow_targets.active_array_view,
            static_shadow_array: static_arr,
            shadow_sampler: &self.shadow_sampler,
            gtao_view: gtao_v,
            contact_view: contact_v,
            linear_sampler: &self.linear_sampler,
            lights: lb,
            headers: hb,
            indices: ib,
        });

        #[cfg(feature = "hdr")]
        {
            self.resolve_bg = build_resolve_bg(
                &self.device,
                &self.resolve_bgl,
                &self.resolve_uniform,
                &self.screen.hdr_view,
                gtao_v,
                contact_v,
                &self.linear_sampler,
            );
        }
    }

    /// Resize screen targets, shadow arrays, or light-grid buffers lazily as needed.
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

        #[cfg(feature = "csm")]
        {
            let target_shadow = inputs.settings.csm.shadow_size.max(1);
            if self.shadow_targets.size != target_shadow {
                self.shadow_targets = ShadowTargets::new(&self.device, target_shadow);
                dirty = true;
            }
        }

        #[cfg(feature = "clustered-lights")]
        {
            let need_lights = (inputs.local_lights.len() as u32).max(1);
            if need_lights > self.lights_capacity {
                self.lights_capacity = need_lights.next_power_of_two();
                self.lights_buffer = storage_buffer(
                    &self.device,
                    "vela-lighting local lights",
                    (self.lights_capacity as u64) * size_of::<GpuLocalLight>() as u64,
                );
                dirty = true;
            }
            let need_cells = inputs.settings.light_grid.total_cells(w, h).max(1);
            if need_cells > self.cell_capacity {
                self.cell_capacity = need_cells.next_power_of_two();
                self.cell_headers = storage_buffer(
                    &self.device,
                    "vela-lighting cell headers",
                    (self.cell_capacity as u64) * 8,
                );
                dirty = true;
            }
            let need_entries = inputs.settings.light_grid.max_culled_entries.max(1024);
            if need_entries > self.indices_capacity {
                self.indices_capacity = need_entries.next_power_of_two();
                self.cell_indices = storage_buffer(
                    &self.device,
                    "vela-lighting cell indices",
                    (self.indices_capacity as u64) * 4,
                );
                dirty = true;
            }
        }

        if dirty {
            self.rebuild_bind_groups();
        }
    }

    /// Upload all per-frame uniforms and local light buffers to the GPU queue.
    pub fn upload_frame(&mut self, queue: &w::Queue, inputs: &FrameInputs<'_>) {
        self.ensure_targets(inputs);
        self.frame_index = self.frame_index.wrapping_add(1);

        let s = &inputs.settings;
        let hdr_on = cfg!(feature = "hdr") && s.stage_enabled(STAGE_HDR);
        let mut mask = s.stages & LightingSettings::compiled_stage_mask();
        if !hdr_on {
            mask &= !(STAGE_HDR | STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);
        }
        #[cfg(feature = "csm")]
        if inputs.cascades.is_none() {
            mask &= !STAGE_CSM;
        }
        #[cfg(feature = "shadow-cache")]
        if !s.cache.enabled || (mask & STAGE_CSM) == 0 {
            mask &= !STAGE_SHADOW_CACHE;
        }
        #[cfg(feature = "gtao")]
        if !s.gtao.enabled {
            mask &= !(STAGE_GTAO | STAGE_BENT_NORMAL);
        } else if !s.gtao.bent_normals {
            mask &= !STAGE_BENT_NORMAL;
        }
        #[cfg(feature = "contact-shadows")]
        if !s.contact.enabled {
            mask &= !STAGE_CONTACT_SHADOWS;
        }
        #[cfg(feature = "clustered-lights")]
        if !s.light_grid.enabled || inputs.local_lights.is_empty() {
            mask &= !STAGE_CLUSTERED_LIGHTS;
        }
        self.active_stages = mask;

        let cam = &inputs.camera;
        let view_mat = Mat4::from(cam.view);
        let clip = cam.projection * view_mat;
        let inv_fx = 1.0 / cam.projection.x_axis.x.abs().max(1e-6);
        let inv_fy = 1.0 / cam.projection.y_axis.y.abs().max(1e-6);
        let _ = inv_fy;
        let sun_dir = inputs.sun.direction.try_normalize().unwrap_or(Vec3::Y);
        let w = inputs.width.max(1) as f32;
        let h = inputs.height.max(1) as f32;
        let parallel_vec = if cam.orthographic {
            (-cam.forward).extend(1.0).to_array()
        } else {
            [0.0; 4]
        };

        let mut lit = LitFrameUniform {
            clip: clip.to_cols_array_2d(),
            cascade_vp: [Mat4::IDENTITY.to_cols_array_2d(); 4],
            cascade_end: [f32::MAX; 4],
            cascade_fade_plane: [f32::MAX; 4],
            cascade_fade_inv: [0.0; 4],
            cascade_texel: [0.01; 4],
            view_z_row: (-view_mat.row(2)).to_array(),
            eye: cam.eye.extend(s.exposure.max(0.01)).to_array(),
            parallel: parallel_vec,
            sun: sun_dir.extend(inputs.sun.source_radius).to_array(),
            radiance: inputs
                .sun
                .radiance
                .extend(1.0 / self.shadow_targets.size.max(1) as f32)
                .to_array(),
            sky: inputs.sun.sky.extend(0.003).to_array(),
            ground: inputs.sun.ground.extend(1.25).to_array(),
            shadow_tuning: [0.00035, 1.4, inv_fx, self.shadow_targets.size.max(1) as f32],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            z_params: [1.0, 1.0, 4.0, 0.0],
            grid_dims: [0, 0, 1, 5],
            flags: [
                mask,
                0,
                s.debug_view.as_u32(),
                u32::from(inputs.cache_hit_mask) | (u32::from(inputs.movable_cascade_mask) << 8),
            ],
        };
        lit.flags[0] = mask;

        #[cfg(feature = "csm")]
        if let Some(cascades) = inputs.cascades {
            let count = cascades.count.min(4);
            lit.flags[1] = count as u32;
            lit.sky[3] = s.csm.normal_bias;
            lit.ground[3] = s.csm.texel_normal_bias;
            lit.shadow_tuning[0] = s.csm.receiver_depth_bias;
            lit.shadow_tuning[1] = s.csm.pcf_radius_texels;
            for i in 0..count {
                let sl = &cascades.slices[i];
                lit.cascade_vp[i] = sl.view_projection.to_cols_array_2d();
                lit.cascade_end[i] = sl.raw_far;
                lit.cascade_fade_plane[i] = sl.fade_plane;
                lit.cascade_fade_inv[i] = if sl.fade_length > 1e-4 {
                    1.0 / sl.fade_length
                } else {
                    0.0
                };
                lit.cascade_texel[i] = sl.texel_size;
                let sv = ShadowViewUniform {
                    clip: sl.view_projection.to_cols_array_2d(),
                };
                queue.write_buffer(
                    &self.shadow_uniform,
                    (i as u32 * self.shadow_stride) as u64,
                    bytemuck::bytes_of(&sv),
                );
            }
        }

        #[cfg(feature = "clustered-lights")]
        {
            let dims = s.light_grid.grid_dims(inputs.width, inputs.height);
            let zp = s.light_grid.z_params(cam.far);
            lit.z_params = [zp.x, zp.y, zp.z, 0.0];
            lit.grid_dims = [
                dims[0],
                dims[1],
                dims[2],
                s.light_grid.pixel_size_shift.clamp(4, 6),
            ];
            self.active_grid_dims = dims;
            self.active_local_lights = inputs.local_lights.len() as u32;
            if !inputs.local_lights.is_empty() {
                queue.write_buffer(
                    &self.lights_buffer,
                    0,
                    bytemuck::cast_slice(inputs.local_lights),
                );
            }
            let gu = GridUniform {
                view_rot_x: view_mat.row(0).to_array(),
                view_rot_y: view_mat.row(1).to_array(),
                view_rot_z: view_mat.row(2).to_array(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                z_params: [zp.x, zp.y, zp.z, if cam.orthographic { 1.0 } else { 0.0 }],
                grid_dims: lit.grid_dims,
                counts: [
                    self.active_local_lights,
                    s.light_grid.max_lights_per_cell.clamp(1, 256),
                    self.indices_capacity,
                    0,
                ],
            };
            queue.write_buffer(&self.grid_uniform, 0, bytemuck::bytes_of(&gu));
        }

        queue.write_buffer(&self.lit_uniform, 0, bytemuck::bytes_of(&lit));

        #[cfg(feature = "hdr")]
        if hdr_on {
            let pu = PrepassUniform {
                clip: clip.to_cols_array_2d(),
                eye: cam.eye.extend(0.0).to_array(),
                parallel: parallel_vec,
            };
            queue.write_buffer(&self.prepass_uniform, 0, bytemuck::bytes_of(&pu));
            let ru = ResolveUniform {
                exposure: s.exposure.max(0.01),
                debug_view: s.debug_view.as_u32(),
                stage_mask: mask,
                pad: 0,
            };
            queue.write_buffer(&self.resolve_uniform, 0, bytemuck::bytes_of(&ru));
        }

        #[cfg(feature = "gtao")]
        if (mask & STAGE_GTAO) != 0 {
            let inv_view = Mat4::from(cam.view.inverse());
            let gu = GtaoUniform {
                view_rot_x: view_mat.row(0).to_array(),
                view_rot_y: view_mat.row(1).to_array(),
                view_rot_z: view_mat.row(2).to_array(),
                inv_view_x: inv_view.row(0).to_array(),
                inv_view_y: inv_view.row(1).to_array(),
                inv_view_z: inv_view.row(2).to_array(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [
                    w,
                    h,
                    self.screen.gtao_width as f32,
                    self.screen.gtao_height as f32,
                ],
                tuning: [
                    s.gtao.max_screen_fraction,
                    s.gtao.thickness_fraction,
                    s.gtao.reject_power,
                    if cam.orthographic { 1.0 } else { 0.0 },
                ],
                counts: [
                    s.gtao.slice_count.clamp(1, 8),
                    s.gtao.steps_per_slice.clamp(1, 12),
                    self.gtao_downsample,
                    self.frame_index & 7,
                ],
            };
            queue.write_buffer(&self.gtao_uniform, 0, bytemuck::bytes_of(&gu));
        }

        #[cfg(feature = "contact-shadows")]
        if (mask & STAGE_CONTACT_SHADOWS) != 0 {
            let inv_view = Mat4::from(cam.view.inverse());
            let cu = ContactUniform {
                view_proj: clip.to_cols_array_2d(),
                proj: cam.projection.to_cols_array_2d(),
                inv_view: inv_view.to_cols_array_2d(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                sun_dir: sun_dir
                    .extend(if cam.orthographic { 1.0 } else { 0.0 })
                    .to_array(),
                params: [
                    s.contact.ray_length,
                    if s.contact.world_space_length {
                        1.0
                    } else {
                        0.0
                    },
                    s.contact.compare_tolerance_scale,
                    (self.frame_index & 7) as f32,
                ],
                intensities: [
                    s.contact.casting_intensity,
                    s.contact.non_casting_intensity,
                    s.contact.num_steps.clamp(1, 24) as f32,
                    0.0,
                ],
            };
            queue.write_buffer(&self.contact_uniform, 0, bytemuck::bytes_of(&cu));
        }
    }
}
