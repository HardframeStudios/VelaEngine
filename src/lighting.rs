//! Feature-gated bridge connecting [`vela_lighting`] Stages 1-6 to Vela's
//! [`crate::scene::Scene`], [`crate::view::RenderList`], and shared [`crate::gpu::GpuScene`].

pub use vela_lighting::*;
#[cfg(feature = "gpu")]
#[path = "lighting_runs.rs"]
pub mod material_runs;
#[cfg(feature = "advanced-lighting")]
#[path = "lighting_materials.rs"]
pub mod materials;

#[path = "lighting_extract.rs"]
pub mod extract;
pub use extract::*;
#[cfg(feature = "post")]
#[path = "lighting_motion.rs"]
pub mod motion;
#[cfg(all(feature = "gpu", feature = "csm"))]
#[path = "lighting_shadows.rs"]
pub mod shadows;
#[cfg(all(feature = "gpu", feature = "csm"))]
pub use shadows::*;

#[cfg(feature = "gpu")]
use crate::{
    gpu::{
        BufferTooLarge, GeometryPool, GpuScene, InstanceBuffer, RenderError, SharedGpuScene,
        Stream, lock_scene, wgpu as w,
    },
    view::{Light, RenderList},
};
#[cfg(feature = "gpu")]
use glam::Vec3;

#[cfg(feature = "gpu")]
const _: () = assert!(
    size_of::<crate::geometry::Vertex>() as u64 == vela_lighting::gpu_layouts::VERTEX_STRIDE
);
#[cfg(feature = "gpu")]
const _: () = assert!(
    size_of::<crate::view::Instance>() as u64 == vela_lighting::gpu_layouts::INSTANCE_STRIDE
);

/// High-level GPU lighting pipeline: Vela's shared geometry pool, instance
/// buffer and row streams feeding a [`gpu::LitRenderer`].
#[cfg(feature = "gpu")]
pub struct LightingPipeline {
    pub renderer: gpu::LitRenderer,
    #[cfg(feature = "advanced-lighting")]
    pub materials: materials::LightingMaterials,
    /// Shared GPU geometry pool and persistent instance buffer (shareable with [`crate::gpu::Renderer`]).
    pub scene_gpu: SharedGpuScene,
    /// Group 1 of the mesh pipelines, and the buffer generation it was built for.
    pub instances_group: w::BindGroup,
    pub bound_instances: u64,
    /// Bytes written to the instance buffer during the last `prepare`.
    pub uploaded_bytes: u64,
    /// Reserve the full conservative DAG cut bound for each pass, within device limits.
    /// Useful for dense instancing where fixed scratch budgets can truncate draws.
    pub reserve_dag_leaves: bool,
    pub color: Stream,
    #[cfg(feature = "csm")]
    pub static_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_layer_valid: [bool; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_layers: [MovableLayer; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_layer_nonempty: [bool; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_target_gen: u64,
    #[cfg(feature = "csm")]
    pub movable_update_mask: u8,
    #[cfg(feature = "csm")]
    pub shadow_frame_parity: u64,
    #[cfg(feature = "csm")]
    pub static_idle_frames: [u8; csm::MAX_CASCADES],
    /// Draws of the main, static, movable and combined streams, resolved against the pool.
    pub draws: [Vec<gpu::IndexedDraw>; 13],
    /// Reusable scratch batches for whole-instance batched GPU Hi-Z occlusion.
    pub whole_batches: Vec<gpu::GpuWholeBatch>,
    pub draw_args: Vec<[u32; 5]>,
    pub draw_args_buffer: Option<w::Buffer>,
    pub order: order::FrontToBack,
    /// State of [`LightingPipeline::render`]: its retained view and extractor,
    /// the stages it runs and the angular size of the scene's sun.
    pub list: RenderList,
    pub extractor: SceneLightingExtractor,
    pub settings: LightingSettings,
    #[cfg(feature = "post")]
    pub post: Option<crate::post::PostProcessor>,
    #[cfg(feature = "post")]
    pub motion: motion::MotionHistory,
    /// Elapsed seconds for exposure, glass and flare adaptation.
    #[cfg(feature = "post")]
    pub post_delta_seconds: f32,
    #[cfg(feature = "post")]
    pub post_camera: Option<(u32, crate::scene::Object, u64)>,
    pub sun_radius: f32,
    /// Lazily constructed QAVR sphere-cloud renderer used when a scene has [`crate::cloud::SphereCloud`]s.
    pub cloud: Option<crate::gpu::CloudRenderer>,
    #[cfg(feature = "pipeline-cache")]
    pub alternate_cloud: Option<crate::gpu::CloudRenderer>,
    /// True when [`Self::encode_clouds`] encoded active sphere-cloud draws for the current frame.
    pub cloud_active: bool,
    /// View-projection of the view of the last `prepare`.
    pub frame_clip: glam::Mat4,
}

#[cfg(feature = "gpu")]
impl LightingPipeline {
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        surface_format: w::TextureFormat,
        width: u32,
        height: u32,
        shadow_size: u32,
    ) -> Self {
        Self::with_gpu_scene(
            device,
            queue,
            surface_format,
            width,
            height,
            shadow_size,
            GpuScene::shared(device),
        )
    }

    /// Construct a lighting pipeline sharing an existing [`SharedGpuScene`] with another renderer.
    pub fn with_gpu_scene(
        device: &w::Device,
        queue: &w::Queue,
        surface_format: w::TextureFormat,
        width: u32,
        height: u32,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let renderer =
            gpu::LitRenderer::new(device, queue, surface_format, width, height, shadow_size);
        let (group, bound_instances) = {
            let gpu = lock_scene(&scene_gpu);
            (
                instances_group(device, &renderer, &gpu.instances),
                gpu.instances.generation,
            )
        };
        Self {
            #[cfg(feature = "advanced-lighting")]
            materials: materials::LightingMaterials::new(&renderer),
            instances_group: group,
            bound_instances,
            uploaded_bytes: 0,
            renderer,
            scene_gpu,
            reserve_dag_leaves: false,
            color: Stream::default(),
            #[cfg(feature = "csm")]
            static_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            movable_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            combined_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            movable_layer_valid: [false; csm::MAX_CASCADES],
            #[cfg(feature = "csm")]
            movable_layers: Default::default(),
            #[cfg(feature = "csm")]
            movable_layer_nonempty: [false; csm::MAX_CASCADES],
            #[cfg(feature = "csm")]
            movable_target_gen: 0,
            #[cfg(feature = "csm")]
            movable_update_mask: 0x0F,
            #[cfg(feature = "csm")]
            shadow_frame_parity: 0,
            #[cfg(feature = "csm")]
            static_idle_frames: [0; csm::MAX_CASCADES],
            draws: Default::default(),
            whole_batches: Vec::with_capacity(64),
            draw_args: Vec::with_capacity(1024),
            draw_args_buffer: None,
            order: Default::default(),
            list: RenderList {
                lod_fade: crate::view::lod::DEFAULT_FADE,
                ..RenderList::new()
            },
            extractor: SceneLightingExtractor::new(),
            settings: LightingSettings::default(),
            #[cfg(feature = "post")]
            post: None,
            #[cfg(feature = "post")]
            motion: Default::default(),
            #[cfg(feature = "post")]
            post_delta_seconds: 1.0 / 60.0,
            #[cfg(feature = "post")]
            post_camera: None,
            sun_radius: SunLight::default().source_radius,
            cloud: None,
            #[cfg(feature = "pipeline-cache")]
            alternate_cloud: None,
            cloud_active: false,
            frame_clip: glam::Mat4::IDENTITY,
        }
    }

    /// Install or update a scene-linear chain. Set `post = None` to return
    /// to fused lighting. Debug views and non-HDR frames bypass the chain.
    #[cfg(feature = "post")]
    pub fn enable_post(&mut self, settings: crate::post::PostSettings) -> &mut Self {
        let post = self.post.get_or_insert_with(|| {
            crate::post::PostProcessor::new(
                &self.renderer.device,
                self.renderer.surface_format,
                settings,
            )
        });
        post.settings = settings;
        self
    }

    /// Attach an externally owned [`SharedGpuScene`] so geometry and instances upload once.
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
    }

    /// True when the GPU device supports GPU-driven cluster culling and whole-instance occlusion.
    pub fn supports_gpu_cull(&self) -> bool {
        self.renderer.supports_gpu_cull
    }

    /// Synchronize shadow cache target generation before `SceneLightingExtractor::extract`.
    pub fn sync_shadow_cache(&self, extractor: &mut SceneLightingExtractor) {
        #[cfg(all(feature = "csm", feature = "shadow-cache"))]
        extractor
            .shadow_cache
            .sync_target_generation(self.renderer.shadow_targets.generation);
        #[cfg(not(all(feature = "csm", feature = "shadow-cache")))]
        let _ = extractor;
    }

    /// Capture once, run streaming decisions, then submit with `render_captured`.
    pub fn capture_view(
        &mut self,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        self.list.gpu_clusters = self.supports_gpu_cull();
        self.list.cluster_group = if !self.list.gpu_clusters && self.renderer.occlusion.is_some() {
            crate::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        self.list.capture(
            scene,
            camera,
            target.texture().width(),
            target.texture().height(),
        )?;
        crate::audit::mark("cpu:view");
        Ok(())
    }
    /// Draw the scene into `target` through every stage enabled in `settings` and
    /// submit, like three.js `renderer.render(scene, camera)`.
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        self.render_with(queue, scene, camera, target, |_| {})
    }

    /// [`Self::render`] with a hook that encodes more passes (a HUD, gizmos, a
    /// readback copy) into the frame's command buffer before its one submission.
    /// A second encoder and submission per frame cost more than a small scene.
    pub fn render_with(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        self.capture_view(scene, camera, target)?;
        self.render_captured(queue, scene, camera, target, overlay)
    }
    /// Submit `capture_view`'s list. Do not edit scene transforms between these calls.
    pub fn render_captured(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        self.render_captured_with(queue, scene, camera, target, |_, _| Ok(()), overlay)
    }

    /// Like `render_captured`, with a compute hook after all pool allocations
    /// and before shadow and color draws. Encode each visible `GpuSkin` here;
    /// the temporal pipeline automatically consumes its previous positions.
    pub fn render_captured_with(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
        compute: impl FnOnce(&Self, &mut w::CommandEncoder) -> Result<(), RenderError>,
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        #[cfg(not(feature = "post"))]
        let _ = camera;
        let size = target.texture().size();
        let (width, height) = (size.width, size.height);
        let (list, mut extractor) = (
            std::mem::take(&mut self.list),
            std::mem::take(&mut self.extractor),
        );
        let settings = self.settings;
        #[cfg(feature = "post")]
        let (settings, post_active) = {
            let mut settings = settings;
            let active = self.post.is_some()
                && settings.hdr.enabled
                && settings.stage_enabled(STAGE_HDR)
                && settings.debug_view == DebugView::Lit;
            settings.hdr.linear_output |= active;
            let id = active.then_some((scene.id.get(), camera, scene.origin_generation));
            if self.post_camera != id
                && let Some(post) = &mut self.post
            {
                post.reset_history();
            }
            if !active {
                self.motion.transforms.clear();
            }
            self.post_camera = id;
            (settings, active)
        };
        #[cfg(feature = "post")]
        let mut post_frame = None;
        #[cfg(feature = "temporal-upscaling")]
        let [width, height] = self.scene_extent([width, height], post_active);
        self.sync_shadow_cache(&mut extractor);
        #[cfg(feature = "post")]
        let mut list = list;
        let prepared = (|| -> Result<Light, RenderError> {
            let light = Light::from_scene(scene);
            let default_r = SunLight::default().source_radius;
            let radius = crate::lights::DirectionalLight::primary_from_scene(scene).map_or(
                self.sun_radius,
                |(_, s)| {
                    if (self.sun_radius - default_r).abs() > 1e-6
                        && (s.source_radius - default_r).abs() <= 1e-6
                    {
                        self.sun_radius
                    } else {
                        s.source_radius
                    }
                },
            );
            let sun = sun_from_light(light, radius);
            extractor.extract(scene, &list, sun, &settings, width, height);
            crate::audit::mark("cpu:light");
            #[cfg(feature = "post")]
            if post_active && let Some(post) = &self.post {
                let frame = crate::post::PostFrame {
                    view: glam::Mat4::from(list.view),
                    projection: list.projection,
                    jitter_uv: post.jitter_uv([width, height]),
                    sun_direction: sun.direction,
                    sun_radiance: sun.radiance,
                    sun_radius: sun.angular_radius(settings.fog.sun_angular_radius),
                    exposure: settings.exposure * settings.hdr.exposure,
                    delta_seconds: self.post_delta_seconds,
                };
                // Keep extraction/cascade fitting stable. Only rasterization gets jitter.
                list.projection = crate::post::jitter_projection(frame.projection, frame.jitter_uv);
                list.clip = list.projection * frame.view;
                post_frame = Some(frame);
            }
            self.prepare(queue, &list, &mut extractor, sun, settings, [width, height])?;
            crate::audit::mark("cpu:prepare");
            Ok(light)
        })();
        let mut cloud_res = Ok(());
        if let Ok(light) = prepared {
            let mut encoder = self
                .renderer
                .device
                .create_command_encoder(&Default::default());
            cloud_res = compute(self, &mut encoder).and_then(|()| {
                self.encode_clouds(queue, &mut encoder, &list, light, [width, height])
                    .map_err(RenderError::from)
            });
            if cloud_res.is_ok() {
                #[cfg(feature = "dynamic-resolution")]
                if let Some(timers) = &mut self.renderer.timers {
                    timers.defer_finish = post_active
                        && self
                            .post
                            .as_ref()
                            .is_some_and(|p| p.resolution.view.is_some());
                }
                self.encode_opaque(&mut encoder, target, &mut extractor, scene.background);
                self.draw_clouds(&mut encoder, target);
                #[cfg(feature = "hdr-transparency")]
                self.draw_transparent(&mut encoder, target);
                #[cfg(feature = "post")]
                if let Some(frame) = post_frame {
                    self.encode_post(queue, &mut encoder, scene, &list, target, frame);
                }
                overlay(&mut encoder);
                crate::audit::mark("cpu:record");
                let commands = encoder.finish();
                crate::audit::mark("wgpu:finish");
                queue.submit([commands]);
                crate::audit::mark("wgpu:submit");
            }
        }
        #[cfg(feature = "post")]
        if let Some(frame) = post_frame {
            list.projection = frame.projection;
            list.clip = frame.projection * frame.view;
        }
        (self.list, self.extractor) = (list, extractor);
        prepared.map(|_| ()).and(cloud_res)
    }

    /// Encode QAVR sphere-cloud compute passes when `view` contains [`crate::cloud::SphereCloud`]s.
    /// Zero-cost no-op when `view.has_clouds()` is `false`.
    pub fn encode_clouds(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        view: &RenderList,
        light: Light,
        extent: [u32; 2],
    ) -> Result<(), BufferTooLarge> {
        if !view.has_clouds() {
            self.cloud_active = false;
            return Ok(());
        }
        #[cfg(feature = "hdr")]
        let linear = self.renderer.vis_resolve.linear_output;
        #[cfg(not(feature = "hdr"))]
        let linear = false;
        if self
            .cloud
            .as_ref()
            .is_some_and(|c| c.linear_output != linear)
        {
            #[cfg(feature = "pipeline-cache")]
            std::mem::swap(&mut self.cloud, &mut self.alternate_cloud);
            #[cfg(not(feature = "pipeline-cache"))]
            {
                self.cloud = None;
            }
        }
        let cloud = self.cloud.get_or_insert_with(|| {
            let format = if linear {
                w::TextureFormat::Rgba16Float
            } else {
                self.renderer.surface_format
            };
            let mut cloud = crate::gpu::CloudRenderer::new(&self.renderer.device, format);
            cloud.linear_output = linear;
            cloud
        });
        cloud.encode(
            queue,
            encoder,
            crate::gpu::CloudEncode {
                list: view,
                light,
                width: extent[0],
                height: extent[1],
            },
        )?;
        self.cloud_active = cloud.active_batches > 0;
        Ok(())
    }

    /// Composite previously encoded sphere clouds over `target` using the pipeline's depth buffer.
    pub fn draw_clouds(&self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        if !self.cloud_active {
            return;
        }
        let Some(cloud) = &self.cloud else {
            return;
        };
        #[cfg(feature = "hdr")]
        let target = if cloud.linear_output {
            &self.renderer.screen.hdr_view
        } else {
            target
        };
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting clouds"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: self.renderer.depth_view(),
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        cloud.draw(&mut pass);
    }

    pub fn depth_view(&self) -> &w::TextureView {
        self.renderer.depth_view()
    }

    /// Upload geometry/instance streams and all lighting uniforms for one frame.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        extracted: &mut SceneLightingExtractor,
        sun: SunLight,
        settings: LightingSettings,
        extent: [u32; 2],
    ) -> Result<(), BufferTooLarge> {
        extracted.telemetry.timings = self.renderer.poll_timings();
        extracted.telemetry.occlusion = self.renderer.poll_occlusion_stats();
        let device = self.renderer.device.clone();
        self.frame_clip = view.view_projection();

        let shared = std::sync::Arc::clone(&self.scene_gpu);
        let mut gpu = lock_scene(&shared);
        gpu.pool.release_dead();
        gpu.pool.tick_streaming(&device, queue);
        gpu.instances
            .upload_scattered(&device, queue, &view.table)?;
        self.uploaded_bytes = gpu.instances.uploaded_bytes;
        if self.bound_instances != gpu.instances.generation {
            self.instances_group = instances_group(&device, &self.renderer, &gpu.instances);
            self.bound_instances = gpu.instances.generation;
        }
        {
            let input = crate::gpu::StreamInput::from(view);
            // Blended draws address their instance by its place in the view.
            #[cfg(feature = "hdr-transparency")]
            let fixed = self.materials.has_blend;
            #[cfg(not(feature = "hdr-transparency"))]
            let fixed = false;
            if fixed {
                self.color.upload(&device, queue, input, &mut gpu.pool)?;
            } else {
                let rows = self.order.sort(view, &input);
                let input = crate::gpu::StreamInput { rows, ..input };
                self.color.upload(&device, queue, input, &mut gpu.pool)?;
                let (draws, bounds) = (&mut self.color.draws, &mut self.color.draw_bounds);
                self.order.sort_draws(view, draws, bounds);
            }
        }

        #[cfg(feature = "csm")]
        let csm_state =
            self.upload_csm_streams(&device, queue, &mut gpu.pool, extracted, &settings)?;

        #[cfg(feature = "shadow-cache")]
        let hit_mask = extracted.cache_plan.hit_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let hit_mask = 0u8;

        #[cfg(feature = "advanced-lighting")]
        let settings = self
            .materials
            .prepare(&self.renderer, queue, &mut gpu, view, settings)?;
        let proj = view.projection_matrix();
        let eff_lod_px = if view.lod_pixels > 0.0 {
            view.lod_pixels
        } else {
            0.05
        };
        let lod_fade = if view.lod_pixels > 0. {
            view.fade_width()
        } else {
            0.
        };
        let main_lod_scale = crate::view::lod::dag_demand_scale(
            (extent[1].max(1) as f32 * 0.5 * proj.y_axis.y.abs()) / eff_lod_px,
            lod_fade,
        );
        let main_eye = view.parallel().map_or_else(|| view.eye(), |d| -d);
        let immediate = matches!(
            gpu.pool.policy,
            crate::streaming::StreamingPolicy::Immediate
        );
        let ds = &view.table.double_sided;
        let main_hint = crate::gpu::DagCameraHint {
            eye: main_eye,
            lod_scale: main_lod_scale,
            lod_fade,
            is_ortho: view.parallel().is_some(),
            immediate,
            instances: &view.table.instances,
        };
        self.color
            .resolve_clusters_with_camera(&device, queue, &gpu.pool, ds, Some(main_hint));
        #[cfg(feature = "csm")]
        if let Some(cascades) = &extracted.cascades {
            self.resolve_csm_clusters(
                ShadowResolveCtx {
                    device: &device,
                    queue,
                    pool: &gpu.pool,
                    view,
                    cascades,
                    sun,
                },
                &csm_state,
            );
        }

        // A hit still contains the previous cut. A freshly rendered layer
        // must not be promoted while an admitted page is only partially visible.
        #[cfg(feature = "shadow-cache")]
        if csm_state.caching
            && !matches!(
                gpu.pool.policy,
                crate::streaming::StreamingPolicy::Immediate
            )
        {
            for (i, entry) in extracted
                .shadow_cache
                .entries
                .iter_mut()
                .take(csm_state.count)
                .enumerate()
            {
                match shadow_page_state(&gpu.pool, &self.static_streams[i], csm_state.lod_fade) {
                    ShadowPageState::Stable => (),
                    ShadowPageState::Changed => entry.static_valid = false,
                    ShadowPageState::Fading => {
                        entry.static_valid = false;
                        entry.pending_valid = false;
                    }
                }
            }
        }
        let eff_settings = extracted.volumetrics.effective_settings(settings);
        let inputs = gpu::FrameInputs {
            camera: camera_slice_from_view(view),
            sun,
            settings: eff_settings,
            clear_color: extracted.volumetrics.clear_color,
            width: extent[0],
            height: extent[1],
            cache_hit_mask: hit_mask,
            movable_cascade_mask: extracted.movable_cascade_mask,
            fog_volumes: &extracted.volumetrics.gpu_volumes,
            fog_volume_tiles: &extracted.volumetrics.culler.packed_tiles,
            fog_volume_tile_dims: [
                extracted.volumetrics.culler.tiles_x.max(1),
                extracted.volumetrics.culler.tiles_y.max(1),
                extracted.volumetrics.culler.tile_shift,
            ],
            #[cfg(feature = "csm")]
            cascades: extracted.cascades.as_ref(),
            #[cfg(feature = "clustered-lights")]
            local_lights: &extracted.local_lights,
        };
        self.renderer.upload_frame(queue, &inputs);

        let hdr_on = cfg!(feature = "hdr") && (self.renderer.active_stages & STAGE_HDR) != 0;
        let occ_active =
            hdr_on && self.renderer.supports_gpu_cull && self.renderer.occlusion.is_some();
        let frame_cam = gpu::CullCamera {
            scissor: None,
            clip: self.frame_clip,
            view: glam::Mat4::from(view.view_matrix()),
            proj,
            eye: main_eye,
            lod_scale: main_lod_scale,
            near: view.near,
            is_ortho: view.parallel().is_some(),
            size: extent,
        };
        self.renderer.frame_cam = frame_cam;

        if occ_active
            && let Some(occ) = &mut self.renderer.occlusion
            && (occ.pyramid.source != extent || occ.pyramid.texture.is_none())
        {
            occ.pyramid.resize(&device, extent);
        }

        let (cluster_budget, color_budget) = if self.reserve_dag_leaves {
            (u32::MAX, u32::MAX)
        } else {
            (65_536, 2_097_152)
        };
        if self.renderer.supports_gpu_cull {
            let pool_ref = gpu::GpuClusterPoolRef {
                vertices: &gpu.pool.vertices,
                cluster_meta: &gpu.pool.clusters,
                cluster_verts: &gpu.pool.cluster_verts,
                cluster_tris: &gpu.pool.cluster_tris,
                dag_hierarchy: &gpu.pool.dag_hierarchy,
                group_residency: &gpu.pool.group_residency,
                pool_generation: gpu.pool.generation,
                instances: &gpu.instances.buffer,
                instances_generation: gpu.instances.generation,
                frame_stamp: if immediate {
                    0
                } else {
                    gpu.pool.streamer.frame_stamp
                },
                frame_counter: gpu.pool.streamer.frame_counter as u32,
            };
            let pyr_ref = if occ_active {
                self.renderer.occlusion.as_ref().map(|o| &o.pyramid)
            } else {
                None
            };
            gpu::GpuClusterCuller::prepare_geometry_slot(
                &mut self.renderer.culler.main_clusters,
                &device,
                queue,
                gpu::ClusterSlotPrepare {
                    layouts: &self.renderer.culler.layouts,
                    stats_buf: &self.renderer.culler.stats_buf,
                    fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                    pool: pool_ref,
                    jobs: gpu::GpuClusterJobsRef {
                        jobs: &self.color.cluster_jobs,
                        total_clusters: self.color.total_gpu_clusters,
                        total_tris: self.color.total_gpu_tris,
                    },
                    cam: frame_cam,
                    pyramid: pyr_ref,
                    record_stats: occ_active,
                },
                gpu::GpuDagJobsRef {
                    jobs: &self.color.dag_jobs,
                    lod_fade: main_hint.lod_fade,
                    total_tiles: self.color.total_dag_tiles,
                    total_groups: self.color.total_dag_groups,
                    max_cut_clusters: self.color.max_dag_cut_clusters.min(cluster_budget),
                    max_cut_tris: self.color.max_dag_cut_tris.min(color_budget),
                },
            );

            #[cfg(feature = "csm")]
            if let Some(cascades) = &extracted.cascades {
                self.prepare_csm_gpu_slots(ShadowSlotPrepCtx {
                    receiver_rects: extracted.receiver_rects(),
                    device: &device,
                    queue,
                    pool_ref,
                    cascades,
                    sun,
                    state: csm_state,
                    cluster_budget,
                    shadow_budget: if self.reserve_dag_leaves {
                        u32::MAX
                    } else {
                        1_048_576
                    },
                });
            } else {
                for i in 0..csm::MAX_CASCADES {
                    self.renderer.culler.shadow_static_clusters[i].active_clusters = 0;
                    self.renderer.culler.shadow_static_clusters[i].active_flat_tris = 0;
                    self.renderer.culler.shadow_static_clusters[i].active_dag_tiles = 0;
                    self.renderer.culler.shadow_movable_clusters[i].active_clusters = 0;
                    self.renderer.culler.shadow_movable_clusters[i].active_flat_tris = 0;
                    self.renderer.culler.shadow_movable_clusters[i].active_dag_tiles = 0;
                    self.renderer.culler.shadow_combined_clusters[i].active_clusters = 0;
                    self.renderer.culler.shadow_combined_clusters[i].active_flat_tris = 0;
                    self.renderer.culler.shadow_combined_clusters[i].active_dag_tiles = 0;
                }
            }

            self.whole_batches.clear();
            let whole_stream = if occ_active
                && !self.color.draws.is_empty()
                && let Some(rows_buf) = &self.color.buffer
            {
                let running =
                    material_runs::build(&mut self.whole_batches, &self.color, &gpu.pool, view);
                (!self.whole_batches.is_empty()).then_some(gpu::GpuWholeStreamRef {
                    batches: &self.whole_batches,
                    rows: rows_buf,
                    rows_generation: self.color.buffer_generation,
                    total_instances: running,
                })
            } else {
                None
            };
            let pyr_ref = if occ_active {
                self.renderer.occlusion.as_ref().map(|o| &o.pyramid)
            } else {
                None
            };
            self.renderer.culler.prepare_whole_instances(
                &device,
                queue,
                pool_ref,
                whole_stream,
                frame_cam,
                pyr_ref,
            );
            drop(gpu);
        } else {
            drop(gpu);
            if let Some(occlusion) = &mut self.renderer.occlusion {
                let candidates =
                    self.color
                        .candidates()
                        .map(|(draws, boxes, count)| gpu::Candidates {
                            draws,
                            boxes,
                            count,
                        });
                occlusion.prepare(&device, queue, candidates, (self.frame_clip, extent));
            }
        }
        self.sync_shadow_cache(extracted);
        Ok(())
    }

    /// Encode all active lighting passes into `encoder`, resolving into `target`.
    /// Marks rebuilt static shadow layers valid only after shadow passes are recorded.
    pub fn encode(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        extracted: &mut SceneLightingExtractor,
        clear: Vec3,
    ) {
        self.encode_opaque(encoder, target, extracted, clear);
        #[cfg(feature = "hdr-transparency")]
        self.draw_transparent(encoder, target);
    }

    pub fn encode_opaque(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        extracted: &mut SceneLightingExtractor,
        clear: Vec3,
    ) {
        let shared = std::sync::Arc::clone(&self.scene_gpu);
        let mut gpu = lock_scene(&shared);
        #[cfg(not(feature = "csm"))]
        let _ = extracted;
        gpu.instances.flush_scatter(encoder);
        {
            let pool = &gpu.pool;
            #[cfg(feature = "advanced-lighting")]
            let Some(group) = &self.materials.group else {
                return;
            };
            let mut draws = std::mem::take(&mut self.draws);
            resolve_draws(&self.color, pool, &mut draws[0]);
            let buffers = Some(gpu::MeshBuffers {
                vertices: &pool.vertices,
                indices: &pool.indices,
                #[cfg(feature = "advanced-lighting")]
                resolve_instances: &self.instances_group,
                #[cfg(feature = "advanced-lighting")]
                instances: group,
                #[cfg(not(feature = "advanced-lighting"))]
                instances: &self.instances_group,
            });
            let (main_draws, shadow_draws) = draws.split_at_mut(1);
            let main_ref = stream_ref(buffers, &self.color, &main_draws[0]);
            #[cfg(not(feature = "csm"))]
            let _ = shadow_draws;

            #[cfg(feature = "csm")]
            let shadow_inputs = {
                let cascade_count = extracted.cascades.map_or(0, |c| c.count);
                #[cfg(feature = "shadow-cache")]
                let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) = (
                    extracted.cache_plan.caching_active,
                    extracted.cache_plan.rebuild_static_mask,
                    extracted.cache_plan.composite_clean_mask,
                    extracted.cache_plan.hit_mask,
                );
                #[cfg(not(feature = "shadow-cache"))]
                let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) =
                    (false, 0x0Fu8, 0u8, 0u8);

                for i in 0..cascade_count {
                    let bit = 1 << i;
                    if !caching_active {
                        resolve_shadow_draws(
                            &self.combined_streams[i],
                            &extracted.combined_lists[i],
                            pool,
                            &mut shadow_draws[8 + i],
                        );
                    } else {
                        if rebuild_static_mask & bit != 0 {
                            resolve_shadow_draws(
                                &self.static_streams[i],
                                &extracted.static_lists[i],
                                pool,
                                &mut shadow_draws[i],
                            );
                        }
                        if self.movable_update_mask & bit != 0 {
                            resolve_shadow_draws(
                                &self.movable_streams[i],
                                &extracted.movable_lists[i],
                                pool,
                                &mut shadow_draws[4 + i],
                            );
                        }
                    }
                }
                // One multi-draw per stream instead of a validated call per batch.
                self.draw_args.clear();
                let at: [u64; 13] = std::array::from_fn(|i| {
                    let at = self.draw_args.len() as u64 * 20;
                    if i > 0 {
                        self.draw_args.extend(shadow_draws[i - 1].iter().map(|d| {
                            [
                                d.index_count,
                                d.instances.len() as u32,
                                d.first_index,
                                d.base_vertex as u32,
                                d.instances.start,
                            ]
                        }));
                    }
                    at
                });
                let bytes: &[u8] = bytemuck::cast_slice(&self.draw_args);
                if !bytes.is_empty() {
                    let size = bytes.len() as u64;
                    if self
                        .draw_args_buffer
                        .as_ref()
                        .is_none_or(|b| b.size() < size)
                    {
                        self.draw_args_buffer =
                            Some(self.renderer.device.create_buffer(&w::BufferDescriptor {
                                label: Some("vela shadow draws"),
                                size: size.next_power_of_two().max(16_384),
                                usage: w::BufferUsages::INDIRECT | w::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            }));
                    }
                    if let Some(buffer) = &self.draw_args_buffer {
                        self.renderer.queue.write_buffer(buffer, 0, bytes);
                    }
                }
                let args = |i: usize| self.draw_args_buffer.as_ref().map(|b| (b, at[i + 1]));
                gpu::ShadowPassInputs {
                    cascade_count,
                    caching_active,
                    rebuild_static_mask,
                    composite_clean_mask,
                    hit_mask,
                    movable_update_mask: self.movable_update_mask,
                    receiver_rects: extracted.receiver_rects(),
                    static_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                        args: args(i),
                        ..stream_ref(buffers, &self.static_streams[i], &shadow_draws[i])
                    }),
                    movable_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                        args: args(4 + i),
                        ..stream_ref(buffers, &self.movable_streams[i], &shadow_draws[4 + i])
                    }),
                    combined_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                        args: args(8 + i),
                        ..stream_ref(buffers, &self.combined_streams[i], &shadow_draws[8 + i])
                    }),
                }
            };
            #[cfg(not(feature = "csm"))]
            let shadow_inputs = gpu::ShadowPassInputs::default();

            self.renderer
                .encode_opaque_passes(encoder, target, &main_ref, &shadow_inputs, clear);
            #[cfg(feature = "hdr-transparency")]
            let finish = self.materials.blended.is_empty();
            #[cfg(not(feature = "hdr-transparency"))]
            let finish = true;
            if finish && let Some(timers) = &mut self.renderer.timers {
                timers.finish(encoder);
            }
            self.draws = draws;
        }
        {
            let pool = &mut gpu.pool;
            let stamp = pool.streamer.frame_stamp;
            let rlen = pool.residency_len as u32;
            let pol = pool.policy;
            pool.streamer.record_readback(
                &self.renderer.device,
                encoder,
                &pool.group_residency,
                rlen,
                pol,
                stamp,
            );
        }
        drop(gpu);

        #[cfg(feature = "csm")]
        {
            let target_gen = self.renderer.shadow_targets.generation;
            self.movable_target_gen = target_gen;
            let count = extracted
                .cascades
                .map_or(0, |c| c.count.min(csm::MAX_CASCADES));
            for i in 0..count {
                if (self.movable_update_mask & (1u8 << i)) != 0 {
                    self.movable_layer_valid[i] = true;
                }
            }
            extracted.confirm_shadows_rendered(target_gen);
        }
    }
}

#[cfg(feature = "gpu")]
#[path = "lighting_order.rs"]
pub mod order;
#[cfg(feature = "gpu")]
#[path = "lighting_stream.rs"]
pub mod stream;
#[cfg(feature = "gpu")]
pub use stream::*;
