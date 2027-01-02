//! Feature-gated bridge connecting [`vela_lighting`] Stages 1-6 to Vela's
//! [`crate::scene::Scene`], [`crate::view::RenderList`], and shared [`crate::gpu::GpuScene`].
pub use vela_lighting::*;
#[cfg(feature = "npu")]
pub mod neural;
#[cfg(feature = "npu")]
pub use neural::{NeuralLighting, NeuralStatus};
#[cfg(feature = "baked-light")]
#[path = "lighting_baked.rs"]
pub mod baked;
#[cfg(feature = "baked-light")]
#[path = "lighting_baked_gpu.rs"]
pub mod baked_gpu;
#[cfg(feature = "gpu")]
#[path = "lighting_coverage.rs"]
pub mod coverage;
#[path = "lighting_extract.rs"]
pub mod extract;
#[cfg(feature = "gpu")]
#[path = "lighting_runs.rs"]
pub mod material_runs;
#[cfg(feature = "advanced-lighting")]
#[path = "lighting_materials.rs"]
pub mod materials;
#[cfg(feature = "transmission")]
#[path = "lighting_optics.rs"]
pub mod optics;
pub use extract::*;
#[cfg(feature = "post")]
#[path = "lighting_motion.rs"]
pub mod motion;
#[cfg(all(feature = "gpu", feature = "csm"))]
#[path = "lighting_shadows.rs"]
pub mod shadows;
#[cfg(feature = "gpu")]
use crate::{
    gpu::{
        GeometryPool, GpuScene, InstanceBuffer, RenderError, SharedGpuScene, Stream, lock_scene,
        wgpu as w,
    },
    view::{Light, RenderList},
};
#[cfg(feature = "gpu")]
use glam::Vec3;
#[cfg(all(feature = "gpu", feature = "csm"))]
pub use shadows::*;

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
    #[cfg(feature = "npu")]
    pub neural: Option<Box<neural::Lighting>>,
    #[cfg(feature = "advanced-lighting")]
    pub materials: materials::LightingMaterials,
    #[cfg(feature = "baked-light")]
    pub baked: baked_gpu::BakedLighting,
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
    #[cfg(feature = "temporal-upscaling")]
    pub texture_gradient_scale: [f32; 2],
    pub color: Stream,
    #[cfg(feature = "csm")]
    pub static_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "local-shadows")]
    pub local_shadow_streams: [Stream; vela_lighting::MAX_LOCAL_SHADOWS],
    #[cfg(feature = "local-shadows")]
    pub local_movable_streams: [Stream; vela_lighting::MAX_LOCAL_SHADOWS],
    #[cfg(feature = "local-shadows")]
    pub local_shadow_draws: [Vec<gpu::IndexedDraw>; vela_lighting::MAX_LOCAL_SHADOWS],
    #[cfg(feature = "local-shadows")]
    pub local_movable_draws: [Vec<gpu::IndexedDraw>; vela_lighting::MAX_LOCAL_SHADOWS],
    #[cfg(feature = "csm")]
    pub movable_layer_valid: [bool; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub shadow_coverages: coverage::ShadowCoverages,
    /// Whether the prepass of the last frame drew solid surfaces with shaders of their own:
    /// `settings` ask for it, and their pipelines are there.
    pub splits_cutouts: bool,
    /// The same of its shadows.
    pub splits_shadow_cutouts: bool,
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
    pub whole_batches: material_runs::WholeBatches,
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
    /// Scene and camera of the frame that is being encoded.
    #[cfg(all(feature = "decals", feature = "render-forward-plus"))]
    pub view: Option<(u32, crate::scene::Object)>,
    /// The view that drew decals last. Forward+ writes the surface ids they read with its prepass
    /// the next time it draws that view, instead of drawing the scene once more for them.
    #[cfg(all(feature = "decals", feature = "render-forward-plus"))]
    pub decal_view: std::cell::Cell<Option<(u32, crate::scene::Object)>>,
    pub sun_radius: f32,
    /// Lazily constructed QAVR sphere-cloud renderer used when a scene has [`crate::cloud::SphereCloud`]s.
    #[cfg(feature = "clouds")]
    pub cloud: Option<crate::gpu::CloudRenderer>,
    #[cfg(all(feature = "clouds", feature = "pipeline-cache"))]
    pub alternate_cloud: Option<crate::gpu::CloudRenderer>,
    /// True when [`Self::encode_clouds`] encoded active sphere-cloud draws for the current frame.
    #[cfg(feature = "clouds")]
    pub cloud_active: bool,
    #[cfg(feature = "transmission")]
    pub optics: optics::SceneOptics,
    pub deferred: prewarm::Deferred,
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
        Self::with_renderer(
            gpu::LitRenderer::new(device, queue, surface_format, width, height, shadow_size),
            scene_gpu,
        )
    }

    /// Around a renderer made elsewhere, such as [`gpu::LitRenderer::deferred`].
    pub fn with_renderer(renderer: gpu::LitRenderer, scene_gpu: SharedGpuScene) -> Self {
        let (group, bound_instances) = {
            let gpu = lock_scene(&scene_gpu);
            (
                instances_group(&renderer.device, &renderer, &gpu.instances),
                gpu.instances.generation,
            )
        };
        Self {
            #[cfg(feature = "advanced-lighting")]
            materials: materials::LightingMaterials::new(&renderer),
            #[cfg(feature = "baked-light")]
            baked: Default::default(),
            instances_group: group,
            bound_instances,
            uploaded_bytes: 0,
            renderer,
            scene_gpu,
            reserve_dag_leaves: true,
            #[cfg(feature = "temporal-upscaling")]
            texture_gradient_scale: [1., 1.],
            color: Stream::default(),
            #[cfg(feature = "csm")]
            static_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            movable_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            combined_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "local-shadows")]
            local_shadow_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "local-shadows")]
            local_movable_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "local-shadows")]
            local_shadow_draws: std::array::from_fn(|_| Vec::new()),
            #[cfg(feature = "local-shadows")]
            local_movable_draws: std::array::from_fn(|_| Vec::new()),
            #[cfg(feature = "csm")]
            movable_layer_valid: [false; csm::MAX_CASCADES],
            #[cfg(feature = "csm")]
            movable_layers: Default::default(),
            #[cfg(feature = "csm")]
            shadow_coverages: Default::default(),
            splits_cutouts: false,
            splits_shadow_cutouts: false,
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
            whole_batches: material_runs::WholeBatches::with_capacity(64),
            list: RenderList {
                lod_fade: crate::view::lod::DEFAULT_FADE,
                ..RenderList::new()
            },
            extractor: SceneLightingExtractor::new(),
            settings: LightingSettings::default(),
            #[cfg(feature = "npu")]
            neural: None,
            #[cfg(feature = "post")]
            post: None,
            #[cfg(feature = "post")]
            motion: Default::default(),
            #[cfg(feature = "post")]
            post_delta_seconds: 1.0 / 60.0,
            #[cfg(feature = "post")]
            post_camera: None,
            #[cfg(all(feature = "decals", feature = "render-forward-plus"))]
            view: None,
            #[cfg(all(feature = "decals", feature = "render-forward-plus"))]
            decal_view: Default::default(),
            sun_radius: SunLight::default().source_radius,
            #[cfg(feature = "clouds")]
            cloud: None,
            #[cfg(all(feature = "clouds", feature = "pipeline-cache"))]
            alternate_cloud: None,
            #[cfg(feature = "clouds")]
            cloud_active: false,
            #[cfg(feature = "transmission")]
            optics: optics::SceneOptics::default(),
            deferred: prewarm::Deferred::default(),
            frame_clip: glam::Mat4::IDENTITY,
        }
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

    /// Bind a custom `D2Array` texture view of spotlight cookie/gobo projection maps.
    #[cfg(feature = "spot-cookies")]
    pub fn set_spot_cookies(&mut self, view: Option<w::TextureView>) {
        self.renderer.set_spot_cookies(view);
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
        self.render_captured_with_effects(
            queue,
            scene,
            camera,
            target,
            (compute, |_, _, _| {}),
            overlay,
        )
    }
    /// Encode custom work before opaque geometry and again after transparent
    /// draws, before post. The effects hook sees the jittered render list and
    /// current sized depth/HDR views (use linear HDR with post enabled).
    pub fn render_captured_with_effects(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
        (compute, effects): (
            impl FnOnce(&Self, &mut w::CommandEncoder) -> Result<(), RenderError>,
            impl FnOnce(&Self, &RenderList, &mut w::CommandEncoder),
        ),
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        let size = target.texture().size();
        self.render_captured_core(
            queue,
            scene,
            camera,
            (Some(target), [size.width, size.height]),
            (compute, effects),
            overlay,
        )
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
    ) -> Result<(), RenderError> {
        extracted.telemetry.timings = self.renderer.poll_timings();
        extracted.telemetry.occlusion = self.renderer.poll_occlusion_stats();
        let device = self.renderer.device.clone();
        self.frame_clip = view.view_projection();

        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
        gpu.pool.release_dead();
        // Without room for light in the pages the frame goes on: `pages_full` keeps the error.
        #[cfg(feature = "baked-light")]
        let _ = (self.baked).prepare_pages(&device, queue, &mut gpu.pool, &extracted.baked);
        gpu.pool.tick_streaming(&device, queue);
        gpu.instances
            .upload_scattered(&device, queue, &view.table)?;
        self.uploaded_bytes = gpu.instances.uploaded_bytes;
        if self.bound_instances != gpu.instances.generation {
            self.instances_group = instances_group(&device, &self.renderer, &gpu.instances);
            self.bound_instances = gpu.instances.generation;
        }
        self.color
            .upload(&device, queue, view.into(), &mut gpu.pool)?;

        #[cfg(feature = "csm")]
        let csm_state =
            self.upload_csm_streams(&device, queue, &mut gpu.pool, extracted, &settings)?;
        #[cfg(feature = "local-shadows")]
        {
            self.renderer.prepare_local_shadows(
                extracted.local_shadows.allocated_budget,
                settings.local_shadows.resolution,
            );
            self.renderer
                .local_shadows
                .upload_uniform(queue, &extracted.local_shadows.uniform);
            let mut view_mask = extracted.local_shadows.dirty_mask;
            while view_mask != 0 {
                let slot = view_mask.trailing_zeros() as usize;
                view_mask &= view_mask - 1;
                self.renderer.local_shadows.upload_view(
                    queue,
                    slot,
                    &extracted.local_shadows.views[slot],
                );
            }
            let mut smask = extracted.local_shadows.static_dirty_mask;
            while smask != 0 {
                let slot = smask.trailing_zeros() as usize;
                smask &= smask - 1;
                let list = &extracted.local_shadows.static_lists[slot];
                self.local_shadow_streams[slot].upload(
                    &device,
                    queue,
                    crate::gpu::StreamInput {
                        rows: list.draw_rows(),
                        batches: &list.batches,
                        clusters: &[],
                        boxes: &[],
                    },
                    &mut gpu.pool,
                )?;
            }
            let mut mmask = extracted.local_shadows.movable_dirty_mask;
            while mmask != 0 {
                let slot = mmask.trailing_zeros() as usize;
                mmask &= mmask - 1;
                let list = &extracted.local_shadows.movable_lists[slot];
                self.local_movable_streams[slot].upload(
                    &device,
                    queue,
                    crate::gpu::StreamInput {
                        rows: list.draw_rows(),
                        batches: &list.batches,
                        clusters: &[],
                        boxes: &[],
                    },
                    &mut gpu.pool,
                )?;
            }
        }

        #[cfg(feature = "shadow-cache")]
        let hit_mask = extracted.cache_plan.hit_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let hit_mask = 0u8;

        #[cfg(feature = "advanced-lighting")]
        let settings = self
            .materials
            .prepare(&self.renderer, queue, &mut gpu, view, settings)?;
        let mut settings = settings;
        self.settle_split(&mut settings);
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
        let coverage = self.split_coverage(view, &settings, lod_fade);
        #[cfg(feature = "csm")]
        if let Some(cascades) = &extracted.cascades {
            self.resolve_csm_clusters(
                ShadowResolveCtx {
                    split_cutouts: settings.split_shadow_cutouts,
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
        let fog = &mut self.renderer.volumetric;
        fog.set_origin(extracted.last_scene_id, extracted.last_origin_generation);
        let inputs = gpu::FrameInputs {
            camera: camera_slice_from_view(view),
            sun,
            settings: extracted.volumetrics.effective_settings(settings),
            #[cfg(feature = "temporal-upscaling")]
            texture_gradient_scale: self.texture_gradient_scale,
            #[cfg(not(feature = "temporal-upscaling"))]
            texture_gradient_scale: [1., 1.],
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
        #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
        let inputs = self.prepare_neural(queue, inputs, extracted);
        self.renderer.upload_frame(queue, &inputs);
        #[cfg(feature = "baked-light")]
        self.baked.prepare(
            &mut self.renderer,
            queue,
            &gpu.pool,
            (&extracted.baked, view),
            &settings,
        )?;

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
                    coverage,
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
                let culler = &mut self.renderer.culler;
                for slot in (culler.shadow_static_clusters.iter_mut())
                    .chain(&mut culler.shadow_movable_clusters)
                    .chain(&mut culler.shadow_combined_clusters)
                {
                    slot.active_clusters = 0;
                    slot.active_flat_tris = 0;
                    slot.active_dag_tiles = 0;
                }
            }

            let whole_stream = if occ_active
                && !self.color.draws.is_empty()
                && let Some(rows_buf) = &self.color.buffer
            {
                let mut whole = std::mem::take(&mut self.whole_batches);
                let rows = self.row_coverages(view, settings.split_cutouts);
                whole.build(&self.color, &gpu.pool, view, rows);
                self.whole_batches = whole;
                let whole = &self.whole_batches;
                (!whole.batches.is_empty()).then_some(gpu::GpuWholeStreamRef {
                    batches: &whole.batches,
                    solid_batches: whole.solid,
                    rows: rows_buf,
                    rows_generation: self.color.buffer_generation,
                    total_instances: whole.instances,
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
        self.encode_opaque_into(encoder, Some(target), extracted, clear);
    }

    pub fn encode_opaque_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        extracted: &mut SceneLightingExtractor,
        clear: Vec3,
    ) {
        let shared = self.scene_gpu.clone();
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
            let all_solid = self.whole_batches.all_solid;
            let main_ref = stream_ref(buffers, &self.color, &main_draws[0], all_solid);
            #[cfg(feature = "csm")]
            let masked = self.masks_shadows();
            #[cfg(not(feature = "csm"))]
            let _ = shadow_draws;

            #[cfg(feature = "csm")]
            let shadow_inputs = {
                let cascade_count = extracted.cascades.map_or(0, |c| c.count);
                #[cfg(feature = "shadow-cache")]
                let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) = (
                    extracted.cache_plan.caching_active,
                    extracted.cache_plan.raster_static_mask(),
                    extracted.cache_plan.composite_clean_mask,
                    extracted.cache_plan.hit_mask,
                );
                #[cfg(not(feature = "shadow-cache"))]
                let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) =
                    (false, 0x0Fu8, 0u8, 0u8);

                self.resolve_cascade_draws(extracted, pool, masked, shadow_draws);
                gpu::ShadowPassInputs {
                    cascade_count,
                    caching_active,
                    rebuild_static_mask,
                    composite_clean_mask,
                    hit_mask,
                    movable_update_mask: self.movable_update_mask,
                    receiver_rects: extracted.receiver_rects(),
                    static_streams: std::array::from_fn(|i| {
                        let solid = !masked && extracted.static_lists[i].fading == 0;
                        stream_ref(buffers, &self.static_streams[i], &shadow_draws[i], solid)
                    }),
                    movable_streams: std::array::from_fn(|i| {
                        let solid = !masked && extracted.movable_lists[i].fading == 0;
                        let draws = &shadow_draws[4 + i];
                        stream_ref(buffers, &self.movable_streams[i], draws, solid)
                    }),
                    combined_streams: std::array::from_fn(|i| {
                        let solid = !masked && extracted.combined_lists[i].fading == 0;
                        let draws = &shadow_draws[8 + i];
                        stream_ref(buffers, &self.combined_streams[i], draws, solid)
                    }),
                }
            };
            #[cfg(not(feature = "csm"))]
            let shadow_inputs = gpu::ShadowPassInputs::default();

            #[cfg(feature = "local-shadows")]
            if extracted.local_shadows.dirty_mask != 0 {
                use vela_lighting::gpu_local_shadows::LocalShadowPassInput as PassIn;
                const MAX_LOCAL_PASSES: usize = vela_lighting::MAX_LOCAL_SHADOWS * 2;
                let mut static_draws = std::mem::take(&mut self.local_shadow_draws);
                let mut movable_draws = std::mem::take(&mut self.local_movable_draws);
                let mut buf =
                    [const { std::mem::MaybeUninit::<PassIn<'_>>::uninit() }; MAX_LOCAL_PASSES];
                let mut count = 0usize;
                let ls = &extracted.local_shadows;
                let resolve_mask = |mut m: u32, s: &[_], l: &[_], d: &mut [_]| {
                    while m != 0 {
                        let slot = m.trailing_zeros() as usize;
                        m &= m - 1;
                        resolve_shadow_draws(&s[slot], &l[slot], pool, masked, &mut d[slot]);
                    }
                };
                resolve_mask(
                    ls.static_dirty_mask,
                    &self.local_shadow_streams,
                    &ls.static_lists,
                    &mut static_draws,
                );
                resolve_mask(
                    ls.movable_dirty_mask,
                    &self.local_movable_streams,
                    &ls.movable_lists,
                    &mut movable_draws,
                );
                // Static passes run first so subsequent movable overlays can copy fresh static depth.
                let mut smask = ls.static_dirty_mask;
                while smask != 0 && count < MAX_LOCAL_PASSES {
                    let slot = smask.trailing_zeros() as usize;
                    smask &= smask - 1;
                    let stream = stream_ref(
                        buffers,
                        &self.local_shadow_streams[slot],
                        &static_draws[slot],
                        !masked && ls.static_lists[slot].fading == 0,
                    );
                    buf[count].write(PassIn {
                        slot,
                        target_layer: slot as u32,
                        copy_from_layer: None,
                        clear: true,
                        stream,
                    });
                    count += 1;
                }
                let mut mmask = ls.movable_dirty_mask;
                while mmask != 0 && count < MAX_LOCAL_PASSES {
                    let slot = mmask.trailing_zeros() as usize;
                    mmask &= mmask - 1;
                    let copy = (ls.copy_static_mask & (1u32 << slot)) != 0;
                    let stream = stream_ref(
                        buffers,
                        &self.local_movable_streams[slot],
                        &movable_draws[slot],
                        !masked && ls.movable_lists[slot].fading == 0,
                    );
                    buf[count].write(PassIn {
                        slot,
                        target_layer: slot as u32 + ls.allocated_budget,
                        copy_from_layer: copy.then_some(slot as u32),
                        clear: !copy,
                        stream,
                    });
                    count += 1;
                }
                const {
                    assert!(!std::mem::needs_drop::<PassIn<'_>>());
                }
                // SAFETY: `buf[..count]` were initialized above and hold no Drop types.
                let passes =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<PassIn<'_>>(), count) };
                self.renderer.encode_local_shadows(encoder, passes);
                self.local_shadow_draws = static_draws;
                self.local_movable_draws = movable_draws;
            }
            self.renderer
                .encode_opaque_into(encoder, target, &main_ref, &shadow_inputs, clear);
            #[cfg(feature = "hdr-transparency")]
            let finish = self.materials.blended.is_empty();
            #[cfg(not(feature = "hdr-transparency"))]
            let finish = true;
            #[cfg(feature = "transmission")]
            let finish = finish && !self.optics.active;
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
#[path = "lighting_prewarm.rs"]
pub mod prewarm;
#[cfg(feature = "gpu")]
#[path = "lighting_stream.rs"]
pub mod stream;
#[cfg(feature = "gpu")]
pub use stream::*;

#[cfg(all(feature = "gpu", feature = "clouds"))]
#[path = "lighting_clouds.rs"]
pub mod clouds;

#[cfg(feature = "gpu")]
#[path = "lighting_hdr.rs"]
pub mod hdr_target;
#[cfg(all(feature = "gpu", feature = "hdr"))]
pub use hdr_target::HdrTarget;
