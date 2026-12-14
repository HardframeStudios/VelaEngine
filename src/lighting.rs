//! Feature-gated bridge connecting [`vela_lighting`] Stages 1-6 to Vela's
//! [`crate::scene::Scene`], [`crate::view::RenderList`], and shared [`crate::gpu::GpuScene`].

pub use vela_lighting::*;

#[path = "lighting_extract.rs"]
pub mod extract;
pub use extract::*;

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
    /// Shared GPU geometry pool and persistent instance buffer (shareable with [`crate::gpu::Renderer`]).
    pub scene_gpu: SharedGpuScene,
    /// Group 1 of the mesh pipelines, and the buffer generation it was built for.
    pub instances_group: w::BindGroup,
    pub bound_instances: u64,
    /// Bytes written to the instance buffer during the last `prepare`.
    pub uploaded_bytes: u64,
    /// Reserve the full submitted DAG leaf cut for each pass, within device limits.
    /// Useful for dense instancing where fixed scratch budgets can truncate draws.
    pub reserve_dag_leaves: bool,
    pub color: Stream,
    #[cfg(feature = "csm")]
    pub static_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_streams: [Stream; csm::MAX_CASCADES],
    /// Draws of the main, static, movable and combined streams, resolved against the pool.
    pub draws: [Vec<gpu::IndexedDraw>; 13],
    /// Reusable scratch batches for whole-instance batched GPU Hi-Z occlusion.
    pub whole_batches: Vec<gpu::GpuWholeBatch>,
    /// State of [`LightingPipeline::render`]: its retained view and extractor,
    /// the stages it runs and the angular size of the scene's sun.
    pub list: RenderList,
    pub extractor: SceneLightingExtractor,
    pub settings: LightingSettings,
    pub sun_radius: f32,
    /// Lazily constructed QAVR sphere-cloud renderer used when a scene has [`crate::cloud::SphereCloud`]s.
    pub cloud: Option<crate::gpu::CloudRenderer>,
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
            draws: Default::default(),
            whole_batches: Vec::with_capacity(64),
            list: RenderList::new(),
            extractor: SceneLightingExtractor::new(),
            settings: LightingSettings::default(),
            sun_radius: SunLight::default().source_radius,
            cloud: None,
            cloud_active: false,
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

    /// Synchronize shadow cache target generation before `SceneLightingExtractor::extract`.
    pub fn sync_shadow_cache(&self, extractor: &mut SceneLightingExtractor) {
        #[cfg(all(feature = "csm", feature = "shadow-cache"))]
        extractor
            .shadow_cache
            .sync_target_generation(self.renderer.shadow_targets.generation);
        #[cfg(not(all(feature = "csm", feature = "shadow-cache")))]
        let _ = extractor;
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
        let size = target.texture().size();
        let (width, height) = (size.width, size.height);
        let (mut list, mut extractor) = (
            std::mem::take(&mut self.list),
            std::mem::take(&mut self.extractor),
        );
        let settings = self.settings;
        self.sync_shadow_cache(&mut extractor);
        list.gpu_clusters = self.supports_gpu_cull();
        list.cluster_group = if !list.gpu_clusters && self.renderer.occlusion.is_some() {
            crate::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        let prepared = list
            .capture(scene, camera, width, height)
            .map_err(RenderError::from)
            .and_then(|()| {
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
                self.prepare(queue, &list, &mut extractor, sun, settings, [width, height])?;
                Ok(light)
            });
        let mut cloud_res = Ok(());
        if let Ok(light) = prepared {
            let mut encoder = self
                .renderer
                .device
                .create_command_encoder(&Default::default());
            cloud_res = self
                .encode_clouds(queue, &mut encoder, &list, light, [width, height])
                .map_err(RenderError::from);
            if cloud_res.is_ok() {
                self.encode(&mut encoder, target, &mut extractor, scene.background);
                self.draw_clouds(&mut encoder, target);
                queue.submit([encoder.finish()]);
            }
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
        let cloud = self.cloud.get_or_insert_with(|| {
            crate::gpu::CloudRenderer::new(&self.renderer.device, self.renderer.surface_format)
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
        self.color
            .upload(&device, queue, view.into(), &mut gpu.pool)?;

        #[cfg(feature = "csm")]
        let (csm_count, csm_caching, csm_rebuild_mask) = if let Some(cascades) = &extracted.cascades
        {
            let count = cascades.count.min(csm::MAX_CASCADES);
            #[cfg(feature = "shadow-cache")]
            let (caching, rebuild_mask) = (
                extracted.cache_plan.caching_active,
                extracted.cache_plan.rebuild_static_mask,
            );
            #[cfg(not(feature = "shadow-cache"))]
            let (caching, rebuild_mask) = (false, 0x0Fu8);

            for i in 0..count {
                if caching {
                    if (rebuild_mask & (1u8 << i)) != 0 {
                        let list = &extracted.static_lists[i];
                        self.static_streams[i].upload(
                            &device,
                            queue,
                            crate::gpu::StreamInput {
                                rows: &list.rows,
                                batches: &list.batches,
                                clusters: &[],
                                boxes: &[],
                            },
                            &mut gpu.pool,
                        )?;
                    }
                    let list = &extracted.movable_lists[i];
                    self.movable_streams[i].upload(
                        &device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: &list.rows,
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        &mut gpu.pool,
                    )?;
                } else {
                    let list = &extracted.combined_lists[i];
                    self.combined_streams[i].upload(
                        &device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: &list.rows,
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        &mut gpu.pool,
                    )?;
                }
            }
            (count, caching, rebuild_mask)
        } else {
            (0, false, 0)
        };

        #[cfg(feature = "shadow-cache")]
        let hit_mask = extracted.cache_plan.hit_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let hit_mask = 0u8;

        let ds = &view.table.double_sided;
        self.color
            .resolve_clusters_with(&device, queue, &gpu.pool, ds);
        #[cfg(feature = "csm")]
        for i in 0..csm_count {
            if csm_caching {
                if (csm_rebuild_mask & (1u8 << i)) != 0 {
                    self.static_streams[i].resolve_clusters_with(&device, queue, &gpu.pool, ds);
                }
                self.movable_streams[i].resolve_clusters_with(&device, queue, &gpu.pool, ds);
            } else {
                self.combined_streams[i].resolve_clusters_with(&device, queue, &gpu.pool, ds);
            }
        }

        let inputs = gpu::FrameInputs {
            camera: camera_slice_from_view(view),
            sun,
            settings,
            width: extent[0],
            height: extent[1],
            cache_hit_mask: hit_mask,
            movable_cascade_mask: extracted.movable_cascade_mask,
            #[cfg(feature = "csm")]
            cascades: extracted.cascades.as_ref(),
            #[cfg(feature = "clustered-lights")]
            local_lights: &extracted.local_lights,
            #[cfg(not(any(feature = "csm", feature = "clustered-lights")))]
            _marker: std::marker::PhantomData,
        };
        self.renderer.upload_frame(queue, &inputs);

        let hdr_on = cfg!(feature = "hdr") && (self.renderer.active_stages & STAGE_HDR) != 0;
        let occ_active =
            hdr_on && self.renderer.supports_gpu_cull && self.renderer.occlusion.is_some();
        let proj = view.projection_matrix();
        let eff_lod_px = if view.lod_pixels > 0.0 {
            view.lod_pixels
        } else {
            0.05
        };
        let main_lod_scale = (extent[1].max(1) as f32 * 0.5 * proj.y_axis.y.abs()) / eff_lod_px;
        let frame_cam = gpu::CullCamera {
            clip: self.frame_clip,
            view: glam::Mat4::from(view.view_matrix()),
            proj,
            eye: view.parallel().unwrap_or_else(|| view.eye()),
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

        let (cluster_budget, color_budget, shadow_budget) = if self.reserve_dag_leaves {
            (u32::MAX, u32::MAX, u32::MAX)
        } else {
            (65_536, 2_097_152, 1_048_576)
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
                frame_stamp: gpu.pool.streamer.frame_stamp,
            };
            let pyr_ref = if occ_active {
                self.renderer.occlusion.as_ref().map(|o| &o.pyramid)
            } else {
                None
            };
            gpu::GpuClusterCuller::prepare_cluster_slot(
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
            );
            gpu::prepare_dag_slot(
                &mut self.renderer.culler.main_clusters,
                &device,
                queue,
                gpu::DagSlotPrepare {
                    layouts: &self.renderer.culler.layouts,
                    fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                    pool: pool_ref,
                    jobs: gpu::GpuDagJobsRef {
                        jobs: &self.color.dag_jobs,
                        total_tiles: self.color.total_dag_tiles,
                        total_groups: self.color.total_dag_groups,
                        max_cut_clusters: self.color.max_dag_cut_clusters.min(cluster_budget),
                        max_cut_tris: self.color.max_dag_cut_tris.min(color_budget),
                    },
                    cam: frame_cam,
                    pyramid: pyr_ref,
                    record_stats: occ_active,
                },
            );

            #[cfg(feature = "csm")]
            {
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
                if let Some(cascades) = &extracted.cascades {
                    let shd_size = [self.renderer.shadow_targets.size.max(1); 2];
                    let shd_dir = -sun.direction.normalize_or_zero();
                    for i in 0..csm_count {
                        let shd_cam = gpu::CullCamera {
                            clip: cascades.slices[i].view_projection,
                            view: glam::Mat4::IDENTITY,
                            proj: glam::Mat4::IDENTITY,
                            eye: shd_dir,
                            lod_scale: 1.0 / (cascades.slices[i].texel_size * 1.5).max(1e-4),
                            near: 0.0,
                            is_ortho: true,
                            size: shd_size,
                        };
                        if csm_caching {
                            if (csm_rebuild_mask & (1u8 << i)) != 0 {
                                if self.static_streams[i].total_gpu_clusters > 0 {
                                    gpu::GpuClusterCuller::prepare_cluster_slot(
                                        &mut self.renderer.culler.shadow_static_clusters[i],
                                        &device,
                                        queue,
                                        gpu::ClusterSlotPrepare {
                                            layouts: &self.renderer.culler.layouts,
                                            stats_buf: &self.renderer.culler.stats_buf,
                                            fallback_pyramid: &self
                                                .renderer
                                                .culler
                                                .fallback_pyramid,
                                            pool: pool_ref,
                                            jobs: gpu::GpuClusterJobsRef {
                                                jobs: &self.static_streams[i].cluster_jobs,
                                                total_clusters: self.static_streams[i]
                                                    .total_gpu_clusters,
                                                total_tris: self.static_streams[i].total_gpu_tris,
                                            },
                                            cam: shd_cam,
                                            pyramid: None,
                                            record_stats: vela_lighting::audit_probe::counts_on(),
                                        },
                                    );
                                }
                                if self.static_streams[i].total_dag_tiles > 0 {
                                    gpu::prepare_dag_slot(
                                        &mut self.renderer.culler.shadow_static_clusters[i],
                                        &device,
                                        queue,
                                        gpu::DagSlotPrepare {
                                            layouts: &self.renderer.culler.layouts,
                                            fallback_pyramid: &self
                                                .renderer
                                                .culler
                                                .fallback_pyramid,
                                            pool: pool_ref,
                                            jobs: gpu::GpuDagJobsRef {
                                                jobs: &self.static_streams[i].dag_jobs,
                                                total_tiles: self.static_streams[i].total_dag_tiles,
                                                total_groups: self.static_streams[i]
                                                    .total_dag_groups,
                                                max_cut_clusters: self.static_streams[i]
                                                    .max_dag_cut_clusters
                                                    .min(cluster_budget),
                                                max_cut_tris: self.static_streams[i]
                                                    .max_dag_cut_tris
                                                    .min(shadow_budget),
                                            },
                                            cam: shd_cam,
                                            pyramid: None,
                                            record_stats: vela_lighting::audit_probe::counts_on(),
                                        },
                                    );
                                }
                            }
                            if self.movable_streams[i].total_gpu_clusters > 0 {
                                gpu::GpuClusterCuller::prepare_cluster_slot(
                                    &mut self.renderer.culler.shadow_movable_clusters[i],
                                    &device,
                                    queue,
                                    gpu::ClusterSlotPrepare {
                                        layouts: &self.renderer.culler.layouts,
                                        stats_buf: &self.renderer.culler.stats_buf,
                                        fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                                        pool: pool_ref,
                                        jobs: gpu::GpuClusterJobsRef {
                                            jobs: &self.movable_streams[i].cluster_jobs,
                                            total_clusters: self.movable_streams[i]
                                                .total_gpu_clusters,
                                            total_tris: self.movable_streams[i].total_gpu_tris,
                                        },
                                        cam: shd_cam,
                                        pyramid: None,
                                        record_stats: vela_lighting::audit_probe::counts_on(),
                                    },
                                );
                            }
                            if self.movable_streams[i].total_dag_tiles > 0 {
                                gpu::prepare_dag_slot(
                                    &mut self.renderer.culler.shadow_movable_clusters[i],
                                    &device,
                                    queue,
                                    gpu::DagSlotPrepare {
                                        layouts: &self.renderer.culler.layouts,
                                        fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                                        pool: pool_ref,
                                        jobs: gpu::GpuDagJobsRef {
                                            jobs: &self.movable_streams[i].dag_jobs,
                                            total_tiles: self.movable_streams[i].total_dag_tiles,
                                            total_groups: self.movable_streams[i].total_dag_groups,
                                            max_cut_clusters: self.movable_streams[i]
                                                .max_dag_cut_clusters
                                                .min(cluster_budget),
                                            max_cut_tris: self.movable_streams[i]
                                                .max_dag_cut_tris
                                                .min(shadow_budget),
                                        },
                                        cam: shd_cam,
                                        pyramid: None,
                                        record_stats: vela_lighting::audit_probe::counts_on(),
                                    },
                                );
                            }
                        } else {
                            if self.combined_streams[i].total_gpu_clusters > 0 {
                                gpu::GpuClusterCuller::prepare_cluster_slot(
                                    &mut self.renderer.culler.shadow_combined_clusters[i],
                                    &device,
                                    queue,
                                    gpu::ClusterSlotPrepare {
                                        layouts: &self.renderer.culler.layouts,
                                        stats_buf: &self.renderer.culler.stats_buf,
                                        fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                                        pool: pool_ref,
                                        jobs: gpu::GpuClusterJobsRef {
                                            jobs: &self.combined_streams[i].cluster_jobs,
                                            total_clusters: self.combined_streams[i]
                                                .total_gpu_clusters,
                                            total_tris: self.combined_streams[i].total_gpu_tris,
                                        },
                                        cam: shd_cam,
                                        pyramid: None,
                                        record_stats: vela_lighting::audit_probe::counts_on(),
                                    },
                                );
                            }
                            if self.combined_streams[i].total_dag_tiles > 0 {
                                gpu::prepare_dag_slot(
                                    &mut self.renderer.culler.shadow_combined_clusters[i],
                                    &device,
                                    queue,
                                    gpu::DagSlotPrepare {
                                        layouts: &self.renderer.culler.layouts,
                                        fallback_pyramid: &self.renderer.culler.fallback_pyramid,
                                        pool: pool_ref,
                                        jobs: gpu::GpuDagJobsRef {
                                            jobs: &self.combined_streams[i].dag_jobs,
                                            total_tiles: self.combined_streams[i].total_dag_tiles,
                                            total_groups: self.combined_streams[i].total_dag_groups,
                                            max_cut_clusters: self.combined_streams[i]
                                                .max_dag_cut_clusters
                                                .min(cluster_budget),
                                            max_cut_tris: self.combined_streams[i]
                                                .max_dag_cut_tris
                                                .min(shadow_budget),
                                        },
                                        cam: shd_cam,
                                        pyramid: None,
                                        record_stats: vela_lighting::audit_probe::counts_on(),
                                    },
                                );
                            }
                        }
                    }
                }
            }

            self.whole_batches.clear();
            let whole_stream = if occ_active
                && !self.color.draws.is_empty()
                && let Some(rows_buf) = &self.color.buffer
            {
                let mut running = 0u32;
                self.whole_batches.reserve(self.color.draws.len());
                for (d, &(lc, lh)) in self.color.draws.iter().zip(&self.color.draw_bounds) {
                    let Some(slot) = gpu.pool.slot(d.key) else {
                        continue;
                    };
                    let count = d.instances.len() as u32;
                    if count == 0 {
                        continue;
                    }
                    running = running.saturating_add(count);
                    self.whole_batches.push(gpu::GpuWholeBatch {
                        draw_base: [
                            slot.first_index,
                            slot.index_count,
                            slot.base_vertex,
                            d.instances.start,
                        ],
                        count_prefix: [count, running, 0, 0],
                        local_center: [lc[0], lc[1], lc[2], 0.0],
                        local_half: [lh[0], lh[1], lh[2], 0.0],
                    });
                }
                (!self.whole_batches.is_empty()).then_some(gpu::GpuWholeStreamRef {
                    batches: &self.whole_batches,
                    rows: rows_buf,
                    rows_generation: self.color.buffer_generation,
                    total_instances: running,
                })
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
        let shared = std::sync::Arc::clone(&self.scene_gpu);
        let mut gpu = lock_scene(&shared);
        gpu.instances.flush_scatter(encoder);
        {
            let pool = &gpu.pool;
            let mut draws = std::mem::take(&mut self.draws);
            resolve_draws(&self.color, pool, &mut draws[0]);
            #[cfg(feature = "csm")]
            for i in 0..csm::MAX_CASCADES {
                resolve_draws(&self.static_streams[i], pool, &mut draws[1 + i]);
                resolve_draws(&self.movable_streams[i], pool, &mut draws[5 + i]);
                resolve_draws(&self.combined_streams[i], pool, &mut draws[9 + i]);
            }
            #[cfg(feature = "csm")]
            if vela_lighting::audit_probe::counts_on() {
                let tri = |d: &[gpu::IndexedDraw]| -> (u64, u64, u64) {
                    d.iter().fold((0, 0, 0), |(n, inst, t), x| {
                        let k = u64::from(x.instances.end - x.instances.start);
                        (n + 1, inst + k, t + u64::from(x.index_count / 3) * k)
                    })
                };
                let args = |s: &Stream| -> (u64, u64) {
                    s.args.iter().fold((0, 0), |(n, t), a| {
                        (n + 1, t + u64::from(a[0] / 3) * u64::from(a[1]))
                    })
                };
                for i in 0..csm::MAX_CASCADES {
                    for (name, s, d) in [
                        ("static", &self.static_streams[i], &draws[1 + i]),
                        ("movable", &self.movable_streams[i], &draws[5 + i]),
                        ("combined", &self.combined_streams[i], &draws[9 + i]),
                    ] {
                        let (n, inst, t) = tri(d);
                        let (an, at) = args(s);
                        eprintln!(
                            "audit-stream {name}{i} whole_draws={n} whole_instances={inst} whole_tris={t} multi_draw_args={an} multi_draw_tris={at} flat_cluster_tris={} dag_jobs={} dag_leaf_tris={}",
                            s.total_gpu_tris,
                            s.dag_jobs.len() / 2,
                            s.max_dag_cut_tris
                        );
                    }
                }
                let (n, inst, t) = tri(&draws[0]);
                let (an, at) = args(&self.color);
                eprintln!(
                    "audit-stream main whole_draws={n} whole_instances={inst} whole_tris={t} multi_draw_args={an} multi_draw_tris={at} dag_jobs={} dag_leaf_tris={}",
                    self.color.dag_jobs.len() / 2,
                    self.color.max_dag_cut_tris
                );
            }
            let buffers = Some(gpu::MeshBuffers {
                vertices: &pool.vertices,
                indices: &pool.indices,
                instances: &self.instances_group,
            });
            let main_ref = stream_ref(buffers, &self.color, &draws[0]);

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

                gpu::ShadowPassInputs {
                    cascade_count,
                    caching_active,
                    rebuild_static_mask,
                    composite_clean_mask,
                    hit_mask,
                    static_streams: std::array::from_fn(|i| {
                        stream_ref(buffers, &self.static_streams[i], &draws[1 + i])
                    }),
                    movable_streams: std::array::from_fn(|i| {
                        stream_ref(buffers, &self.movable_streams[i], &draws[5 + i])
                    }),
                    combined_streams: std::array::from_fn(|i| {
                        stream_ref(buffers, &self.combined_streams[i], &draws[9 + i])
                    }),
                }
            };
            #[cfg(not(feature = "csm"))]
            let shadow_inputs = gpu::ShadowPassInputs::default();

            self.renderer
                .encode_frame(encoder, target, &main_ref, &shadow_inputs, clear);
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
        extracted.confirm_shadows_rendered(self.renderer.shadow_targets.generation);
    }
}

/// Group 1 of the mesh pipelines over the instance storage buffer.
#[cfg(feature = "gpu")]
pub fn instances_group(
    device: &w::Device,
    renderer: &gpu::LitRenderer,
    instances: &InstanceBuffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting instances"),
        layout: &renderer.instances_bgl,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: instances.buffer.as_entire_binding(),
        }],
    })
}

/// One pass's stream over the shared buffers.
#[cfg(feature = "gpu")]
pub fn stream_ref<'a>(
    buffers: Option<gpu::MeshBuffers<'a>>,
    stream: &'a Stream,
    draws: &'a [gpu::IndexedDraw],
) -> gpu::MeshStreamRef<'a> {
    gpu::MeshStreamRef {
        buffers,
        rows: stream.buffer.as_ref(),
        draws,
        indirect: stream.multi_draw(),
        candidates: stream
            .candidates()
            .map(|(draws, boxes, count)| gpu::Candidates {
                draws,
                boxes,
                count,
            }),
    }
}

/// Resolve the draws of a stream into pooled index ranges.
#[cfg(feature = "gpu")]
pub fn resolve_draws(stream: &Stream, pool: &GeometryPool, out: &mut Vec<gpu::IndexedDraw>) {
    out.clear();
    out.extend(stream.draws.iter().filter_map(|d| {
        let slot = pool.slot(d.key)?;
        Some(gpu::IndexedDraw {
            first_index: slot.first_index,
            index_count: slot.index_count,
            base_vertex: slot.base_vertex as i32,
            instances: d.instances.clone(),
        })
    }));
    // Without one multi-draw for the cluster runs, each becomes a draw of one instance.
    if stream.multi_draw().is_none() {
        out.extend(
            stream
                .args
                .iter()
                .map(|&[count, _, first, base, instance]| gpu::IndexedDraw {
                    first_index: first,
                    index_count: count,
                    base_vertex: base as i32,
                    instances: instance..instance + 1,
                }),
        );
    }
}
