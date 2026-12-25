//! CSM shadow stream upload, cache-coherent far-cascade movable staggering, and GPU cluster/DAG
//! slot preparation extracted from [`crate::lighting::LightingPipeline`].

use super::{LightingPipeline, LightingSettings, SceneLightingExtractor, SunLight, csm, gpu};
use crate::{
    gpu::{BufferTooLarge, GeometryPool, Stream, wgpu as w},
    view::RenderList,
};

/// Identity of a movable depth layer. Even during a stagger interval we
/// must never sample previously rasterized depth with a different projection.
#[derive(Clone, Copy, Default)]
pub struct MovableLayer {
    pub clip: glam::Mat4,
    pub content: (u32, u64),
    pub coverage: Option<super::receivers::ReceiverFootprint>,
    pub min_far_texels: f32,
    pub clustered: bool,
}

impl MovableLayer {
    pub fn covers(&self, next: &Self) -> bool {
        self.clip == next.clip
            && self.min_far_texels == next.min_far_texels
            && self.clustered == next.clustered
            && match (&self.coverage, &next.coverage) {
                (Some(old), Some(required)) => old.covers(required),
                (None, None) => true,
                _ => false,
            }
    }
}

/// Active shadow frame dispatch state computed in [`LightingPipeline::upload_csm_streams`].
pub struct CsmFrameState {
    pub count: usize,
    pub lod_fade: f32,
    pub caching: bool,
    pub rebuild_mask: u8,
    pub movable_update_mask: u8,
}

/// Bundled context for preparing all CSM shadow cluster & DAG slots in one frame.
pub struct ShadowSlotPrepCtx<'a> {
    pub receiver_rects: [Option<[u32; 4]>; csm::MAX_CASCADES],
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub pool_ref: gpu::GpuClusterPoolRef<'a>,
    pub cascades: &'a csm::CascadeSet,
    pub sun: SunLight,
    pub state: CsmFrameState,
    pub cluster_budget: u32,
    pub shadow_budget: u32,
}

/// Bundled context for resolving CSM shadow cluster & DAG cuts.
pub struct ShadowResolveCtx<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub pool: &'a GeometryPool,
    pub view: &'a RenderList,
    pub cascades: &'a csm::CascadeSet,
    pub sun: SunLight,
}

impl LightingPipeline {
    /// Compute cache-coherent per-cascade movable update mask and upload active shadow streams.
    pub fn upload_csm_streams(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        extracted: &mut SceneLightingExtractor,
        settings: &LightingSettings,
    ) -> Result<CsmFrameState, BufferTooLarge> {
        self.shadow_frame_parity = self.shadow_frame_parity.wrapping_add(1);
        let Some(cascades) = &extracted.cascades else {
            self.movable_update_mask = 0;
            return Ok(CsmFrameState {
                count: 0,
                lod_fade: 0.,
                caching: false,
                rebuild_mask: 0,
                movable_update_mask: 0,
            });
        };
        let count = cascades.count.min(csm::MAX_CASCADES);
        #[cfg(feature = "shadow-cache")]
        let (caching, rebuild_mask, cadence, start_c) = (
            extracted.cache_plan.caching_active,
            extracted.cache_plan.rebuild_static_mask,
            settings.cache.far_movable_cadence,
            settings.cache.far_movable_start_cascade as usize,
        );
        #[cfg(not(feature = "shadow-cache"))]
        let (caching, rebuild_mask, cadence, start_c) = (false, 0x0Fu8, 1u8, csm::MAX_CASCADES);

        let target_resized = self.movable_target_gen != self.renderer.shadow_targets.generation
            || settings.csm.shadow_size.max(1) != self.renderer.shadow_targets.size;
        if !caching || target_resized {
            self.movable_layer_valid = [false; csm::MAX_CASCADES];
            self.movable_layer_nonempty = [false; csm::MAX_CASCADES];
            self.movable_target_gen = self.renderer.shadow_targets.generation;
        }

        let mut movable_update_mask = 0u8;
        let mut effective_movable_mask = 0u8;
        for i in 0..count {
            let bit = 1u8 << i;
            if caching {
                if (rebuild_mask & bit) != 0 {
                    let list = &extracted.static_lists[i];
                    self.static_streams[i].upload(
                        device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: list.draw_rows(),
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        pool,
                    )?;
                }
                let next = MovableLayer {
                    clip: cascades.movable_slices[i].view_projection,
                    content: extracted.shadow_content,
                    coverage: extracted.receivers[i],
                    min_far_texels: settings.csm.min_far_caster_texels,
                    clustered: settings.clustered_shadows,
                };
                let previous = &self.movable_layers[i];
                let changed = next.content.0 == 0
                    || next.content != previous.content
                    || extracted.movable_lists[i]
                        .batches
                        .iter()
                        .any(|b| b.geometry.deformable());
                let scheduled = cadence <= 1
                    || i < start_c
                    || (self.shadow_frame_parity as usize + i).is_multiple_of(cadence as usize);
                let due = (rebuild_mask & bit) != 0
                    || !self.movable_layer_valid[i]
                    || (changed && scheduled)
                    || !previous.covers(&next)
                    || shadow_page_state(pool, &self.movable_streams[i], extracted.shadow_lod_fade)
                        != ShadowPageState::Stable;
                if due {
                    // Only encode() can validate this pending layer, including
                    // a transition to an empty layer (no depth pass needed).
                    self.movable_layer_valid[i] = false;
                    self.movable_layers[i] = next;
                    movable_update_mask |= bit;
                    let list = &extracted.movable_lists[i];
                    self.movable_streams[i].upload(
                        device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: list.draw_rows(),
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        pool,
                    )?;
                    let nonempty = (extracted.movable_cascade_mask & bit) != 0;
                    self.movable_layer_nonempty[i] = nonempty;
                    if nonempty {
                        effective_movable_mask |= bit;
                    }
                } else if self.movable_layer_nonempty[i] {
                    effective_movable_mask |= bit;
                }
            } else {
                movable_update_mask |= bit;
                let list = &extracted.combined_lists[i];
                self.combined_streams[i].upload(
                    device,
                    queue,
                    crate::gpu::StreamInput {
                        rows: list.draw_rows(),
                        batches: &list.batches,
                        clusters: &[],
                        boxes: &[],
                    },
                    pool,
                )?;
            }
        }
        if caching {
            extracted.movable_cascade_mask = effective_movable_mask;
        }
        self.movable_update_mask = movable_update_mask;
        Ok(CsmFrameState {
            count,
            lod_fade: extracted.shadow_lod_fade,
            caching,
            rebuild_mask,
            movable_update_mask,
        })
    }

    /// Resolve per-cascade shadow cluster & DAG cuts using ortho texel-derived error hints.
    pub fn resolve_csm_clusters(&mut self, ctx: ShadowResolveCtx<'_>, state: &CsmFrameState) {
        let immediate = matches!(
            ctx.pool.policy,
            crate::streaming::StreamingPolicy::Immediate
        );
        let ds = &ctx.view.table.double_sided;
        let shd_dir = -ctx.sun.direction.normalize_or_zero();
        for i in 0..state.count {
            let bit = 1u8 << i;
            let shd_hint = crate::gpu::DagCameraHint {
                eye: shd_dir,
                lod_fade: state.lod_fade,
                lod_scale: crate::view::lod::dag_demand_scale(
                    ctx.cascades.movable_slices[i].lod_error(i).recip(),
                    state.lod_fade,
                ),
                is_ortho: true,
                immediate,
                instances: &ctx.view.table.instances,
            };
            if state.caching {
                if (state.rebuild_mask & bit) != 0 {
                    self.static_streams[i].resolve_clusters_with_camera(
                        ctx.device,
                        ctx.queue,
                        ctx.pool,
                        ds,
                        Some(crate::gpu::DagCameraHint {
                            lod_scale: crate::view::lod::dag_demand_scale(
                                ctx.cascades.slices[i].lod_error(i).recip(),
                                state.lod_fade,
                            ),
                            ..shd_hint
                        }),
                    );
                }
                if (state.movable_update_mask & bit) != 0 {
                    self.movable_streams[i].resolve_clusters_with_camera(
                        ctx.device,
                        ctx.queue,
                        ctx.pool,
                        ds,
                        Some(shd_hint),
                    );
                }
            } else {
                self.combined_streams[i].resolve_clusters_with_camera(
                    ctx.device,
                    ctx.queue,
                    ctx.pool,
                    ds,
                    Some(shd_hint),
                );
            }
        }
    }

    /// Prepare active CSM GPU cluster & DAG culler slots, shrinking idle static/unused slots.
    pub fn prepare_csm_gpu_slots(&mut self, ctx: ShadowSlotPrepCtx<'_>) {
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
        // Static slots own only transient cull state: cached depths live in
        // the texture array. Lend idle slots to rebuilding layers, never to
        // two simultaneous passes. Move the bind groups with their buffers.
        if ctx.state.caching {
            let slots = &mut self.renderer.culler.shadow_static_clusters;
            let mask = ctx.state.rebuild_mask;
            for i in 0..ctx.state.count {
                if mask & (1 << i) == 0 {
                    continue;
                }
                let requested = self.static_streams[i]
                    .total_gpu_tris
                    .saturating_add(
                        self.static_streams[i]
                            .max_dag_cut_tris
                            .min(ctx.shadow_budget),
                    )
                    .saturating_mul(3);
                if slots[i].indices_cap >= requested {
                    continue;
                }
                if let Some(donor) = (0..slots.len())
                    .filter(|&j| mask & (1 << j) == 0)
                    .max_by_key(|&j| slots[j].indices_cap)
                    && slots[donor].indices_cap > slots[i].indices_cap
                {
                    slots.swap(i, donor);
                    self.static_idle_frames.swap(i, donor);
                }
            }
        }
        let shd_size = [self.renderer.shadow_targets.size.max(1); 2];
        let shd_dir = -ctx.sun.direction.normalize_or_zero();
        for i in 0..ctx.state.count {
            let bit = 1u8 << i;
            let shd_cam = gpu::CullCamera {
                scissor: ctx.receiver_rects[i],
                clip: ctx.cascades.movable_slices[i].view_projection,
                view: glam::Mat4::IDENTITY,
                proj: glam::Mat4::IDENTITY,
                eye: shd_dir,
                lod_scale: crate::view::lod::dag_demand_scale(
                    ctx.cascades.movable_slices[i].lod_error(i).recip(),
                    ctx.state.lod_fade,
                ),
                near: 0.0,
                is_ortho: true,
                size: shd_size,
            };
            if ctx.state.caching {
                self.renderer.culler.shadow_combined_clusters[i].shrink_to_idle(ctx.device);
                if (ctx.state.rebuild_mask & bit) != 0 {
                    self.static_idle_frames[i] = 0;
                    prepare_one_shadow_slot(
                        &mut self.renderer.culler.shadow_static_clusters[i],
                        &self.static_streams[i],
                        &self.renderer.culler.layouts,
                        &self.renderer.culler.stats_buf,
                        &self.renderer.culler.fallback_pyramid,
                        &ctx,
                        gpu::CullCamera {
                            scissor: None,
                            clip: ctx.cascades.slices[i].view_projection,
                            lod_scale: crate::view::lod::dag_demand_scale(
                                ctx.cascades.slices[i].lod_error(i).recip(),
                                ctx.state.lod_fade,
                            ),
                            ..shd_cam
                        },
                    );
                } else {
                    // Keep the high-water slot through ordinary 8–30 frame
                    // revisit intervals, then release it on a stationary view.
                    let idle = &mut self.static_idle_frames[i];
                    *idle = idle.saturating_add(1);
                    if *idle == 60 {
                        self.renderer.culler.shadow_static_clusters[i].shrink_to_idle(ctx.device);
                    }
                }
                if (ctx.state.movable_update_mask & bit) != 0 {
                    prepare_one_shadow_slot(
                        &mut self.renderer.culler.shadow_movable_clusters[i],
                        &self.movable_streams[i],
                        &self.renderer.culler.layouts,
                        &self.renderer.culler.stats_buf,
                        &self.renderer.culler.fallback_pyramid,
                        &ctx,
                        shd_cam,
                    );
                }
            } else {
                self.renderer.culler.shadow_static_clusters[i].shrink_to_idle(ctx.device);
                self.renderer.culler.shadow_movable_clusters[i].shrink_to_idle(ctx.device);
                prepare_one_shadow_slot(
                    &mut self.renderer.culler.shadow_combined_clusters[i],
                    &self.combined_streams[i],
                    &self.renderer.culler.layouts,
                    &self.renderer.culler.stats_buf,
                    &self.renderer.culler.fallback_pyramid,
                    &ctx,
                    shd_cam,
                );
            }
        }
    }
}

/// Prepare one shadow cascade slot's flat clusters and virtual DAG tiles.
pub fn prepare_one_shadow_slot(
    slot: &mut gpu::ClusterSlotBuffers,
    stream: &Stream,
    layouts: &gpu::CullLayouts,
    stats_buf: &w::Buffer,
    fallback_pyramid: &w::TextureView,
    ctx: &ShadowSlotPrepCtx<'_>,
    shd_cam: gpu::CullCamera,
) {
    gpu::GpuClusterCuller::prepare_geometry_slot(
        slot,
        ctx.device,
        ctx.queue,
        gpu::ClusterSlotPrepare {
            layouts,
            stats_buf,
            fallback_pyramid,
            pool: ctx.pool_ref,
            jobs: gpu::GpuClusterJobsRef {
                jobs: &stream.cluster_jobs,
                total_clusters: stream.total_gpu_clusters,
                total_tris: stream.total_gpu_tris,
            },
            cam: shd_cam,
            pyramid: None,
            record_stats: false,
            coverage: super::gpu_coverage::Coverage::Cutout,
        },
        gpu::GpuDagJobsRef {
            jobs: &stream.dag_jobs,
            lod_fade: ctx.state.lod_fade,
            total_tiles: stream.total_dag_tiles,
            total_groups: stream.total_dag_groups,
            max_cut_clusters: stream.max_dag_cut_clusters.min(ctx.cluster_budget),
            max_cut_tris: stream.max_dag_cut_tris.min(ctx.shadow_budget),
        },
    );
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShadowPageState {
    Stable,
    Changed,
    Fading,
}

/// The last frame must draw the fully refined cut before the layer can be
/// reused. An eviction only requires one refresh. No history textures needed.
pub fn shadow_page_state(pool: &GeometryPool, stream: &Stream, width: f32) -> ShadowPageState {
    if stream.dag_min_errors.is_empty()
        || matches!(pool.policy, crate::streaming::StreamingPolicy::Immediate)
    {
        return ShadowPageState::Stable;
    }
    let now = pool.streamer.frame_counter;
    let mut state = ShadowPageState::Stable;
    let horizon = if width > 0. {
        crate::streaming::ADMISSION_FRAMES
    } else {
        1
    };
    for asset in &pool.streamer.assets {
        if now.wrapping_sub(asset.changed_frame) >= horizon {
            continue;
        }
        // A camera may request details far below a shadow texel. Inspect
        // all runs, including separate masked and opaque batches of one mesh.
        let Some(threshold) = stream
            .dag_min_errors
            .iter()
            .filter_map(|&(key, error)| (key == asset.key).then_some(error))
            .reduce(f32::min)
        else {
            continue;
        };
        // Re-registering an asset (e.g. pool repack) resets its residency
        // to the root without emitting individual group eviction records.
        if asset.changed_frame == now && asset.admitted_frame.is_none() {
            state = ShadowPageState::Changed;
        }
        for change in &asset.changes {
            let age = now.wrapping_sub(change.frame);
            if age < horizon && change.admitted >= threshold {
                if age + 1 < horizon {
                    return ShadowPageState::Fading;
                }
                state = ShadowPageState::Changed;
            }
            if age == 0 && change.evicted >= threshold {
                state = ShadowPageState::Changed;
            }
        }
    }
    state
}

/// Only blended batches need a fragment stage. Resolve then partition the
/// small draw list, without reordering per-instance or cluster job buffers.
pub fn resolve_shadow_draws(
    stream: &Stream,
    list: &super::CasterList,
    pool: &GeometryPool,
    draws: &mut Vec<gpu::IndexedDraw>,
) {
    super::resolve_draws(stream, pool, draws);
    if list.fading > 0 {
        for draw in draws.iter_mut() {
            draw.lod_masked =
                list.lod_rows[draw.instances.start as usize] > crate::view::lod::ROW_MASK;
        }
        draws.sort_unstable_by_key(|d| d.lod_masked);
    }
}
