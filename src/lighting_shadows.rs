//! CSM shadow stream upload, cache-coherent far-cascade movable staggering, and GPU cluster/DAG
//! slot preparation extracted from [`crate::lighting::LightingPipeline`].

use super::{
    LightingPipeline, LightingSettings, SceneLightingExtractor, SunLight,
    coverage::{RowCoverage, RowCoverages},
    csm, gpu,
    gpu_coverage::Coverage,
};
use crate::{
    gpu::{BufferTooLarge, GeometryPool, Stream, wgpu as w},
    view::{RenderList, lod::ROW_MASK},
};

#[path = "lighting_pose.rs"]
pub mod pose;
pub use pose::pose_digest;

/// Identity of a movable depth layer. Even during a stagger interval we
/// must never sample previously rasterized depth with a different projection.
#[derive(Clone, Copy, Default)]
pub struct MovableLayer {
    pub clip: glam::Mat4,
    pub content: (u32, u64),
    pub coverage: Option<super::receivers::ReceiverFootprint>,
    pub min_far_texels: f32,
    pub clustered: bool,
    /// [`pose_digest`] of the casters drawn.
    pub pose: Option<u64>,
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
    pub lod_scale: f32,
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
    /// [`LightingSettings::split_shadow_cutouts`].
    pub split_cutouts: bool,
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
        extracted.pose_checks = Default::default();
        let Some(cascades) = &extracted.cascades else {
            self.movable_update_mask = 0;
            return Ok(CsmFrameState {
                count: 0,
                lod_fade: 0.,
                lod_scale: settings.csm.lod_scale,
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

        self.forget_dropped_layers();

        let mut movable_update_mask = 0u8;
        let mut effective_movable_mask = 0u8;
        for i in 0..count {
            let bit = 1u8 << i;
            if caching {
                if (rebuild_mask & bit) != 0 {
                    let list = &extracted.static_lists[i];
                    self.static_streams[i].upload_tolerant(
                        device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: list.draw_rows(),
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        pool,
                        &mut self.refused_meshes,
                    )?;
                }
                let next = MovableLayer {
                    clip: cascades.movable_slices[i].view_projection,
                    content: extracted.shadow_content,
                    coverage: extracted.receivers[i],
                    min_far_texels: settings.csm.min_far_caster_texels,
                    clustered: settings.clustered_shadows,
                    pose: None,
                };
                let previous = self.movable_layers[i];
                let changed = next.content.0 == 0 || next.content != previous.content;
                let scheduled = cadence <= 1
                    || i < start_c
                    || (self.shadow_frame_parity as usize + i).is_multiple_of(cadence as usize);
                let due = (rebuild_mask & bit) != 0
                    || !self.movable_layer_valid[i]
                    || (changed && scheduled)
                    || !previous.covers(&next)
                    || shadow_page_state(pool, &self.movable_streams[i], extracted.shadow_lod_fade)
                        != ShadowPageState::Stable;
                // The compute hook has yet to run: `settle_poses` drops the update of a held pose.
                let posable = !due
                    && scheduled
                    && (extracted.movable_lists[i].batches.iter()).any(|b| b.geometry.deformable());
                if due || posable {
                    // Only encode() can validate this pending layer, including
                    // a transition to an empty layer (no depth pass needed).
                    if posable && self.movable_layer_nonempty[i] {
                        extracted.pose_checks[i] = Some(previous);
                    } else {
                        self.movable_layer_valid[i] = false;
                    }
                    self.movable_layers[i] = next;
                    movable_update_mask |= bit;
                    let list = &extracted.movable_lists[i];
                    self.movable_streams[i].upload_tolerant(
                        device,
                        queue,
                        crate::gpu::StreamInput {
                            rows: list.draw_rows(),
                            batches: &list.batches,
                            clusters: &[],
                            boxes: &[],
                        },
                        pool,
                        &mut self.refused_meshes,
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
                self.combined_streams[i].upload_tolerant(
                    device,
                    queue,
                    crate::gpu::StreamInput {
                        rows: list.draw_rows(),
                        batches: &list.batches,
                        clusters: &[],
                        boxes: &[],
                    },
                    pool,
                    &mut self.refused_meshes,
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
            lod_scale: settings.csm.lod_scale,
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
        let rows = RowCoverages {
            table: &ctx.view.table,
            split: ctx.split_cutouts,
            #[cfg(feature = "advanced-lighting")]
            materials: (self.materials.table.as_ref()).filter(|_| self.materials.has_cutouts),
        };
        for i in 0..state.count {
            let bit = 1u8 << i;
            let shd_hint = crate::gpu::DagCameraHint {
                eye: shd_dir,
                lod_fade: state.lod_fade,
                lod_scale: crate::view::lod::dag_demand_scale(
                    ctx.cascades.movable_slices[i]
                        .lod_error_scaled(i, state.lod_scale)
                        .recip(),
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
                                ctx.cascades.slices[i]
                                    .lod_error_scaled(i, state.lod_scale)
                                    .recip(),
                                state.lod_fade,
                            ),
                            ..shd_hint
                        }),
                    );
                    self.shadow_coverages.fixed[i] =
                        rows.mark(&mut self.static_streams[i], state.lod_fade);
                }
                if (state.movable_update_mask & bit) != 0 {
                    self.movable_streams[i].resolve_clusters_with_camera(
                        ctx.device,
                        ctx.queue,
                        ctx.pool,
                        ds,
                        Some(shd_hint),
                    );
                    self.shadow_coverages.movable[i] =
                        rows.mark(&mut self.movable_streams[i], state.lod_fade);
                }
            } else {
                self.combined_streams[i].resolve_clusters_with_camera(
                    ctx.device,
                    ctx.queue,
                    ctx.pool,
                    ds,
                    Some(shd_hint),
                );
                self.shadow_coverages.combined[i] =
                    rows.mark(&mut self.combined_streams[i], state.lod_fade);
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
                    // Its buffers still hold a count that nobody has read.
                    .filter(|&j| {
                        !self
                            .renderer
                            .culler
                            .lost
                            .is_unread(gpu::ShadowLayers::Static, j)
                    })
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
                    ctx.cascades.movable_slices[i]
                        .lod_error_scaled(i, ctx.state.lod_scale)
                        .recip(),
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
                        ShadowJobs {
                            stream: &self.static_streams[i],
                            coverage: self.shadow_coverages.fixed[i],
                        },
                        &self.renderer.culler.layouts,
                        &self.renderer.culler.stats_buf,
                        &self.renderer.culler.fallback_pyramid,
                        &ctx,
                        gpu::CullCamera {
                            scissor: None,
                            clip: ctx.cascades.slices[i].view_projection,
                            lod_scale: crate::view::lod::dag_demand_scale(
                                ctx.cascades.slices[i]
                                    .lod_error_scaled(i, ctx.state.lod_scale)
                                    .recip(),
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
                        ShadowJobs {
                            stream: &self.movable_streams[i],
                            coverage: self.shadow_coverages.movable[i],
                        },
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
                    ShadowJobs {
                        stream: &self.combined_streams[i],
                        coverage: self.shadow_coverages.combined[i],
                    },
                    &self.renderer.culler.layouts,
                    &self.renderer.culler.stats_buf,
                    &self.renderer.culler.fallback_pyramid,
                    &ctx,
                    shd_cam,
                );
            }
        }
        self.track_shadow_losses(&ctx.state);
    }

    /// Have the counts read of the layers that this frame draws and that may not fit whole.
    pub fn track_shadow_losses(&mut self, state: &CsmFrameState) {
        let culler = &mut self.renderer.culler;
        for i in 0..csm::MAX_CASCADES {
            let shown = i < state.count;
            for (kind, slot, used, mask) in [
                (
                    gpu::ShadowLayers::Static,
                    &culler.shadow_static_clusters[i],
                    shown && state.caching,
                    state.rebuild_mask,
                ),
                (
                    gpu::ShadowLayers::Movable,
                    &culler.shadow_movable_clusters[i],
                    shown && state.caching,
                    state.movable_update_mask,
                ),
                (
                    gpu::ShadowLayers::Combined,
                    &culler.shadow_combined_clusters[i],
                    shown && !state.caching,
                    u8::MAX,
                ),
            ] {
                // A cached layer keeps its count for as long as it is shown.
                if !used || mask & (1 << i) != 0 {
                    let may_overflow = used && slot.has_any() && slot.may_overflow;
                    culler.lost.layer_changed(kind, i, may_overflow);
                }
            }
        }
    }
}

/// Cluster jobs of one cascade, and which of them may discard.
#[derive(Clone, Copy)]
pub struct ShadowJobs<'a> {
    pub stream: &'a Stream,
    pub coverage: Coverage,
}

/// Prepare one shadow cascade slot's flat clusters and virtual DAG tiles.
pub fn prepare_one_shadow_slot(
    slot: &mut gpu::ClusterSlotBuffers,
    ShadowJobs { stream, coverage }: ShadowJobs<'_>,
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
            coverage,
        },
        gpu::GpuDagJobsRef {
            jobs: &stream.dag_jobs,
            lod_fade: ctx.state.lod_fade,
            total_tiles: stream.total_dag_tiles,
            total_groups: stream.total_dag_groups,
            max_cut_clusters: stream.max_dag_cut_clusters.min(ctx.cluster_budget),
            max_cut_tris: stream.max_dag_cut_tris.min(ctx.shadow_budget),
            over_budget: stream.max_dag_cut_clusters > ctx.cluster_budget
                || stream.max_dag_cut_tris > ctx.shadow_budget,
        },
    );
}

/// The cuts in the static layers that are reused as they are.
#[cfg(feature = "shadow-cache")]
pub fn cached_shadow_cuts<'a>(
    streams: &'a [Stream; csm::MAX_CASCADES],
    cache: &vela_lighting::cache::ShadowCache,
) -> [crate::streaming::CachedCut<'a>; csm::MAX_CASCADES] {
    use crate::streaming::CachedCut;
    std::array::from_fn(|i| match cache.entries[i].static_valid {
        true => CachedCut {
            since: streams[i].resolved_frame,
            min_errors: &streams[i].dag_min_errors,
        },
        false => CachedCut::default(),
    })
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

/// Resolve the draws of a caster list. Those that may discard follow the others, which need no
/// fragment stage; per-instance and cluster job buffers keep their order. `masked`: any may, by
/// its material. Else those between two levels of detail do.
pub fn resolve_shadow_draws(
    stream: &Stream,
    list: &super::CasterList,
    pool: &GeometryPool,
    masked: bool,
    draws: &mut Vec<gpu::IndexedDraw>,
) {
    super::resolve_draws(stream, pool, draws);
    if masked {
        draws.iter_mut().for_each(|draw| draw.lod_masked = true);
    } else if list.fading > 0 {
        for draw in draws.iter_mut() {
            draw.lod_masked = list.lod_rows[draw.instances.start as usize] > ROW_MASK;
        }
        draws.sort_unstable_by_key(|d| d.lod_masked);
    }
}

/// Resolve the draws of a caster list, splitting each batch into contiguous runs by per-row
/// coverage: solid draws first (no fragment stage), cutout draws after, transparent rows omitted.
pub fn resolve_shadow_draws_for_coverage(
    stream: &Stream,
    list: &super::CasterList,
    pool: &GeometryPool,
    rows: RowCoverages<'_>,
    draws: &mut Vec<gpu::IndexedDraw>,
    cutouts: &mut Vec<gpu::IndexedDraw>,
) {
    if !rows.split {
        super::resolve_draws(stream, pool, draws);
        draws.iter_mut().for_each(|draw| draw.lod_masked = true);
        return;
    }
    if !rows.by_material() {
        resolve_shadow_draws(stream, list, pool, false, draws);
        return;
    }
    draws.clear();
    cutouts.clear();
    let draw_rows = list.draw_rows();
    draws.reserve(stream.draws.len());
    for d in &stream.draws {
        let Some(slot) = pool.slot(d.key) else {
            continue;
        };
        let mut start = d.instances.start;
        let Some(slice) = draw_rows.get(start as usize..d.instances.end as usize) else {
            continue;
        };
        for run in slice.chunk_by(|&a, &b| rows.of(a) == rows.of(b)) {
            let len = run.len() as u32;
            match rows.of(run[0]) {
                RowCoverage::Solid => draws.push(gpu::IndexedDraw {
                    first_index: slot.first_index,
                    index_count: slot.index_count,
                    base_vertex: slot.base_vertex as i32,
                    instances: start..start + len,
                    lod_masked: false,
                }),
                RowCoverage::Cutout => cutouts.push(gpu::IndexedDraw {
                    first_index: slot.first_index,
                    index_count: slot.index_count,
                    base_vertex: slot.base_vertex as i32,
                    instances: start..start + len,
                    lod_masked: true,
                }),
                RowCoverage::Nothing => {}
            }
            start += len;
        }
    }
    if stream.multi_draw().is_none() {
        for &[count, _, first, base, instance] in &stream.args {
            let Some(&packed) = draw_rows.get(instance as usize) else {
                continue;
            };
            match rows.of(packed) {
                RowCoverage::Solid => draws.push(gpu::IndexedDraw {
                    first_index: first,
                    index_count: count,
                    base_vertex: base as i32,
                    instances: instance..instance + 1,
                    lod_masked: false,
                }),
                RowCoverage::Cutout => cutouts.push(gpu::IndexedDraw {
                    first_index: first,
                    index_count: count,
                    base_vertex: base as i32,
                    instances: instance..instance + 1,
                    lod_masked: true,
                }),
                RowCoverage::Nothing => {}
            }
        }
    }
    draws.append(cutouts);
}

/// Changes whenever a slot of `pool` may have moved or gone.
pub fn slot_layout(pool: &GeometryPool) -> [u64; 3] {
    [pool.generation, pool.vertex_moves, pool.slots.len() as u64]
}

/// Point the whole meshes of `draws`, resolved earlier from `stream`, at where `pool` holds them
/// now, and drop those it no longer has.
pub fn rebase_shadow_draws(
    stream: &Stream,
    pool: &GeometryPool,
    draws: &mut Vec<gpu::IndexedDraw>,
) {
    draws.retain_mut(|draw| {
        let row = draw.instances.start;
        let batch = stream.draws.partition_point(|d| d.instances.end <= row);
        let Some(whole) = (stream.draws.get(batch)).filter(|d| d.instances.contains(&row)) else {
            // A cluster run: its range is part of the arguments of the stream.
            return true;
        };
        let Some(slot) = pool.slot(whole.key) else {
            return false;
        };
        draw.first_index = slot.first_index;
        draw.index_count = slot.index_count;
        draw.base_vertex = slot.base_vertex as i32;
        true
    });
}

impl LightingPipeline {
    /// Whether whole meshes cast shadows with the fragment stage that can discard: some
    /// material is not opaque. Clusters tell it for each one, see [`RowCoverages::mark`].
    pub fn masks_shadows(&self) -> bool {
        #[cfg(feature = "advanced-lighting")]
        let by_material = self.materials.has_cutouts;
        #[cfg(not(feature = "advanced-lighting"))]
        let by_material = false;
        by_material || !self.splits_shadow_cutouts
    }

    /// Resolve whole-mesh shadow draws for every drawn CSM cascade and dirty local shadow slot
    /// during `prepare`, where per-row material coverage is available from `view`.
    pub fn resolve_prepared_shadow_draws(
        &mut self,
        extracted: &mut SceneLightingExtractor,
        pool: &GeometryPool,
        view: &RenderList,
        split_cutouts: bool,
        caching: bool,
    ) {
        let rows = RowCoverages {
            table: &view.table,
            split: split_cutouts,
            #[cfg(feature = "advanced-lighting")]
            materials: (self.materials.table.as_ref()).filter(|_| self.materials.has_cutouts),
        };
        self.shadow_slot_layout = slot_layout(pool);
        let shadow_draws = &mut self.draws[1..];
        let cutouts = &mut self.shadow_cutout_draws;
        #[cfg(feature = "shadow-cache")]
        let rebuild = extracted.cache_plan.rebuild_static_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let rebuild = 0x0Fu8;
        for i in 0..extracted.cascades.map_or(0, |c| c.count) {
            let bit = 1u8 << i;
            if caching && rebuild & bit != 0 {
                resolve_shadow_draws_for_coverage(
                    &self.static_streams[i],
                    &extracted.static_lists[i],
                    pool,
                    rows,
                    &mut shadow_draws[i],
                    cutouts,
                );
            }
            if caching && self.movable_update_mask & bit != 0 {
                resolve_shadow_draws_for_coverage(
                    &self.movable_streams[i],
                    &extracted.movable_lists[i],
                    pool,
                    rows,
                    &mut shadow_draws[4 + i],
                    cutouts,
                );
                let has_whole = !shadow_draws[4 + i].is_empty()
                    || self.movable_streams[i].multi_draw().is_some();
                let has_clusters = !self.movable_streams[i].cluster_jobs.is_empty()
                    || !self.movable_streams[i].dag_jobs.is_empty();
                if !has_whole && !has_clusters {
                    extracted.movable_cascade_mask &= !bit;
                    self.movable_layer_nonempty[i] = false;
                }
            }
            if !caching {
                resolve_shadow_draws_for_coverage(
                    &self.combined_streams[i],
                    &extracted.combined_lists[i],
                    pool,
                    rows,
                    &mut shadow_draws[8 + i],
                    cutouts,
                );
            }
        }
        #[cfg(feature = "local-shadows")]
        if extracted.local_shadows.dirty_mask != 0 {
            let ls = &extracted.local_shadows;
            let mut resolve_mask =
                |mut m: u32,
                 s: &[Stream],
                 l: &[super::CasterList],
                 d: &mut [Vec<gpu::IndexedDraw>]| {
                    while m != 0 {
                        let slot = m.trailing_zeros() as usize;
                        m &= m - 1;
                        resolve_shadow_draws_for_coverage(
                            &s[slot],
                            &l[slot],
                            pool,
                            rows,
                            &mut d[slot],
                            cutouts,
                        );
                    }
                };
            resolve_mask(
                ls.static_dirty_mask,
                &self.local_shadow_streams,
                &ls.static_lists,
                &mut self.local_shadow_draws,
            );
            resolve_mask(
                ls.movable_dirty_mask,
                &self.local_movable_streams,
                &ls.movable_lists,
                &mut self.local_movable_draws,
            );
        }
    }

    /// Another renderer that shares the pool may upload between `prepare` and `encode` of this
    /// one. Where that moved slots, the shadow draws follow them.
    pub fn follow_moved_slots(&mut self, pool: &GeometryPool) {
        let layout = slot_layout(pool);
        if layout == self.shadow_slot_layout {
            return;
        }
        self.shadow_slot_layout = layout;
        let streams = (self.static_streams.iter())
            .chain(&self.movable_streams)
            .chain(&self.combined_streams);
        for (stream, draws) in streams.zip(&mut self.draws[1..]) {
            rebase_shadow_draws(stream, pool, draws);
        }
        #[cfg(feature = "local-shadows")]
        for (stream, draws) in (self.local_shadow_streams.iter())
            .zip(&mut self.local_shadow_draws)
            .chain((self.local_movable_streams.iter()).zip(&mut self.local_movable_draws))
        {
            rebase_shadow_draws(stream, pool, draws);
        }
    }

    /// [`resolve_shadow_draws`] of every cascade that is drawn: static, movable and combined
    /// lists, four of each.
    pub fn resolve_cascade_draws(
        &self,
        extracted: &SceneLightingExtractor,
        pool: &GeometryPool,
        masked: bool,
        draws: &mut [Vec<gpu::IndexedDraw>],
    ) {
        #[cfg(feature = "shadow-cache")]
        let (caching, rebuild) = (
            extracted.cache_plan.caching_active,
            extracted.cache_plan.rebuild_static_mask,
        );
        #[cfg(not(feature = "shadow-cache"))]
        let (caching, rebuild) = (false, 0x0Fu8);
        let (fixed, movable, combined) = (
            (&self.static_streams, &extracted.static_lists),
            (&self.movable_streams, &extracted.movable_lists),
            (&self.combined_streams, &extracted.combined_lists),
        );
        for i in 0..extracted.cascades.map_or(0, |c| c.count) {
            let bit = 1 << i;
            for (first, (streams, lists), drawn) in [
                (0, fixed, caching && rebuild & bit != 0),
                (4, movable, caching && self.movable_update_mask & bit != 0),
                (8, combined, !caching),
            ] {
                if drawn {
                    let out = &mut draws[first + i];
                    resolve_shadow_draws(&streams[i], &lists[i], pool, masked, out);
                }
            }
        }
    }
}
