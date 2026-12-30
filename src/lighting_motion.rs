//! Per-view rigid motion. The steady-state path visits only dirty instance rows.
use crate::{
    geometry::Mesh,
    post::{MotionTransform, PostFrame},
    scene::{Object, Scene},
    view::{Instance, InstanceTable},
};
use glam::{Affine3A, DAffine3, DMat4, DVec3, Mat4, Vec3};
use std::collections::HashMap;

pub type Rows = [[f32; 4]; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Stationary,
    Translation,
    Affine,
}

/// Compare all three affine rows before unpacking either matrix. Lane 3 is
/// translation; the other lanes form the linear part. IEEE equality treats
/// signed zero as stationary and never silently accepts a NaN.
#[inline]
pub fn classify(a: &Rows, b: &Rows) -> Change {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (same, linear) = {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled at compile time. Each unaligned load reads
        // exactly four initialized f32s within one borrowed row.
        unsafe {
            let eq = |i: usize| vceqq_f32(vld1q_f32(a[i].as_ptr()), vld1q_f32(b[i].as_ptr()));
            let lanes = vandq_u32(eq(0), vandq_u32(eq(1), eq(2)));
            (
                vminvq_u32(lanes) != 0,
                vminvq_u32(vsetq_lane_u32::<3>(u32::MAX, lanes)) != 0,
            )
        }
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let (same, linear) = {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is enabled. The unaligned reads stay within the
        // respective four-float arrays and do not modify either input.
        unsafe {
            let eq =
                |i: usize| _mm_cmpeq_ps(_mm_loadu_ps(a[i].as_ptr()), _mm_loadu_ps(b[i].as_ptr()));
            let mask = _mm_movemask_ps(_mm_and_ps(eq(0), _mm_and_ps(eq(1), eq(2))));
            (mask == 15, mask & 7 == 7)
        }
    };
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    let (same, linear) = (a == b, a.iter().zip(b).all(|(x, y)| x[..3] == y[..3]));
    if same {
        Change::Stationary
    } else if linear {
        Change::Translation
    } else {
        Change::Affine
    }
}

/// Takes a point of an object from where it is to where it was. The translation is in `f64`: far
/// from zero its parts are as large as the distance and nearly cancel, and `f32` would leave an
/// error of millimetres. An error of the turn grows only with the distance from the object.
#[inline]
pub fn way_back(old: &Affine3A, current: &Affine3A) -> DMat4 {
    let turn = (old.matrix3 * current.matrix3.inverse()).as_dmat3();
    let shift = old.translation.as_dvec3() - turn * current.translation.as_dvec3();
    DMat4::from(DAffine3::from_mat3_translation(turn, shift))
}

#[derive(Clone, Copy)]
pub struct Pose {
    pub object: Object,
    /// Zero for Mesh; one-based local transform index for InstancedMesh.
    pub instance: u32,
    pub rows: Rows,
}

#[cfg(feature = "gpu-skinning")]
#[path = "lighting_deformation.rs"]
pub mod deformation;

#[derive(Default)]
pub struct MotionHistory {
    #[cfg(feature = "gpu-skinning")]
    pub deformation: deformation::DeformationHistory,
    /// [`Scene::origin`] that the last frame and its poses belong to.
    pub origin: [f64; 3],
    pub table_id: u32,
    pub version: u64,
    /// Full table rebuilds seen: a rebuild leaves no list of the rows it changed.
    pub rebuilds: u64,
    pub poses: Vec<Pose>,
    pub transforms: Vec<MotionTransform>,
    /// Only populated on structural changes, never on ordinary animation.
    pub displaced: HashMap<(Object, u32), Rows>,
    #[cfg(feature = "transmission")]
    pub lenses: HashMap<Object, Affine3A>,
    #[cfg(feature = "transmission")]
    pub prior_lenses: HashMap<Object, Affine3A>,
    #[cfg(feature = "clouds")]
    pub clouds: HashMap<Object, crate::cloud::CloudInstance>,
    #[cfg(feature = "clouds")]
    pub prior_clouds: HashMap<Object, crate::cloud::CloudInstance>,
}

impl MotionHistory {
    /// Restate the last frame after [`Scene::rebase_origin`]: a point of it lies `shift`
    /// closer in the new coordinates. An object that kept its numbers did move.
    pub fn follow_origin(
        &mut self,
        shift: glam::DVec3,
        table: &InstanceTable,
        previous: &mut Option<PostFrame>,
    ) {
        if let Some(frame) = previous {
            let back = glam::DMat4::from_translation(shift);
            frame.view = (frame.view.as_dmat4() * back).as_mat4();
        }
        for (row, pose) in self.poses.iter_mut().enumerate() {
            let now = table.instances.get(row).map(|item| &item.rows);
            for (axis, shift) in shift.to_array().into_iter().enumerate() {
                let old = pose.rows[axis][3];
                let moved = (f64::from(old) - shift) as f32;
                // Rounding at the old distance is not a motion.
                let slack = 4. * f32::EPSILON * old.abs().max(moved.abs());
                pose.rows[axis][3] = now
                    .map(|rows| rows[axis][3])
                    .filter(|now| (now - moved).abs() <= slack)
                    .unwrap_or(moved);
            }
        }
        // Rows that are not dirty may have moved too: compare all of them.
        self.version = table.version.wrapping_sub(2);
        #[cfg(feature = "transmission")]
        for world in self.lenses.values_mut() {
            world.translation -= shift.as_vec3a();
        }
        #[cfg(feature = "clouds")]
        for cloud in self.clouds.values_mut() {
            for (old, shift) in cloud.pos_scale.iter_mut().zip(shift.to_array()) {
                *old -= shift as f32;
            }
        }
    }

    /// Visibility rows are compacted by frustum culling. Match the previous
    /// surface by object generation, never by its transient GPU index.
    #[cfg(feature = "transmission")]
    pub fn capture_lenses(
        &mut self,
        optics: &super::optics::SceneOptics,
        frame: PostFrame,
        previous: Option<PostFrame>,
    ) {
        if self.lenses.is_empty() && optics.visible_indices.is_empty() {
            return;
        }
        std::mem::swap(&mut self.prior_lenses, &mut self.lenses);
        self.lenses.clear();
        self.lenses.reserve(optics.visible_indices.len());
        self.transforms
            .reserve(optics.visible_indices.len().min(64));
        let mut projection = None;
        for (index, &k) in optics.visible_indices.iter().enumerate() {
            let id = optics.objects[k];
            let lens = &optics.lenses[k];
            self.lenses.insert(id, lens.world);
            let Some(old_frame) = previous else { continue };
            let previous_from_current = match self.prior_lenses.get(&id) {
                Some(&old) if old == lens.world => continue,
                Some(&old) => {
                    let &mut (clip, inverse) = projection.get_or_insert_with(|| {
                        (
                            old_frame.projection.as_dmat4() * old_frame.view.as_dmat4(),
                            frame.view.as_dmat4().inverse() * frame.projection.as_dmat4().inverse(),
                        )
                    });
                    (clip * way_back(&old, &lens.world) * inverse).as_mat4()
                }
                None => Mat4::ZERO,
            };
            self.transforms.push(MotionTransform {
                row: 0x2000_0000 + index as u32,
                previous_from_current,
            });
        }
    }

    /// Match visible clouds by generation-checked object, not by draw order.
    /// IDs above the 26-bit mesh range share the sparse motion lookup.
    #[cfg(feature = "clouds")]
    pub fn capture_clouds(
        &mut self,
        list: &crate::view::RenderList,
        frame: PostFrame,
        previous: Option<PostFrame>,
    ) {
        if self.clouds.is_empty() && list.cloud_instances().is_empty() {
            return;
        }
        std::mem::swap(&mut self.prior_clouds, &mut self.clouds);
        self.clouds.clear();
        self.clouds.reserve(list.cloud_instances().len());
        self.transforms
            .reserve(list.cloud_instances().len().min(64));
        let world = |pose: crate::cloud::CloudInstance| {
            Affine3A::from_scale_rotation_translation(
                Vec3::new(pose.abs_scale(), pose.abs_scale(), pose.scale()),
                pose.quat(),
                pose.position(),
            )
        };
        let mut projection = None;
        for (index, (&id, &pose)) in list
            .cloud_objects()
            .iter()
            .zip(list.cloud_instances())
            .enumerate()
        {
            self.clouds.insert(id, pose);
            let Some(old_frame) = previous else { continue };
            let previous_from_current = match self.prior_clouds.get(&id) {
                Some(&old) if old == pose => continue,
                Some(&old) if old.scale() != 0. && pose.scale() != 0. => {
                    let &mut (clip, inverse) = projection.get_or_insert_with(|| {
                        (
                            old_frame.projection.as_dmat4() * old_frame.view.as_dmat4(),
                            frame.view.as_dmat4().inverse() * frame.projection.as_dmat4().inverse(),
                        )
                    });
                    (clip * way_back(&world(old), &world(pose)) * inverse).as_mat4()
                }
                _ => Mat4::ZERO,
            };
            if previous_from_current.is_finite() {
                self.transforms.push(MotionTransform {
                    row: 0x4000_0000 + index as u32,
                    previous_from_current,
                });
            }
        }
    }

    /// A streamed spawn or swap-removal must neither erase the other objects'
    /// history nor inherit a different generation's transform.
    pub fn capture(
        &mut self,
        scene: &Scene,
        table: &InstanceTable,
        frame: PostFrame,
        previous: Option<PostFrame>,
    ) {
        self.transforms.clear();
        let same_table = self.table_id == table.id;
        if same_table && self.version == table.version {
            return;
        }
        let ids = scene
            .components
            .get::<Mesh>()
            .map_or(&[][..], |column| column.ids.as_slice());
        let incremental = same_table
            && self.rebuilds == table.rebuilds
            && self.version.wrapping_add(1) == table.version
            && (table.instanced_meta.is_empty() || self.poses.len() == table.len());
        self.rebuilds = table.rebuilds;
        self.table_id = table.id;
        self.version = table.version;
        let previous = previous.filter(|_| same_table);
        let prev_clip = previous.map(|old| old.projection.as_dmat4() * old.view.as_dmat4());
        let inv_clip = frame.view.as_dmat4().inverse() * frame.projection.as_dmat4().inverse();
        let candidates = if incremental {
            table.dirty.len()
        } else {
            table.len()
        };
        self.transforms.reserve(candidates.min(64));
        self.poses
            .reserve(table.len().saturating_sub(self.poses.len()));
        let mut record = |row: usize, prior: Option<Rows>| {
            let Some(clip) = prev_clip else {
                return;
            };
            if !table.cx[row].is_finite() {
                return;
            }
            let current = &table.instances[row].rows;
            let delta = prior.and_then(|old| match classify(&old, current) {
                Change::Stationary => None,
                Change::Translation => Some(DMat4::from_translation(DVec3::from_array(
                    std::array::from_fn(|i| f64::from(old[i][3]) - f64::from(current[i][3])),
                ))),
                Change::Affine => {
                    let world = table.instances[row].world();
                    let old_world = Instance::world_from_rows(old);
                    if world.matrix3.determinant() == 0. || old_world.matrix3.determinant() == 0. {
                        return None;
                    }
                    Some(way_back(&old_world, &world))
                }
            });
            let previous_from_current = match delta {
                Some(delta) => (clip * delta * inv_clip).as_mat4(),
                None if prior.is_some() => return,
                // No correspondence: w=0 rejects history even at identical depth.
                None => Mat4::ZERO,
            };
            if previous_from_current.is_finite() {
                self.transforms.push(MotionTransform {
                    row: row as u32,
                    previous_from_current,
                });
            }
        };
        if incremental {
            if !table.instanced_meta.is_empty() {
                // With instances in the table, a row that changes its object is a rebuild,
                // so the pose of every dirty row is still its own.
                for &r in &table.dirty {
                    let row = r as usize;
                    let (object, instance) = if row < table.base_mesh_rows {
                        (ids[row], 0u32)
                    } else {
                        let (id, im_row) = table.instanced_meta[row - table.base_mesh_rows];
                        let start = table.instanced_spans[im_row].start;
                        (id, (row - start + 1) as u32)
                    };
                    let old = (self.poses[row].object == object
                        && self.poses[row].instance == instance)
                        .then_some(self.poses[row].rows);
                    self.poses[row] = Pose {
                        object,
                        instance,
                        rows: table.instances[row].rows,
                    };
                    record(row, old);
                }
                return;
            }
            // Objects that changed rows leave their pose in a dirty row or past the end.
            let old_len = self.poses.len();
            let resident = |poses: &[Pose], row: usize| {
                poses.get(row).is_some_and(|pose| pose.object == ids[row])
            };
            for &r in &table.dirty {
                let row = r as usize;
                if row < old_len && !resident(&self.poses, row) {
                    let pose = &self.poses[row];
                    self.displaced.insert((pose.object, 0), pose.rows);
                }
            }
            for pose in self.poses.drain(table.len().min(old_len)..) {
                self.displaced.insert((pose.object, 0), pose.rows);
            }
            self.poses.extend((old_len..table.len()).map(|row| Pose {
                object: ids[row],
                instance: 0,
                rows: table.instances[row].rows,
            }));
            for &r in &table.dirty {
                let row = r as usize;
                let object = ids[row];
                let old = if row < old_len && self.poses[row].object == object {
                    Some(self.poses[row].rows)
                } else {
                    self.displaced.get(&(object, 0)).copied()
                };
                self.poses[row] = Pose {
                    object,
                    instance: 0,
                    rows: table.instances[row].rows,
                };
                record(row, old);
            }
            self.displaced.clear();
            return;
        }
        let mut owner = None;
        let mut instance = 0;
        let mut remap = false;
        for (row, item) in table.instances.iter().enumerate() {
            let object = if row < table.base_mesh_rows {
                ids[row]
            } else {
                let id = table.instanced_meta[row - table.base_mesh_rows].0;
                instance = if owner == Some(id) { instance + 1 } else { 1 };
                owner = Some(id);
                id
            };
            let key = (object, instance);
            if previous.is_some()
                && !remap
                && self
                    .poses
                    .get(row)
                    .is_some_and(|p| (p.object, p.instance) != key)
            {
                // The common prefix and simple appends need no hash lookups.
                self.displaced.reserve(self.poses.len() - row);
                self.displaced.extend(
                    self.poses[row..]
                        .iter()
                        .map(|p| ((p.object, p.instance), p.rows)),
                );
                remap = true;
            }
            let pose = Pose {
                object,
                instance,
                rows: item.rows,
            };
            let old = if let Some(slot) = self.poses.get_mut(row) {
                Some(std::mem::replace(slot, pose).rows)
            } else {
                self.poses.push(pose);
                None
            };
            record(
                row,
                if remap {
                    self.displaced.get(&key).copied()
                } else {
                    old
                },
            );
        }
        self.poses.truncate(table.len());
        self.displaced.clear();
    }
}

use crate::gpu::wgpu as w;

impl super::LightingPipeline {
    /// Install or update a scene-linear chain. Set `post = None` to return
    /// to fused lighting. Debug views and non-HDR frames bypass the chain.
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

    #[cfg(feature = "temporal-upscaling")]
    pub fn scene_extent(&mut self, display: [u32; 2], active: bool) -> [u32; 2] {
        let Some(post) = self.post.as_mut().filter(|_| active) else {
            return display;
        };
        #[cfg(feature = "dynamic-resolution")]
        if let Some(config) = post
            .settings
            .dynamic_resolution
            .filter(|_| post.settings.temporal.taa_enabled())
        {
            // CPU stalls, frame caps and vsync are not GPU pressure. Without
            // timestamp queries hold the last scale (initially the upper bound).
            // Intervals of the previous window or budget say nothing about this one.
            let changed = !post.resolution.is_view(display, config);
            let sample = self.renderer.timers.as_mut().and_then(|timers| {
                timers.poll();
                timers.frame_view = timers.frame_view.wrapping_add(u32::from(changed));
                for (view, ms) in timers.earlier_ms.drain(..) {
                    if view == timers.frame_view {
                        post.resolution.update(display, config, Some(ms));
                    }
                }
                let ms = timers.frame_ms.take();
                ms.filter(|_| timers.frame_ms_view == timers.frame_view)
            });
            post.resolution.update(display, config, sample);
        } else if post.resolution.view.is_some() {
            post.resolution.reset();
        }
        post.render_extent(display)
    }

    pub fn encode_post(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        scene: &Scene,
        list: &crate::view::RenderList,
        target: &w::TextureView,
        frame: PostFrame,
    ) {
        let Some(post) = &mut self.post else {
            return;
        };
        if let Some(timers) = self.renderer.timers.as_mut().filter(|t| t.defer_finish) {
            let slot = super::gpu_timers::SLOT_POST;
            if let Some(base) = timers.alloc_span(slot)
                && let Some(queries) = timers.active_queries().cloned()
            {
                timers.frame_mask |= 1 << slot;
                post.post_query = Some((queries, base));
            }
        }
        let temporal = post.settings.temporal;
        let motion =
            if temporal.taa_enabled() || temporal.blur_enabled() || temporal.export_motion() {
                self.motion
                    .capture(scene, &list.table, frame, post.previous);
                #[cfg(feature = "transmission")]
                self.motion
                    .capture_lenses(&self.optics, frame, post.previous);
                #[cfg(feature = "clouds")]
                self.motion.capture_clouds(list, frame, post.previous);
                Some(crate::post::ObjectMotion {
                    visibility: &self.renderer.screen.vis_view,
                    transforms: &self.motion.transforms,
                })
            } else {
                self.motion.transforms.clear();
                self.motion.table_id = 0;
                #[cfg(feature = "clouds")]
                self.motion.clouds.clear();
                #[cfg(feature = "transmission")]
                self.motion.lenses.clear();
                None
            };
        #[cfg(feature = "gpu-skinning")]
        let deformation = self.motion.deformation.encode_with_instances(
            &self.renderer,
            encoder,
            &self.scene_gpu,
            &self.color,
            self.prepared.instances.as_ref().map(|(buf, _, _)| buf),
            motion.is_some() && post.previous.is_some(),
        );
        #[cfg(not(feature = "gpu-skinning"))]
        let deformation = None;
        post.encode_with_deformation(
            queue,
            encoder,
            crate::post::PostInputs {
                color: &self.renderer.screen.hdr_view,
                depth: self.renderer.depth_view(),
                velocity: None,
                target,
            },
            frame,
            motion,
            deformation,
        );

        if let Some(timers) = self.renderer.timers.as_mut().filter(|t| t.defer_finish) {
            timers.defer_finish = false;
            timers.finish(encoder);
        }
    }
}
