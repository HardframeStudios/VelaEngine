//! Secondary extraction helpers for [`RenderList`]: [`InstancedMesh`] rows and [`SphereCloud`]s.
/// Light-space caster filtering & LOD options for [`RenderList::extract_casters_from_table_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowExtractOptions {
    /// World units per shadow-map texel (`0.0` = always LOD 0 / disable light-space LOD switching).
    pub texel_size: f32,
    /// Skip casters whose world bounding radius is smaller than `min_texel_radius * texel_size` (`0.0` = keep all).
    pub min_texel_radius: f32,
    /// Layer bitmask filter for casters (`u32::MAX` = all layers).
    pub layers: u32,
}

impl Default for ShadowExtractOptions {
    fn default() -> Self {
        Self {
            texel_size: 0.0,
            min_texel_radius: 0.0,
            layers: u32::MAX,
        }
    }
}

use super::{Batch, Instance, InstanceTable, RenderList, ViewError, ViewStats, lod};
#[cfg(feature = "clouds")]
use super::{CloudBatch, in_frustum};
#[cfg(feature = "clouds")]
use crate::cloud::{self, CloudInstance, SphereCloud};
use crate::{
    geometry::Mesh,
    scene::{Object, Scene},
    simd,
    store::Column,
};
use glam::{Affine3A, Mat4, Vec3};

impl RenderList {
    /// Extract a view from a clean [`Scene`] using an explicit camera world transform `world`
    /// without modifying `camera`'s scene node or bumping `scene.graph.epoch` (ideal for
    /// bone-mounted PiP rifle scopes and secondary viewpoints).
    pub fn extract_at(
        &mut self,
        scene: &Scene,
        camera: Object,
        world: Affine3A,
        width: u32,
        height: u32,
    ) -> Result<(), ViewError> {
        self.extract_filtered_with_world(scene, camera, world, [width, height], false)
    }

    /// Extract a view using an explicit camera world transform `world`, optionally filtering to
    /// shadow casters only (`casters_only == true`).
    pub fn extract_filtered_at(
        &mut self,
        scene: &Scene,
        camera: Object,
        world: Affine3A,
        extent: [u32; 2],
        casters_only: bool,
    ) -> Result<(), ViewError> {
        self.extract_filtered_with_world(scene, camera, world, extent, casters_only)
    }

    /// Place visible whole instances when [`InstancedMesh`] rows are present.
    pub fn place_whole_with_instanced(&mut self, meshes: Option<&Column<Mesh>>, fallback: Object) {
        let base = self.table.base_mesh_rows;
        for &(batch, i) in &self.visible {
            let end = &mut self.batches[batch].instances.end;
            let dst = *end as usize;
            *end += 1;
            self.objects[dst] = if i < base {
                meshes
                    .and_then(|m| m.ids.get(i).copied())
                    .unwrap_or(fallback)
            } else {
                self.table
                    .instanced_meta
                    .get(i - base)
                    .map_or(fallback, |&(id, _)| id)
            };
            self.rows[dst] = i as u32;
            if !self.skip_cpu_instances {
                self.instances[dst] = self.table.instances[i];
            }
        }
    }

    /// Place visible instances with clustered tails when [`InstancedMesh`] rows are present.
    pub fn place_with_clusters_instanced(
        &mut self,
        meshes: Option<&Column<Mesh>>,
        fallback: Object,
    ) {
        let base = self.table.base_mesh_rows;
        let (mut partial, mut cluster) = (0, 0);
        for (v, &(batch, i)) in self.visible.iter().enumerate() {
            let dst = if self.partial.get(partial) == Some(&(v as u32)) {
                partial += 1;
                let dst = self.tails[batch];
                self.tails[batch] += 1;
                while let Some(c) = self.clusters.get_mut(cluster)
                    && c.instance == v as u32
                {
                    c.instance = dst;
                    cluster += 1;
                }
                dst
            } else {
                let end = &mut self.batches[batch].instances.end;
                *end += 1;
                *end - 1
            } as usize;
            self.objects[dst] = if i < base {
                meshes
                    .and_then(|m| m.ids.get(i).copied())
                    .unwrap_or(fallback)
            } else {
                self.table
                    .instanced_meta
                    .get(i - base)
                    .map_or(fallback, |&(id, _)| id)
            };
            if !self.lod_rows.is_empty() {
                self.lod_rows[dst] = i as u32 | (u32::from(self.lod_tags[v]) << lod::ROW_BITS);
            }
            self.rows[dst] = i as u32;
            if !self.skip_cpu_instances {
                self.instances[dst] = self.table.instances[i];
            }
        }
        for (b, &tail) in self.batches.iter_mut().zip(&self.tails) {
            b.instances.end = tail;
        }
    }

    /// Extract visible [`SphereCloud`] instances for the current frustum.
    #[cfg(feature = "clouds")]
    pub fn extract_clouds(
        &mut self,
        scene: &Scene,
        camera: Object,
        cam_layers: u32,
        planes: &[glam::Vec4; 6],
    ) -> Result<(), ViewError> {
        let Some(clouds) = scene.components.get::<SphereCloud>() else {
            self.cloud_instances.clear();
            self.cloud_objects.clear();
            return Ok(());
        };
        if clouds.ids.len() > u32::MAX as usize {
            return Err(ViewError::TooManyInstances);
        }
        let mut last = (usize::MAX, 0usize);
        for (i, (&id, c)) in clouds.ids.iter().zip(&clouds.values).enumerate() {
            self.stats.spheres_considered += c.spheres().len();
            if c.layers & cam_layers == 0 || c.spheres().is_empty() {
                continue;
            }
            let Some(&model) = scene.slot_visible_world(id) else {
                continue;
            };
            if !model.is_finite() || model.matrix3.determinant() == 0. {
                continue;
            }
            let inst = CloudInstance::from_affine(model);
            let drawn = Affine3A::from_scale_rotation_translation(
                Vec3::splat(inst.scale()),
                inst.quat(),
                inst.position(),
            );
            if c.bounds().half_size.max_element() > 0.0
                && !in_frustum(c.bounds().transformed(drawn), planes)
            {
                continue;
            }
            let key = c.key();
            let batch = if last.0 == key {
                last.1
            } else {
                let b = *self.cloud_groups.entry(key).or_insert_with(|| {
                    self.cloud_batches.push(CloudBatch {
                        cloud: c.clone(),
                        instances: 0..0,
                    });
                    self.cloud_batches.len() - 1
                });
                last = (key, b);
                b
            };
            self.cloud_batches[batch].instances.end += 1;
            self.cloud_visible.push((batch, i));
        }
        let mut offset = 0u32;
        for b in &mut self.cloud_batches {
            let count = b.instances.end;
            b.instances = offset..offset;
            offset += count;
        }
        self.cloud_instances
            .resize(self.cloud_visible.len(), CloudInstance::default());
        self.cloud_objects.resize(self.cloud_visible.len(), camera);
        for &(batch, i) in &self.cloud_visible {
            let end = &mut self.cloud_batches[batch].instances.end;
            let id = clouds.ids[i];
            let dst = *end as usize;
            *end += 1;
            self.cloud_objects[dst] = id;
            if let Some(&world) = scene.slot_world(id) {
                self.cloud_instances[dst] = CloudInstance::from_affine(world);
            }
        }
        self.stats.cloud_instances_visible = self.cloud_visible.len();
        let norm_planes = cloud::normalize_planes(planes);
        for b in &self.cloud_batches {
            let n_inst = b.instances.len();
            let spheres = b.cloud.spheres();
            if !self.skip_cpu_instances && n_inst.saturating_mul(spheres.len()) <= 4096 {
                let mut vis = 0usize;
                for inst_idx in b.instances.clone() {
                    let inst = self.cloud_instances[inst_idx as usize];
                    let scale = inst.scale().abs();
                    {
                        for s in spheres {
                            let r = s.outer_radius() * scale;
                            if r > 0.0
                                && cloud::sphere_in_frustum(
                                    inst.transform_point(s.center_vec()),
                                    r,
                                    &norm_planes,
                                )
                            {
                                vis += 1;
                            }
                        }
                    }
                }
                self.stats.spheres_visible += vis;
            } else {
                self.stats.spheres_visible += n_inst * spheres.len();
            }
        }
        Ok(())
    }

    /// Copy only picking-relevant draw streams from `src` into `self`, reusing allocations
    /// and skipping cluster scratch buffers.
    pub fn copy_pick_from(&mut self, src: &RenderList) {
        self.scene_id = src.scene_id;
        self.graph_epoch = src.graph_epoch;
        self.mesh_epoch = src.mesh_epoch;
        self.instanced_epoch = src.instanced_epoch;
        self.clip = src.clip;
        self.view = src.view;
        self.projection = src.projection;
        self.near = src.near;
        self.far = src.far;
        self.lod_pixels = src.lod_pixels;
        self.eye = src.eye;
        self.parallel = src.parallel;
        self.instances.clear();
        self.rows.clear();
        self.clusters.clone_from(&src.clusters);
        if src.instances.is_empty() {
            self.instances.extend(src.rows.iter().map(|&row| {
                src.table
                    .instances
                    .get((row & lod::ROW_MASK) as usize)
                    .copied()
                    .unwrap_or_default()
            }));
        } else {
            self.instances.extend_from_slice(&src.instances);
        }
        self.objects.clear();
        self.objects.extend_from_slice(&src.objects);
        self.batches.clear();
        self.batches.extend(src.batches.iter().cloned());
        #[cfg(feature = "clouds")]
        {
            self.cloud_batches.clear();
            self.cloud_batches.extend(src.cloud_batches.iter().cloned());
            self.cloud_instances.clear();
            self.cloud_instances.extend_from_slice(&src.cloud_instances);
            self.cloud_objects.clear();
            self.cloud_objects.extend_from_slice(&src.cloud_objects);
        }
        self.stats = src.stats;
    }

    /// Extract shadow-casting meshes directly from an already-synced [`InstanceTable`]
    /// for an orthographic directional light frustum, avoiding a duplicate table sync.
    pub fn extract_casters_from_table(
        &mut self,
        scene: &Scene,
        table: &InstanceTable,
        light_world: Affine3A,
        projection: Mat4,
        depth: (f32, f32),
    ) -> Result<(), ViewError> {
        self.extract_casters_from_table_with(
            scene,
            table,
            light_world,
            projection,
            depth,
            ShadowExtractOptions::default(),
        )
    }

    /// Opt-in light-space LOD threshold and shadow-proxy caster extraction, independent
    /// of camera frustum culling so offscreen geometry still casts shadows cleanly.
    pub fn extract_casters_from_table_with(
        &mut self,
        scene: &Scene,
        table: &InstanceTable,
        light_world: Affine3A,
        projection: Mat4,
        (near, far): (f32, f32),
        options: ShadowExtractOptions,
    ) -> Result<(), ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        if !light_world.is_finite() || light_world.matrix3.determinant() == 0. {
            return Err(ViewError::InvalidCamera);
        }
        let view_affine = light_world.inverse();
        let clip = projection * Mat4::from(view_affine);
        if !clip.is_finite() {
            return Err(ViewError::InvalidCamera);
        }
        self.scene_id = table.scene_id;
        self.graph_epoch = table.graph_epoch;
        self.mesh_epoch = table.mesh_epoch;
        self.instanced_epoch = table.instanced_epoch;
        self.clip = clip;
        self.view = view_affine;
        self.projection = projection;
        self.near = near;
        self.far = far;
        self.lod_pixels = 0.0;
        self.eye = light_world.translation.into();
        self.parallel = Some(Vec3::from(light_world.matrix3.z_axis).normalize_or(Vec3::Y));
        self.groups.clear();
        self.batches.clear();
        self.visible.clear();
        self.lod_tags.clear();
        self.lod_rows.clear();
        self.clusters.clear();
        self.cluster_boxes.clear();
        self.partial.clear();
        #[cfg(feature = "clouds")]
        {
            self.cloud_groups.clear();
            self.cloud_batches.clear();
            self.cloud_visible.clear();
            self.cloud_instances.clear();
            self.cloud_objects.clear();
        }
        self.stats = ViewStats::default();
        if table.is_empty() {
            self.objects.clear();
            self.rows.clear();
            self.instances.clear();
            return Ok(());
        }
        let meshes = scene.components.get::<Mesh>();
        let planes = super::frustum_planes(clip);
        self.stats.considered = table.len();
        let found = simd::cull_boxes(&planes, table.boxes(), &mut self.mask);
        self.visible.reserve(found);
        let base = table.base_mesh_rows;
        let mask = std::mem::take(&mut self.mask);
        let mut last = (usize::MAX, 0usize);
        let texel_size = if options.texel_size.is_finite() && options.texel_size > 0.0 {
            options.texel_size
        } else {
            0.0
        };
        let min_world_radius =
            if options.min_texel_radius.is_finite() && options.min_texel_radius > 0.0 {
                options.min_texel_radius * texel_size
            } else {
                0.0
            };
        let layer_mask = options.layers;
        simd::for_each_bit(&mask, |row| {
            // The blank kind of an unwritten row casts nothing.
            let kind = &table.kinds.kinds[table.kind[row] as usize];
            if !kind.cast_shadows || (kind.layers & layer_mask) == 0 {
                return;
            }
            if min_world_radius > 0.0 && kind.radius * table.lod_scale[row] < min_world_radius {
                return;
            }
            let g = if let Some(proxy) = &kind.shadow_geometry {
                proxy
            } else {
                let Some(base_level) = kind.levels.first() else {
                    return;
                };
                if texel_size > 0.0 && kind.levels.len() > 1 {
                    let scale = table.lod_scale[row].max(1e-6);
                    let budget = (texel_size / scale) * kind.lod_bias.max(1e-4);
                    let mut chosen = base_level;
                    for level in &kind.levels[1..] {
                        if level.error <= budget {
                            chosen = level;
                        } else {
                            break;
                        }
                    }
                    &chosen.geometry
                } else {
                    &base_level.geometry
                }
            };
            let key = g.key();
            let batch = if last.0 == key {
                last.1
            } else {
                let batches = &mut self.batches;
                let b = *self.groups.entry(key).or_insert_with(|| {
                    batches.push(Batch {
                        geometry: g.clone(),
                        instances: 0..0,
                        clustered: 0,
                    });
                    batches.len() - 1
                });
                last = (key, b);
                b
            };
            self.batches[batch].instances.end += 1;
            self.visible.push((batch, row));
        });
        self.mask = mask;
        let mut offset = 0u32;
        for b in &mut self.batches {
            let count = b.instances.end;
            self.stats.triangles += count as u64 * (b.geometry.indices().len() / 3) as u64;
            b.instances = offset..offset;
            offset += count;
        }
        self.stats.culled = self.stats.considered.saturating_sub(self.visible.len());
        let fallback = Object {
            scene: scene.id,
            slot: 0,
            generation: 0,
        };
        if self.skip_cpu_instances {
            self.instances.clear();
        } else {
            self.instances
                .resize(self.visible.len(), Instance::default());
        }
        self.objects.resize(self.visible.len(), fallback);
        self.rows.resize(self.visible.len(), 0);
        for &(batch, i) in &self.visible {
            let end = &mut self.batches[batch].instances.end;
            let dst = *end as usize;
            *end += 1;
            self.objects[dst] = if i < base {
                meshes
                    .and_then(|m| m.ids.get(i).copied())
                    .unwrap_or(fallback)
            } else {
                table
                    .instanced_meta
                    .get(i - base)
                    .map_or(fallback, |&(id, _)| id)
            };
            self.rows[dst] = i as u32;
            if !self.skip_cpu_instances {
                self.instances[dst] = table.instances[i];
            }
        }
        Ok(())
    }
}
