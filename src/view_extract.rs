//! Instance, cloud and cluster extraction for [`RenderList`].
use super::{Batch, Instance, InstanceTable, RenderList, ViewError, ViewStats, lod};
#[cfg(feature = "clouds")]
use super::{CloudBatch, in_frustum};
#[cfg(feature = "virtual-geometry")]
use super::{ClusterDraw, MeshExtractCtx};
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
            self.cloud_layers.clear();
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
        self.cloud_layers.resize(self.cloud_visible.len(), 0);
        for &(batch, i) in &self.cloud_visible {
            let end = &mut self.cloud_batches[batch].instances.end;
            let id = clouds.ids[i];
            let dst = *end as usize;
            *end += 1;
            self.cloud_objects[dst] = id;
            self.cloud_layers[dst] = clouds.values[i].layers;
            if let Some(&world) = scene.slot_world(id) {
                self.cloud_instances[dst] = CloudInstance::from_affine(world);
            }
        }
        self.stats.cloud_instances_visible = self.cloud_visible.len();
        if self.count_visible_spheres {
            let norm_planes = cloud::normalize_planes(planes);
            for b in &self.cloud_batches {
                let spheres = b.cloud.spheres();
                let mut vis = 0usize;
                for inst_idx in b.instances.clone() {
                    let inst = self.cloud_instances[inst_idx as usize];
                    let scale = inst.scale().abs();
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
                self.stats.spheres_visible += vis;
            }
        } else {
            for b in &self.cloud_batches {
                self.stats.spheres_visible += b.instances.len() * b.cloud.spheres().len();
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
        src.copy_layers(&mut self.instance_layers);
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
            self.cloud_layers.clone_from(&src.cloud_layers);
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
        (near, far): (f32, f32),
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
        self.instance_layers.clear();
        #[cfg(feature = "clouds")]
        {
            self.cloud_groups.clear();
            self.cloud_batches.clear();
            self.cloud_visible.clear();
            self.cloud_instances.clear();
            self.cloud_objects.clear();
            self.cloud_layers.clear();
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
        simd::for_each_bit(&mask, |row| {
            // The blank kind of an unwritten row casts nothing, nor does a mesh on no layer.
            let kind = &table.kinds.kinds[table.kind[row] as usize];
            let Some(level) = kind.levels.first().filter(|_| kind.casts_shadow()) else {
                return;
            };
            let g = &level.geometry;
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

impl RenderList {
    /// Place the visible instances when some are drawn by clusters: whole
    /// instances fill each batch from its start, clustered ones its tail, and
    /// the cluster runs learn the final position of their instance.
    pub fn place_with_clusters(&mut self, meshes: &Column<Mesh>) {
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
            self.objects[dst] = meshes.ids[i];
            self.rows[dst] = i as u32;
            if !self.skip_cpu_instances {
                self.instances[dst] = self.table.instances[i];
            }
        }
        for (b, &tail) in self.batches.iter_mut().zip(&self.tails) {
            b.instances.end = tail;
        }
    }
    /// Cull the clusters of one visible instance unless its box lies entirely in
    /// the frustum, and record the runs in view. Kept out of line: the per-mesh
    /// loop of [`RenderList::classify`] stays small for scenes without clusters.
    #[inline(never)]
    #[cfg(feature = "virtual-geometry")]
    pub fn classify_clusters(&mut self, ctx: &MeshExtractCtx, row: usize, batch: usize) {
        let geometry = self.batches[batch].geometry.clone();
        let Some(clusters) = geometry.clusters() else {
            return;
        };
        let world = &self.table.instances[row].world();
        let bounds = self.table.bounds(row);
        let (center, half) = (bounds.center.to_array(), bounds.half_size.to_array());
        if self.cluster_group == 0 && simd::box_inside_planes(&ctx.planes, center, half) {
            return;
        }
        let instance = self.visible.len() as u32;
        self.stats.clusters += clusters.len();
        let mesh_bounds = geometry.bounds();
        self.stats.clusters_visible +=
            self.cluster_cull
                .run_bounded(&ctx.planes, world, mesh_bounds, clusters);
        let (draws, triangles) = (&mut self.clusters, &mut self.stats.triangles);
        let (group, boxes, cull) = (
            self.cluster_group as usize,
            &mut self.cluster_boxes,
            &self.cluster_cull,
        );
        let local_boxes = clusters.boxes();
        // Corners of the range being grown, and the group of clusters it belongs to.
        let (mut low, mut high, mut current) = (Vec3::ZERO, Vec3::ZERO, usize::MAX);
        simd::for_each_bit(&cull.mask, |cluster| {
            let [first_index, index_count] = clusters.ranges[cluster];
            *triangles += u64::from(index_count / 3);
            let same_group = group == 0 || cluster / group == current;
            let grown = match draws.last_mut() {
                Some(run)
                    if same_group
                        && run.instance == instance
                        && run.first_index + run.index_count == first_index =>
                {
                    run.index_count += index_count;
                    true
                }
                _ => {
                    draws.push(ClusterDraw {
                        batch: batch as u32,
                        instance,
                        first_index,
                        index_count,
                    });
                    false
                }
            };
            if group == 0 {
                return;
            }
            current = cluster / group;
            let (wc, wh) = simd::transform_box(
                world,
                local_boxes.center(cluster),
                local_boxes.half(cluster),
            );
            let center = Vec3::from(wc);
            let half = Vec3::from(wh);
            if grown {
                (low, high) = (low.min(center - half), high.max(center + half));
            } else {
                (low, high) = (center - half, center + half);
                boxes.push([0.; 8]);
            }
            if let Some(slot) = boxes.last_mut() {
                let (c, h) = (low * 0.5 + high * 0.5, high * 0.5 - low * 0.5);
                *slot = [c.x, c.y, c.z, 0., h.x, h.y, h.z, 0.];
            }
        });
        self.partial.push(instance);
        self.batches[batch].clustered += 1;
    }
}
