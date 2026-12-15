//! Secondary extraction helpers for [`RenderList`]: [`InstancedMesh`] rows and [`SphereCloud`]s.
use super::{
    Batch, CloudBatch, Instance, InstanceTable, MeshExtractCtx, RenderList, ViewError, ViewStats,
    in_frustum, select_mesh_lod,
};
use crate::{
    cloud::{self, CloudInstance, SphereCloud},
    geometry::Mesh,
    scene::{Object, Scene},
    simd,
    store::Column,
    three::InstancedMesh,
};
use glam::{Affine3A, Mat4, Vec3, Vec4};

impl RenderList {
    /// Classify visible rows when the scene contains [`InstancedMesh`] components.
    pub fn classify_with_instanced(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) {
        let mask = std::mem::take(&mut self.mask);
        let base = self.table.base_mesh_rows;
        let mut last = (usize::MAX, 0usize, false);
        simd::for_each_bit(&mask, |row| {
            let (mesh, world) = if row < base {
                let Some(meshes) = meshes else {
                    return;
                };
                let (Some(m), Some(id)) = (meshes.values.get(row), meshes.ids.get(row)) else {
                    return;
                };
                (m, ctx.worlds.get(id.index()).copied())
            } else {
                let Some(instanced) = instanced else {
                    return;
                };
                let Some(&(_, im_row)) = self.table.instanced_meta.get(row - base) else {
                    return;
                };
                let Some(im) = instanced.values.get(im_row) else {
                    return;
                };
                (&im.mesh, Some(self.table.instances[row].world()))
            };
            if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
                return;
            }
            let g = match world {
                Some(model) if mesh.has_lod() && ctx.budget > 0. => {
                    select_mesh_lod(ctx, mesh, model, self.table.bounds(row))
                }
                _ => mesh.geometry(),
            };
            let key = g.key();
            if key != mesh.geometry().key() {
                self.stats.simplified += 1;
            }
            let (batch, clustered) = if last.0 == key {
                (last.1, last.2)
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
                last = (key, b, g.clusters().is_some());
                (b, last.2)
            };
            if clustered && mesh.use_clusters {
                if self.gpu_clusters {
                    if let Some(clusters) = g.clusters() {
                        self.stats.clusters += clusters.len();
                    }
                    self.partial.push(self.visible.len() as u32);
                    self.batches[batch].clustered += 1;
                } else if let (Some(clusters), Some(world)) = (g.clusters(), world) {
                    self.classify_clusters(ctx, (clusters, &world), row, batch);
                }
            }
            self.batches[batch].instances.end += 1;
            self.visible.push((batch, row));
        });
        self.mask = mask;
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
    pub fn extract_clouds(
        &mut self,
        scene: &Scene,
        camera: Object,
        cam_layers: u32,
        planes: &[Vec4; 6],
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
            if c.bounds().half_size.max_element() > 0.0
                && !in_frustum(c.bounds().transformed(model), planes)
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
            if n_inst.saturating_mul(spheres.len()) <= 4096 {
                let mut vis = 0usize;
                for inst_idx in b.instances.clone() {
                    let inst = self.cloud_instances[inst_idx as usize];
                    let scale = inst.scale().abs();
                    if inst.position() == Vec3::ZERO
                        && inst.quat() == glam::Quat::IDENTITY
                        && (inst.scale() - 1.0).abs() < 1e-6
                    {
                        let mut kept = Vec::new();
                        cloud::extract_cloud(
                            &b.cloud,
                            Affine3A::IDENTITY,
                            1.0,
                            &norm_planes,
                            &mut kept,
                        );
                        vis += kept.len();
                    } else {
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
        self.instances.extend_from_slice(&src.instances);
        self.objects.clear();
        self.objects.extend_from_slice(&src.objects);
        self.batches.clear();
        self.batches.extend(src.batches.iter().cloned());
        self.cloud_batches.clear();
        self.cloud_batches.extend(src.cloud_batches.iter().cloned());
        self.cloud_instances.clear();
        self.cloud_instances.extend_from_slice(&src.cloud_instances);
        self.cloud_objects.clear();
        self.cloud_objects.extend_from_slice(&src.cloud_objects);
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
        self.clusters.clear();
        self.cluster_boxes.clear();
        self.partial.clear();
        self.cloud_groups.clear();
        self.cloud_batches.clear();
        self.cloud_visible.clear();
        self.cloud_instances.clear();
        self.cloud_objects.clear();
        self.stats = ViewStats::default();
        if table.is_empty() {
            self.objects.clear();
            self.rows.clear();
            self.instances.clear();
            return Ok(());
        }
        let meshes = scene.components.get::<Mesh>();
        let instanced = scene
            .components
            .get::<InstancedMesh>()
            .filter(|c| !c.ids.is_empty());
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let planes = [w + x, w - x, w + y, w - y, z, w - z];
        self.stats.considered = table.len();
        let found = simd::cull_boxes(&planes, table.boxes(), &mut self.mask);
        self.visible.reserve(found);
        let base = table.base_mesh_rows;
        let mask = std::mem::take(&mut self.mask);
        let mut last = (usize::MAX, 0usize);
        simd::for_each_bit(&mask, |row| {
            let mesh = if row < base {
                let Some(m) = meshes.and_then(|c| c.values.get(row)) else {
                    return;
                };
                m
            } else {
                let Some(&(_, im_row)) = table.instanced_meta.get(row - base) else {
                    return;
                };
                let Some(im) = instanced.and_then(|c| c.values.get(im_row)) else {
                    return;
                };
                &im.mesh
            };
            if !mesh.cast_shadows {
                return;
            }
            let g = mesh.geometry();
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
