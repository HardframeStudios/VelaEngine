//! Scene and [`RenderList`] raycasting (`Raycaster`) with IEEE-754 exact SIMD AABB broadphase
//! and zero-allocation nearest-hit scene picking.

use super::InstancedMesh;
#[cfg(feature = "clouds")]
use crate::cloud::{self, SphereCloud};
use crate::{
    geometry::{Geometry, Mesh},
    scene::{Object, Scene},
    simd,
    view::{
        Camera, Hit, RenderList, ViewError,
        pick::{PickRay, intersects_inv, pick_triangles_mapped, ray_boxes_x4},
    },
};
use glam::{Affine3A, Mat4, Vec2, Vec3};

/// Three.js-style raycaster (`Raycaster`) over an extracted [`RenderList`] or directly over a clean [`Scene`].
#[derive(Clone, Copy, Debug)]
pub struct Raycaster {
    pub origin: Vec3,
    pub direction: Vec3,
    pub near: f32,
    pub far: f32,
    pub layers: u32,
}

impl Default for Raycaster {
    fn default() -> Self {
        Self::new(Vec3::ZERO, Vec3::NEG_Z)
    }
}

impl Raycaster {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.try_normalize().unwrap_or(Vec3::NEG_Z),
            near: 0.0,
            far: f32::INFINITY,
            layers: u32::MAX,
        }
    }

    /// Build a world-space ray from normalized device coordinates `ndc` (Y up) and an extracted [`RenderList`].
    pub fn from_camera(ndc: Vec2, list: &RenderList) -> Option<Self> {
        if !ndc.is_finite() || ndc.abs().max_element() > 1.0 {
            return None;
        }
        let inv = list.view_projection().inverse();
        let start = inv.project_point3(ndc.extend(1.0));
        let end = inv.project_point3(ndc.extend(0.0));
        let span = end - start;
        let len = span.length();
        if !(len > 1e-9 && len.is_finite()) {
            return None;
        }
        Some(Self {
            origin: start,
            direction: span / len,
            near: 0.0,
            far: len,
            layers: u32::MAX,
        })
    }

    /// Configure this raycaster from NDC coordinates, a camera object in a clean `scene`, and viewport `aspect`.
    pub fn set_from_camera(
        &mut self,
        ndc: Vec2,
        scene: &Scene,
        camera: Object,
        aspect: f32,
    ) -> Result<(), ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        let cam = scene
            .get::<Camera>(camera)
            .ok_or(ViewError::MissingCamera)?;
        let world = scene.world_matrix(camera).ok_or(ViewError::MissingCamera)?;
        let proj = cam.projection_matrix(aspect)?;
        let clip = proj * Mat4::from(world.inverse());
        let inv = clip.inverse();
        let start = inv.project_point3(ndc.extend(1.0));
        let end = inv.project_point3(ndc.extend(0.0));
        let span = end - start;
        let len = span.length();
        if !(len > 1e-9 && len.is_finite()) {
            return Err(ViewError::InvalidCamera);
        }
        self.origin = start;
        self.direction = span / len;
        self.near = 0.0;
        self.far = len;
        self.layers = cam.layers;
        Ok(())
    }

    /// Intersect against all geometries and sphere clouds in an extracted [`RenderList`], returning the closest hit.
    pub fn intersect_list(&self, list: &RenderList) -> Option<Hit> {
        let dir = self.direction.try_normalize()?;
        let start = self.origin + dir * self.near.max(0.0);
        let max_dist = (self.far - self.near.max(0.0)).max(0.0);
        if max_dist <= 0.0 {
            return None;
        }
        let mut best = max_dist;
        let mut hit = None;
        if self.layers == 0 {
            return None;
        }
        let narrow = self.layers != u32::MAX;
        // A shared mask applies to meshes only. Clouds have their own masks.
        let shared = match list.instance_layers.as_slice() {
            [all] => Some(*all),
            [] if narrow && list.has_own_table() => list.table.shared_layers(),
            _ => None,
        };
        let check_each = narrow && shared.is_none();
        let layers = list.layers_by_index();
        let batches = if shared.is_some_and(|mask| mask & self.layers == 0) {
            &[][..]
        } else {
            list.batches()
        };
        for b in batches {
            let geom = &b.geometry;
            for idx in b.instances.clone() {
                if check_each && layers(idx as usize).is_some_and(|l| l & self.layers == 0) {
                    continue;
                }
                let Some(inst) = list.instance_at(idx as usize) else {
                    continue;
                };
                let world = inst.world();
                let obj = list.objects()[idx as usize];
                raycast_geometry(
                    geom,
                    world,
                    (obj, idx as usize),
                    start,
                    dir,
                    &mut best,
                    &mut hit,
                );
            }
        }
        #[cfg(feature = "clouds")]
        for b in list.cloud_batches() {
            let data = &b.cloud.data;
            for idx in b.instances.clone() {
                if narrow
                    && list
                        .cloud_layers
                        .get(idx as usize)
                        .is_some_and(|l| l & self.layers == 0)
                {
                    continue;
                }
                let inst = list.cloud_instances()[idx as usize];
                let obj = list.cloud_objects()[idx as usize];
                raycast_cloud_inst(
                    data,
                    inst,
                    (obj, idx as usize),
                    start,
                    dir,
                    &mut best,
                    &mut hit,
                );
            }
        }
        hit
    }

    /// Zero-allocation nearest-hit raycast against every visible [`Mesh`], [`InstancedMesh`],
    /// and [`SphereCloud`] in a clean [`Scene`] within `[self.near, self.far]`.
    ///
    /// Uses 4-wide SIMD AABB broadphase culling in world/parent space before inverting any
    /// per-instance transform, progressively tightening the far clip on every hit. Returns the
    /// owning [`Object`] and exact mesh-local `instance` index (`0..im.len()` for [`InstancedMesh`],
    /// `0` for [`Mesh`] and [`SphereCloud`]).
    pub fn intersect_scene_nearest(&self, scene: &Scene) -> Option<Hit> {
        let dir = self.direction.try_normalize()?;
        let near = self.near.max(0.0);
        let mut best = (self.far - near).max(0.0);
        if best <= 0.0 {
            return None;
        }
        let start = self.origin + dir * near;
        let inv_dir = [1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z];
        let mut hit = None;

        if let Some(meshes) = scene.components.get::<Mesh>() {
            let mut cx = [0.0f32; 4];
            let mut cy = [0.0f32; 4];
            let mut cz = [0.0f32; 4];
            let mut hx = [0.0f32; 4];
            let mut hy = [0.0f32; 4];
            let mut hz = [0.0f32; 4];
            let mut staged = [(Affine3A::IDENTITY, 0usize); 4];
            let mut count = 0usize;

            for (idx, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
                if mesh.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() {
                    continue;
                }
                let wb = mesh.bounds.transformed(world);
                cx[count] = wb.center.x;
                cy[count] = wb.center.y;
                cz[count] = wb.center.z;
                hx[count] = wb.half_size.x;
                hy[count] = wb.half_size.y;
                hz[count] = wb.half_size.z;
                staged[count] = (world, idx);
                count += 1;
                if count == 4 {
                    let boxes = simd::Boxes {
                        cx: &cx,
                        cy: &cy,
                        cz: &cz,
                        hx: &hx,
                        hy: &hy,
                        hz: &hz,
                    };
                    let mut mask = ray_boxes_x4(start, inv_dir, best, boxes, 0);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let (w, mesh_idx) = staged[lane];
                        let obj = meshes.ids[mesh_idx];
                        if w.matrix3.determinant() != 0.0 {
                            raycast_geometry(
                                meshes.values[mesh_idx].geometry(),
                                w,
                                (obj, 0),
                                start,
                                dir,
                                &mut best,
                                &mut hit,
                            );
                        }
                    }
                    count = 0;
                }
            }
            for lane in 0..count {
                let c = Vec3::new(cx[lane], cy[lane], cz[lane]);
                let h = Vec3::new(hx[lane], hy[lane], hz[lane]);
                if intersects_inv(start - c, inv_dir, h, best) {
                    let (w, mesh_idx) = staged[lane];
                    let obj = meshes.ids[mesh_idx];
                    if w.matrix3.determinant() != 0.0 {
                        raycast_geometry(
                            meshes.values[mesh_idx].geometry(),
                            w,
                            (obj, 0),
                            start,
                            dir,
                            &mut best,
                            &mut hit,
                        );
                    }
                }
            }
        }

        if let Some(instanced) = scene.components.get::<InstancedMesh>() {
            for (&id, im) in instanced.ids.iter().zip(&instanced.values) {
                if im.mesh.layers & self.layers == 0 || im.transforms.is_empty() {
                    continue;
                }
                let Some(&parent_world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let geom = im.mesh.geometry();
                visit_instanced_ray_candidates(
                    im,
                    parent_world,
                    (start, dir),
                    &mut best,
                    |inst_idx, local_ray, far| {
                        raycast_geometry_local(
                            geom,
                            local_ray,
                            (id, inst_idx),
                            (start, dir),
                            far,
                            &mut hit,
                        );
                    },
                );
            }
        }

        #[cfg(feature = "clouds")]
        if let Some(clouds) = scene.components.get::<SphereCloud>() {
            for (&id, c) in clouds.ids.iter().zip(&clouds.values) {
                if c.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() || world.matrix3.determinant() == 0.0 {
                    continue;
                }
                let inst = cloud::CloudInstance::from_affine(world);
                raycast_cloud_inst(&c.data, inst, (id, 0), start, dir, &mut best, &mut hit);
            }
        }
        hit
    }

    /// Intersect against every visible [`Mesh`], [`InstancedMesh`], and [`SphereCloud`] in a clean [`Scene`],
    /// returning all hits sorted from nearest to farthest within `[self.near, self.far]`.
    pub fn intersect_scene(&self, scene: &Scene) -> Vec<Hit> {
        let Some(dir) = self.direction.try_normalize() else {
            return Vec::new();
        };
        let near = self.near.max(0.0);
        let max_dist = (self.far - near).max(0.0);
        if max_dist <= 0.0 {
            return Vec::new();
        }
        let start = self.origin + dir * near;
        let inv_dir = [1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z];
        let mut hits: Vec<(f32, Hit)> = Vec::new();

        if let Some(meshes) = scene.components.get::<Mesh>() {
            for (&id, mesh) in meshes.ids.iter().zip(&meshes.values) {
                if mesh.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() {
                    continue;
                }
                let wb = mesh.bounds.transformed(world);
                if !intersects_inv(start - wb.center, inv_dir, wb.half_size, max_dist)
                    || world.matrix3.determinant() == 0.0
                {
                    continue;
                }
                let mut best = max_dist;
                let mut hit = None;
                raycast_geometry(
                    mesh.geometry(),
                    world,
                    (id, 0),
                    start,
                    dir,
                    &mut best,
                    &mut hit,
                );
                if let Some(h) = hit {
                    hits.push((best, h));
                }
            }
        }
        if let Some(instanced) = scene.components.get::<InstancedMesh>() {
            for (&id, im) in instanced.ids.iter().zip(&instanced.values) {
                if im.mesh.layers & self.layers == 0 || im.transforms.is_empty() {
                    continue;
                }
                let Some(&parent_world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let geom = im.mesh.geometry();
                let mut far_limit = max_dist;
                visit_instanced_ray_candidates(
                    im,
                    parent_world,
                    (start, dir),
                    &mut far_limit,
                    |inst_idx, local_ray, far| {
                        let mut best = *far;
                        let mut hit = None;
                        raycast_geometry_local(
                            geom,
                            local_ray,
                            (id, inst_idx),
                            (start, dir),
                            &mut best,
                            &mut hit,
                        );
                        if let Some(h) = hit {
                            hits.push((best, h));
                        }
                    },
                );
            }
        }
        #[cfg(feature = "clouds")]
        if let Some(clouds) = scene.components.get::<SphereCloud>() {
            for (&id, c) in clouds.ids.iter().zip(&clouds.values) {
                if c.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() || world.matrix3.determinant() == 0.0 {
                    continue;
                }
                let inst = cloud::CloudInstance::from_affine(world);
                let mut best = max_dist;
                let mut hit = None;
                raycast_cloud_inst(&c.data, inst, (id, 0), start, dir, &mut best, &mut hit);
                if let Some(h) = hit {
                    hits.push((best, h));
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits.into_iter().map(|(_, h)| h).collect()
    }
}

/// 4-wide SIMD parent-space AABB broadphase over `im.transforms`, inverting `parent_world` once
/// and inverting each surviving `local` transform only when its AABB intersects the ray.
#[inline]
pub fn visit_instanced_ray_candidates(
    im: &InstancedMesh,
    parent_world: Affine3A,
    (start, dir): (Vec3, Vec3),
    far: &mut f32,
    mut on_hit: impl FnMut(usize, (Vec3, Vec3), &mut f32),
) {
    if !parent_world.is_finite() || parent_world.matrix3.determinant() == 0.0 {
        return;
    }
    let inv_parent = parent_world.inverse();
    let p_start = inv_parent.transform_point3(start);
    let p_dir = inv_parent.transform_vector3(dir);
    let p_inv_dir = [1.0 / p_dir.x, 1.0 / p_dir.y, 1.0 / p_dir.z];
    let bounds = im.mesh.geometry().bounds();
    let (blocks, tail) = im.transforms.as_chunks::<4>();
    for (bi, block) in blocks.iter().enumerate() {
        let mut cx = [0.0f32; 4];
        let mut cy = [0.0f32; 4];
        let mut cz = [0.0f32; 4];
        let mut hx = [0.0f32; 4];
        let mut hy = [0.0f32; 4];
        let mut hz = [0.0f32; 4];
        let mut finite_mask = 0u8;
        for lane in 0..4 {
            let local = block[lane];
            if local.is_finite() {
                let b = bounds.transformed(local);
                cx[lane] = b.center.x;
                cy[lane] = b.center.y;
                cz[lane] = b.center.z;
                hx[lane] = b.half_size.x;
                hy[lane] = b.half_size.y;
                hz[lane] = b.half_size.z;
                finite_mask |= 1 << lane;
            }
        }
        let boxes = simd::Boxes {
            cx: &cx,
            cy: &cy,
            cz: &cz,
            hx: &hx,
            hy: &hy,
            hz: &hz,
        };
        let mut mask = ray_boxes_x4(p_start, p_inv_dir, *far, boxes, 0) & finite_mask;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let local = block[lane];
            if local.matrix3.determinant() != 0.0 {
                let inv_local = local.inverse();
                on_hit(
                    bi * 4 + lane,
                    (
                        inv_local.transform_point3(p_start),
                        inv_local.transform_vector3(p_dir),
                    ),
                    far,
                );
            }
        }
    }
    let base = blocks.len() * 4;
    for (t, &local) in tail.iter().enumerate() {
        if !local.is_finite() {
            continue;
        }
        let b = bounds.transformed(local);
        if !intersects_inv(p_start - b.center, p_inv_dir, b.half_size, *far) {
            continue;
        }
        if local.matrix3.determinant() != 0.0 {
            let inv_local = local.inverse();
            on_hit(
                base + t,
                (
                    inv_local.transform_point3(p_start),
                    inv_local.transform_vector3(p_dir),
                ),
                far,
            );
        }
    }
}

/// Raycast a single world-transformed [`Geometry`] using SIMD cluster AABB + triangle culling.
pub fn raycast_geometry(
    geom: &Geometry,
    world: Affine3A,
    target: (Object, usize),
    start: Vec3,
    dir: Vec3,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    let inv = world.inverse();
    raycast_geometry_local(
        geom,
        (inv.transform_point3(start), inv.transform_vector3(dir)),
        target,
        (start, dir),
        best,
        hit,
    );
}

/// Raycast a [`Geometry`] with pre-transformed mesh-local ray `(o, d)` using IEEE-754 exact SIMD
/// cluster AABB and triangle culling (works on axis-aligned rays with zero direction components).
pub fn raycast_geometry_local(
    geom: &Geometry,
    (o, d): (Vec3, Vec3),
    (object, instance): (Object, usize),
    (start, dir): (Vec3, Vec3),
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    let bounds = geom.bounds();
    let inv_d = [1.0 / d.x, 1.0 / d.y, 1.0 / d.z];
    if !intersects_inv(o - bounds.center, inv_d, bounds.half_size, *best) {
        return;
    }
    let vertices = geom.vertices();
    let all_tris = geom.indices().as_chunks::<3>().0;
    let pick_ray = PickRay {
        local_origin: o,
        local_dir: d,
        world_start: start,
        world_ray: dir,
        object,
        instance,
    };
    #[cfg(feature = "virtual-geometry")]
    if let Some(clusters) = geom.clusters() {
        let boxes = clusters.boxes();
        let src_map = clusters.source_triangles.as_deref();
        let n_clusters = clusters.ranges.len().min(boxes.len());
        let mut ci = 0usize;
        while ci + 4 <= n_clusters {
            let mut mask = ray_boxes_x4(o, inv_d, *best, boxes, ci);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let [first_index, index_count] = clusters.ranges[ci + lane];
                let tri_start = (first_index / 3) as usize;
                let tri_count = (index_count / 3) as usize;
                if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count) {
                    pick_triangles_mapped(vertices, slice, tri_start, src_map, pick_ray, best, hit);
                }
            }
            ci += 4;
        }
        while ci < n_clusters {
            let c = Vec3::from(boxes.center(ci));
            let h = Vec3::from(boxes.half(ci));
            if intersects_inv(o - c, inv_d, h, *best) {
                let [first_index, index_count] = clusters.ranges[ci];
                let tri_start = (first_index / 3) as usize;
                let tri_count = (index_count / 3) as usize;
                if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count) {
                    pick_triangles_mapped(vertices, slice, tri_start, src_map, pick_ray, best, hit);
                }
            }
            ci += 1;
        }
    } else {
        pick_triangles_mapped(vertices, all_tris, 0, None, pick_ray, best, hit);
    }
    #[cfg(not(feature = "virtual-geometry"))]
    {
        pick_triangles_mapped(vertices, all_tris, 0, None, pick_ray, best, hit);
    }
}

/// Raycast one [`cloud::CloudInstance`] against an analytical [`cloud::CloudData`].
#[cfg(feature = "clouds")]
pub fn raycast_cloud_inst(
    data: &cloud::CloudData,
    inst: cloud::CloudInstance,
    (object, instance): (Object, usize),
    start: Vec3,
    dir: Vec3,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    let (o_local, d_local) = inst.inverse_ray(start, dir);
    let b_center = data.bounds.center;
    let b_rad = data.radius;
    if b_rad > 0.0 {
        let inside = (o_local - b_center).length_squared() <= b_rad * b_rad;
        if !inside && cloud::intersect_sphere(o_local, d_local, b_center, b_rad, *best).is_none() {
            return;
        }
    }
    for (idx, s) in data.spheres.iter().enumerate() {
        let r = s.core_radius();
        if let Some(t) = cloud::intersect_sphere(o_local, d_local, s.center_vec(), r, *best) {
            *best = t;
            let w_center = inst.transform_point(s.center_vec());
            let w_radius = r * inst.scale().abs();
            *hit = Some(Hit {
                object,
                instance,
                triangle: idx,
                raw_triangle: idx,
                position: start + t * dir,
                barycentric: Vec3::X,
                cloud_sphere: Some((w_center, w_radius)),
            });
        }
    }
}
