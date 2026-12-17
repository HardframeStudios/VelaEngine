//! Three.js-style high-level scene building blocks: [`Group`], [`Lod`],
//! [`InstancedMesh`], [`Raycaster`], and [`Clock`].

pub use crate::shader::{CompiledShader, NodeMaterial, ShaderContract, tsl};
use crate::{
    cloud::{self, SphereCloud},
    geometry::{Geometry, GeometryError, Material, Mesh},
    scene::{Builder, Object, Scene},
    simd,
    view::{
        Camera, Hit, RenderList, ViewError,
        pick::{PickRay, intersects, intersects_inv, pick_triangles_mapped, ray_boxes_x4},
    },
};
use glam::{Affine3A, Mat4, Vec2, Vec3};
use std::time::Instant;

/// Marker component for transform-only hierarchy containers, matching three.js `Group`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group;

impl Scene {
    /// Spawn a named [`Group`] node in the scene hierarchy, like `new THREE.Group()`.
    pub fn group(&mut self, name: impl Into<String>) -> Builder<'_> {
        self.add(name).with(Group)
    }
}

/// Three.js-style discrete level-of-detail builder (`LOD.addLevel`), convertible into a [`Mesh`].
#[derive(Clone, Default)]
pub struct Lod {
    /// `(geometry, error)` pairs; the level with error `0.0` (or smallest error) becomes the base mesh.
    pub levels: Vec<(Geometry, f32)>,
}

impl Lod {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one detail level (`error >= 0.0`, finite). Levels are ordered automatically by error.
    pub fn add_level(
        &mut self,
        geometry: Geometry,
        error: f32,
    ) -> Result<&mut Self, GeometryError> {
        if !(error.is_finite() && error >= 0.0) {
            return Err(GeometryError::InvalidLodError);
        }
        let idx = self.levels.partition_point(|(_, e)| *e < error);
        self.levels.insert(idx, (geometry, error));
        Ok(self)
    }

    /// Build a [`Mesh`] from the registered levels (finest geometry as base, coarser levels as LODs).
    pub fn into_mesh(self, material: impl Into<Material>) -> Result<Mesh, GeometryError> {
        let mut iter = self.levels.into_iter();
        let Some((base, _)) = iter.next() else {
            return Err(GeometryError::Empty);
        };
        let mut mesh = Mesh::new(base, material);
        for (geom, err) in iter {
            mesh.add_level(geom, err.max(1e-6))?;
        }
        Ok(mesh)
    }
}

/// Batched per-instance transforms and optional per-instance colors sharing one [`Mesh`],
/// matching three.js `InstancedMesh(geometry, material, count)`.
///
/// Extracted natively into [`crate::view::InstanceTable`] and rendered across `Canvas`,
/// `gpu::Renderer`, `LightingPipeline` (including CSM shadows & Hi-Z), and [`Raycaster`].
#[derive(Clone)]
pub struct InstancedMesh {
    pub mesh: Mesh,
    pub transforms: Vec<Affine3A>,
    pub colors: Option<Vec<Vec3>>,
}

impl InstancedMesh {
    pub fn new(geometry: Geometry, material: impl Into<Material>, count: usize) -> Self {
        Self {
            mesh: Mesh::new(geometry, material),
            transforms: vec![Affine3A::IDENTITY; count],
            colors: None,
        }
    }

    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Set the local-to-object transform matrix of instance `index`.
    pub fn set_matrix_at(&mut self, index: usize, matrix: Affine3A) -> bool {
        if let Some(slot) = self.transforms.get_mut(index) {
            *slot = matrix;
            true
        } else {
            false
        }
    }

    pub fn matrix_at(&self, index: usize) -> Option<Affine3A> {
        self.transforms.get(index).copied()
    }

    /// Set the linear RGB color override of instance `index` (lazily allocates the color buffer).
    pub fn set_color_at(&mut self, index: usize, color: impl Into<Vec3>) -> bool {
        if index >= self.transforms.len() {
            return false;
        }
        let base = self.mesh.material.color;
        let len = self.transforms.len();
        let colors = self.colors.get_or_insert_with(|| vec![base; len]);
        if colors.len() < len {
            colors.resize(len, base);
        }
        colors[index] = color.into();
        true
    }

    pub fn color_at(&self, index: usize) -> Option<Vec3> {
        self.colors.as_ref()?.get(index).copied()
    }
}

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
        for b in list.batches() {
            let geom = &b.geometry;
            for idx in b.instances.clone() {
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
        for b in list.cloud_batches() {
            let data = &b.cloud.data;
            for idx in b.instances.clone() {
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
        let mut hits: Vec<(f32, Hit)> = Vec::new();

        if let Some(meshes) = scene.components.get::<Mesh>() {
            for (&id, mesh) in meshes.ids.iter().zip(&meshes.values) {
                if mesh.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() || world.matrix3.determinant() == 0.0 {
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
                if im.mesh.layers & self.layers == 0 {
                    continue;
                }
                let Some(&parent_world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let geom = im.mesh.geometry();
                for (inst_idx, &local) in im.transforms.iter().enumerate() {
                    let world = parent_world * local;
                    if !world.is_finite() || world.matrix3.determinant() == 0.0 {
                        continue;
                    }
                    let mut best = max_dist;
                    let mut hit = None;
                    raycast_geometry(geom, world, (id, inst_idx), start, dir, &mut best, &mut hit);
                    if let Some(h) = hit {
                        hits.push((best, h));
                    }
                }
            }
        }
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

/// Raycast a single world-transformed [`Geometry`] using SIMD cluster AABB + triangle culling.
pub fn raycast_geometry(
    geom: &Geometry,
    world: Affine3A,
    (object, instance): (Object, usize),
    start: Vec3,
    dir: Vec3,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    let inv = world.inverse();
    let o = inv.transform_point3(start);
    let d = inv.transform_vector3(dir);
    let bounds = geom.bounds();
    let non_zero = d.x != 0.0 && d.y != 0.0 && d.z != 0.0;
    let inv_d = if non_zero {
        let r = simd::rcp_nr_x4([d.x, d.y, d.z, 1.0]);
        [r[0], r[1], r[2]]
    } else {
        [0.0; 3]
    };
    let box_hit = if non_zero {
        intersects_inv(o - bounds.center, inv_d, bounds.half_size, *best)
    } else {
        intersects(o - bounds.center, d, bounds.half_size, *best)
    };
    if !box_hit {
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
    if let Some(clusters) = geom.clusters() {
        let boxes = clusters.boxes();
        let src_map = clusters.source_triangles.as_deref();
        let n_clusters = clusters.ranges.len().min(boxes.len());
        let mut ci = 0usize;
        if non_zero {
            while ci + 4 <= n_clusters {
                let mut mask = ray_boxes_x4(o, inv_d, *best, boxes, ci);
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let [first_index, index_count] = clusters.ranges[ci + lane];
                    let tri_start = (first_index / 3) as usize;
                    let tri_count = (index_count / 3) as usize;
                    if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count) {
                        pick_triangles_mapped(
                            vertices, slice, tri_start, src_map, pick_ray, best, hit,
                        );
                    }
                }
                ci += 4;
            }
        }
        while ci < n_clusters {
            let c = Vec3::from(boxes.center(ci));
            let h = Vec3::from(boxes.half(ci));
            let hit_box = if non_zero {
                intersects_inv(o - c, inv_d, h, *best)
            } else {
                intersects(o - c, d, h, *best)
            };
            if hit_box {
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
}

/// Raycast one [`cloud::CloudInstance`] against an analytical [`cloud::CloudData`].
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

/// Three.js-style wall-clock timer (`THREE.Clock`) returning frame delta and elapsed seconds.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub auto_start: bool,
    pub running: bool,
    pub start_time: Option<Instant>,
    pub last_time: Option<Instant>,
    pub elapsed: f32,
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock {
    pub fn new() -> Self {
        Self::with_auto_start(true)
    }

    pub fn with_auto_start(auto_start: bool) -> Self {
        Self {
            auto_start,
            running: false,
            start_time: None,
            last_time: None,
            elapsed: 0.0,
        }
    }

    pub fn start(&mut self) {
        let now = Instant::now();
        self.start_time = Some(now);
        self.last_time = Some(now);
        self.elapsed = 0.0;
        self.running = true;
    }

    pub fn stop(&mut self) {
        let _ = self.get_elapsed_time();
        self.running = false;
        self.auto_start = false;
    }

    /// Seconds since the previous call to [`Clock::get_delta`] (or [`Clock::start`]).
    pub fn get_delta(&mut self) -> f32 {
        if self.auto_start && !self.running {
            self.start();
            return 0.0;
        }
        if !self.running {
            return 0.0;
        }
        let now = Instant::now();
        let dt = self.last_time.map_or(0.0, |prev| {
            now.saturating_duration_since(prev).as_secs_f32()
        });
        self.last_time = Some(now);
        if let Some(start) = self.start_time {
            self.elapsed = now.saturating_duration_since(start).as_secs_f32();
        }
        dt
    }

    /// Total elapsed seconds while the clock has been running.
    pub fn get_elapsed_time(&mut self) -> f32 {
        let _ = self.get_delta();
        self.elapsed
    }
}
