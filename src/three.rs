//! Three.js-style high-level scene building blocks: [`Group`], [`Lod`],
//! [`InstancedMesh`], [`Raycaster`], and [`Clock`].

#[cfg(feature = "clouds")]
use crate::cloud::{self, SphereCloud};
#[cfg(feature = "shader")]
pub use crate::shader::{CompiledShader, NodeMaterial, ShaderContract, tsl};
#[cfg(feature = "virtual-geometry")]
use crate::view::pick::ray_boxes_x4;
use crate::{
    geometry::{Geometry, GeometryError, Material, Mesh},
    scene::{Builder, Object, Scene},
    simd,
    view::{
        Camera, Hit, RenderList, ViewError,
        pick::{PickRay, intersects, intersects_inv, pick_triangles_mapped},
    },
};
#[path = "three_raycast.rs"]
pub mod raycast;

use glam::{Affine3A, Mat4, Vec2, Vec3};
pub use vela_time::Clock;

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

/// One discrete detail band in a [`LodGroup`].
#[derive(Clone, Debug, Default)]
pub struct LodGroupEntry {
    /// Minimum camera distance (world units) at which this band may activate.
    pub min_distance: f32,
    /// Optional minimum projected sphere diameter in pixels required for this band (`0.0` = ignore).
    pub min_screen_pixels: f32,
    /// Scene nodes (meshes with distinct materials, lights, or subtrees) enabled for this band.
    pub objects: Vec<Object>,
}

/// Distance and screen-size driven node-switching LOD group supporting distinct
/// materials, child subtrees, light toggling, hysteresis, and terminal cull-out.
#[derive(Clone, Debug, Default)]
pub struct LodGroup {
    /// Bounding sphere radius around the group node in world units (used for screen-pixel tests).
    pub radius: f32,
    /// Maximum view distance beyond which all levels are hidden (`0.0` = infinite).
    pub max_distance: f32,
    /// Minimum projected diameter in pixels below which all levels are hidden (`0.0` = disabled).
    pub min_screen_pixels: f32,
    /// Fractional hysteresis band (`0.0..0.5`, default `0.05`) preventing border flicker.
    pub hysteresis: f32,
    /// Ordered detail bands (finest first).
    pub levels: Vec<LodGroupEntry>,
    /// Currently active band index (`None` when culled or not yet evaluated).
    pub active: Option<usize>,
    /// `None` is a valid selection: initially culled groups still need to hide their children.
    pub initialized: bool,
}

impl LodGroup {
    pub fn new(radius: f32) -> Self {
        Self {
            radius: radius.max(0.0),
            max_distance: 0.0,
            min_screen_pixels: 0.0,
            hysteresis: 0.05,
            levels: Vec::new(),
            active: None,
            initialized: false,
        }
    }

    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = if max_distance.is_finite() && max_distance > 0.0 {
            max_distance
        } else {
            0.0
        };
        self
    }

    pub fn with_min_screen_pixels(mut self, pixels: f32) -> Self {
        self.min_screen_pixels = if pixels.is_finite() && pixels > 0.0 {
            pixels
        } else {
            0.0
        };
        self
    }

    pub fn with_hysteresis(mut self, hysteresis: f32) -> Self {
        self.hysteresis = if hysteresis.is_finite() {
            hysteresis.clamp(0.0, 0.5)
        } else {
            0.05
        };
        self
    }

    /// Register a distance-switched level (levels are kept sorted by ascending `min_distance`).
    pub fn add_level(mut self, min_distance: f32, objects: impl Into<Vec<Object>>) -> Self {
        let d = if min_distance.is_finite() && min_distance > 0.0 {
            min_distance
        } else {
            0.0
        };
        let idx = self.levels.partition_point(|e| e.min_distance < d);
        self.initialized = false;
        self.levels.insert(
            idx,
            LodGroupEntry {
                min_distance: d,
                min_screen_pixels: 0.0,
                objects: objects.into(),
            },
        );
        self
    }

    /// Register a screen-pixel threshold level (kept sorted by descending `min_screen_pixels`).
    pub fn add_screen_level(
        mut self,
        min_screen_pixels: f32,
        objects: impl Into<Vec<Object>>,
    ) -> Self {
        let px = if min_screen_pixels.is_finite() && min_screen_pixels > 0.0 {
            min_screen_pixels
        } else {
            0.0
        };
        let idx = self.levels.partition_point(|e| e.min_screen_pixels > px);
        self.initialized = false;
        self.levels.insert(
            idx,
            LodGroupEntry {
                min_distance: 0.0,
                min_screen_pixels: px,
                objects: objects.into(),
            },
        );
        self
    }

    /// Select the active level index (`None` if culled by `max_distance` or `min_screen_pixels`).
    pub fn select(
        &self,
        distance: f32,
        screen_px_per_unit: f32,
        perspective: bool,
    ) -> Option<usize> {
        if self.levels.is_empty() {
            return None;
        }
        let hyst = self.hysteresis;
        let cull_scale = if self.active.is_some() {
            1.0 + hyst
        } else {
            1.0 - hyst
        };
        if self.max_distance > 0.0 && (distance - self.radius) > self.max_distance * cull_scale {
            return None;
        }
        let diameter_px = if screen_px_per_unit > 0.0 {
            if perspective {
                (2.0 * self.radius * screen_px_per_unit) / distance.max(1e-4)
            } else {
                2.0 * self.radius * screen_px_per_unit
            }
        } else {
            f32::INFINITY
        };
        if self.min_screen_pixels > 0.0 && screen_px_per_unit > 0.0 {
            let px_thresh = if self.active.is_some() {
                self.min_screen_pixels * (1.0 - hyst)
            } else {
                self.min_screen_pixels * (1.0 + hyst)
            };
            if diameter_px < px_thresh {
                return None;
            }
        }
        let screen_mode = self.levels.iter().any(|e| e.min_screen_pixels > 0.0);
        if screen_mode && screen_px_per_unit > 0.0 {
            for (i, entry) in self.levels.iter().enumerate() {
                let thresh = if self.active == Some(i) {
                    entry.min_screen_pixels * (1.0 - hyst)
                } else {
                    entry.min_screen_pixels
                };
                if diameter_px >= thresh {
                    return Some(i);
                }
            }
            return None;
        }
        let mut chosen = 0usize;
        for (i, entry) in self.levels.iter().enumerate() {
            let thresh = match self.active {
                Some(cur) if cur >= i => entry.min_distance * (1.0 - hyst),
                Some(_) => entry.min_distance * (1.0 + hyst),
                None => entry.min_distance,
            };
            if distance >= thresh {
                chosen = i;
            }
        }
        Some(chosen)
    }

    /// Evaluate every [`LodGroup`] in `scene` against `camera` and update child visibility.
    /// Returns the number of groups initialized or switched.
    pub fn update_all(
        scene: &mut Scene,
        camera: Object,
        viewport_height: u32,
    ) -> Result<usize, ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        let Some(&cam) = scene.get::<Camera>(camera) else {
            return Err(ViewError::MissingCamera);
        };
        let Some(cam_world) = scene.world_matrix(camera) else {
            return Err(ViewError::MissingCamera);
        };
        let cam_pos = Vec3::from(cam_world.translation);
        let proj = cam.projection_matrix(1.0)?;
        let perspective = matches!(cam.projection, crate::view::Projection::Perspective { .. });
        let proj_px = viewport_height as f32 * proj.y_axis.y.abs();
        let screen_px_per_unit = if proj_px.is_finite() && proj_px > 0.0 {
            0.5 * proj_px
        } else {
            0.0
        };
        let Some(groups) = scene.components.get_mut::<Self>() else {
            return Ok(0);
        };
        // Visibility edits mark subtrees but cannot change world positions
        // during this pass. Read the dense column without staging allocations.
        let graph = &mut scene.graph;
        let mut changed = 0;
        for row in 0..groups.values.len() {
            let world = &graph.worlds[groups.ids[row].index()];
            let dist = Vec3::from(world.translation).distance(cam_pos);
            let group = &groups.values[row];
            let next = group.select(dist, screen_px_per_unit, perspective);
            if group.initialized && next == group.active {
                continue;
            }
            groups.touch_row(row as u32);
            let group = &mut groups.values[row];
            group.initialized = true;
            group.active = next;
            changed += 1;
            // Enable the selected band last so shared objects stay visible.
            for (i, entry) in group.levels.iter().enumerate() {
                if Some(i) != next {
                    for &obj in &entry.objects {
                        if obj.scene == scene.id && graph.node(obj).is_some() {
                            graph.set_visible(obj, false);
                        }
                    }
                }
            }
            if let Some(i) = next {
                for &obj in &group.levels[i].objects {
                    if obj.scene == scene.id && graph.node(obj).is_some() {
                        graph.set_visible(obj, true);
                    }
                }
            }
        }
        if changed > 0 {
            scene.update_world();
        }
        Ok(changed)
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
    /// Optional per-instance UV translation (repeat-addressed) for repeated PBR stock.
    #[cfg(feature = "instance-uv-phase")]
    pub uv_phases: Option<Vec<glam::Vec2>>,
    /// Optional per-instance PBR material slot overrides (`u32::MAX` inherits `mesh.material_id`).
    #[cfg(feature = "pbr")]
    pub material_ids: Option<Vec<u32>>,
}

impl InstancedMesh {
    pub fn new(geometry: Geometry, material: impl Into<Material>, count: usize) -> Self {
        Self {
            mesh: Mesh::new(geometry, material),
            transforms: vec![Affine3A::IDENTITY; count],
            colors: None,
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: None,
            #[cfg(feature = "pbr")]
            material_ids: None,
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

    /// Set the per-instance UV phase translation of instance `index` (lazily allocates the phase
    /// buffer). Leave `phase.x == 0.0` to keep U fixed (e.g. stains near walls) while shifting V.
    #[cfg(feature = "instance-uv-phase")]
    pub fn set_uv_phase_at(&mut self, index: usize, phase: impl Into<glam::Vec2>) -> bool {
        if index >= self.transforms.len() {
            return false;
        }
        let len = self.transforms.len();
        let phases = self
            .uv_phases
            .get_or_insert_with(|| vec![glam::Vec2::ZERO; len]);
        if phases.len() < len {
            phases.resize(len, glam::Vec2::ZERO);
        }
        phases[index] = phase.into();
        true
    }

    /// Return the explicit per-instance UV phase for `index`, if set.
    #[cfg(feature = "instance-uv-phase")]
    pub fn uv_phase_at(&self, index: usize) -> Option<glam::Vec2> {
        self.uv_phases.as_ref()?.get(index).copied()
    }

    /// Return the effective CPU-side UV phase for `index` (`Vec2::ZERO` when absent),
    /// matching the GPU repeat-addressed translation for OBJ/asset exporters.
    #[cfg(feature = "instance-uv-phase")]
    pub fn effective_uv_phase_at(&self, index: usize) -> glam::Vec2 {
        self.uv_phase_at(index).unwrap_or(glam::Vec2::ZERO)
    }

    /// Return the GPU-packed `unorm16x2` UV phase word for `index`.
    #[cfg(feature = "instance-uv-phase")]
    pub fn packed_uv_phase_at(&self, index: usize) -> u32 {
        self.uv_phase_at(index)
            .map_or(0, crate::simd::pack::pack_uv_phase)
    }

    /// Override the PBR material slot for instance `index` without splitting batches
    /// (lazily allocates the per-instance material array with `u32::MAX` inheriting `mesh.material_id`).
    #[cfg(feature = "pbr")]
    pub fn set_material_id_at(&mut self, index: usize, material_id: u32) -> bool {
        if index >= self.transforms.len() || material_id == u32::MAX {
            return false;
        }
        let len = self.transforms.len();
        let ids = self.material_ids.get_or_insert_with(|| vec![u32::MAX; len]);
        if ids.len() < len {
            ids.resize(len, u32::MAX);
        }
        ids[index] = material_id;
        true
    }

    /// Clear any per-instance material override for `index`, reverting to `mesh.material_id`.
    #[cfg(feature = "pbr")]
    pub fn clear_material_id_at(&mut self, index: usize) -> bool {
        let Some(ids) = self.material_ids.as_mut() else {
            return false;
        };
        let Some(slot) = ids.get_mut(index) else {
            return false;
        };
        *slot = u32::MAX;
        true
    }

    /// Explicit per-instance PBR material override for `index`, if set.
    #[cfg(feature = "pbr")]
    pub fn material_id_at(&self, index: usize) -> Option<u32> {
        self.material_ids
            .as_ref()?
            .get(index)
            .copied()
            .filter(|&id| id != u32::MAX)
    }

    /// Effective PBR material slot for `index` (explicit override or fallback `mesh.material_id`).
    #[cfg(feature = "pbr")]
    pub fn effective_material_id_at(&self, index: usize) -> Option<u32> {
        self.material_id_at(index).or(self.mesh.material_id)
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
        #[cfg(feature = "clouds")]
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
                let mut limit = max_dist;
                raycast::visit_instanced_candidates(
                    im,
                    parent_world,
                    start,
                    dir,
                    &mut limit,
                    |inst_idx, world, _| {
                        let mut best = max_dist;
                        let mut hit = None;
                        raycast_geometry(
                            geom,
                            world,
                            (id, inst_idx),
                            start,
                            dir,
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
    #[cfg(feature = "virtual-geometry")]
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
    #[cfg(not(feature = "virtual-geometry"))]
    {
        let _ = (non_zero, inv_d);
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
