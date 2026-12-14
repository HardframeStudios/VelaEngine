//! Backend-neutral, owned snapshots. Nothing in the extracted list borrows the
//! scene. Multiple cameras (or a renderer thread) can keep independent lists.
use crate::{
    cloud::{self, CloudInstance, SphereCloud},
    clusters::{ClusterCull, Clusters},
    geometry::{Bounds, Geometry, Material, Mesh},
    scene::{Object, Scene},
    simd,
    store::{Column, KeyMap},
};
use glam::{Affine3A, Mat3A, Mat4, Vec2, Vec3, Vec4};
use std::{collections::HashMap, fmt, ops::Range};

#[path = "view_table.rs"]
pub mod table;
pub use table::InstanceTable;

#[derive(Clone, Copy, Debug)]
pub enum Projection {
    /// Vertical field of view in degrees, as in three.js.
    Perspective {
        fov: f32,
    },
    Orthographic {
        height: f32,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub projection: Projection,
    pub near: f32,
    pub far: f32,
    pub layers: u32,
    /// Pixel error budget. Zero forces original meshes.
    pub lod_pixels: f32,
}
impl Default for Camera {
    fn default() -> Self {
        Self::perspective(55., 0.05, 1000.)
    }
}
impl Camera {
    /// `fov` is the vertical field of view in degrees, like three.js
    /// `PerspectiveCamera(fov, aspect, near, far)`. The aspect ratio comes from
    /// the viewport of each extraction.
    pub fn perspective(fov: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::Perspective { fov },
            near,
            far,
            layers: u32::MAX,
            lod_pixels: 1.,
        }
    }
    pub fn orthographic(height: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::Orthographic { height },
            ..Self::perspective(0., near, far)
        }
    }
    /// Finite reverse-Z (near = 1, far = 0) for WebGPU, Vulkan and Metal.
    pub fn projection_matrix(&self, aspect: f32) -> Result<Mat4, ViewError> {
        let (n, f) = (self.near, self.far);
        if !(aspect > 0.
            && aspect.is_finite()
            && n > 0.
            && f > n
            && f.is_finite()
            && self.lod_pixels >= 0.
            && self.lod_pixels.is_finite())
        {
            return Err(ViewError::InvalidCamera);
        }
        let (y, z, w, t, b) = match self.projection {
            Projection::Perspective { fov } if fov > 0. && fov < 180. => (
                1. / (fov.to_radians() * 0.5).tan(),
                n / (f - n),
                -1.,
                n * (f / (f - n)),
                0.,
            ),
            Projection::Orthographic { height } if height > 0. && height.is_finite() => {
                (2. / height, 1. / (f - n), 0., f / (f - n), 1.)
            }
            _ => return Err(ViewError::InvalidCamera),
        };
        let matrix = Mat4::from_cols(
            Vec4::X * (y / aspect),
            Vec4::Y * y,
            Vec4::new(0., 0., z, w),
            Vec4::new(0., 0., t, b),
        );
        if !matrix.is_finite() || matrix.determinant() == 0. {
            return Err(ViewError::InvalidCamera);
        }
        Ok(matrix)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// World direction toward the sun.
    pub direction: Vec3,
    pub radiance: Vec3,
    pub sky: Vec3,
    pub ground: Vec3,
}
impl Default for Light {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.45, 0.8, 0.35).normalize(),
            radiance: Vec3::new(3.6, 3.15, 2.8),
            sky: Vec3::new(0.38, 0.49, 0.72),
            ground: Vec3::new(0.14, 0.09, 0.08),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewError {
    DirtyScene,
    MissingCamera,
    InvalidCamera,
    EmptyViewport,
    TooManyInstances,
}
impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "view extraction: {self:?}")
    }
}
impl std::error::Error for ViewError {}

/// Direct GPU vertex stream: 3 affine rows and 2 material vectors. No padded
/// 4th row or normal matrix. Normals use signed cofactors in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Instance {
    pub rows: [[f32; 4]; 3],
    pub color_metallic: [f32; 4],
    pub emission_roughness: [f32; 4],
}
impl Instance {
    pub fn new(world: Affine3A, material: Material) -> Self {
        let m = Mat4::from(world);
        Self {
            rows: [
                m.row(0).to_array(),
                m.row(1).to_array(),
                m.row(2).to_array(),
            ],
            color_metallic: material
                .color
                .extend(material.metalness.clamp(0., 1.))
                .to_array(),
            emission_roughness: material
                .emissive
                .extend(material.roughness.clamp(0.08, 1.))
                .to_array(),
        }
    }
    pub fn world(&self) -> Affine3A {
        let [a, b, c] = self.rows;
        Affine3A::from_cols_array(&[
            a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2], a[3], b[3], c[3],
        ])
    }
}
#[derive(Clone)]
pub struct Batch {
    pub geometry: Geometry,
    pub instances: Range<u32>,
    /// How many instances at the end of the range are only partly in view and
    /// are drawn cluster by cluster (see [`RenderList::clusters`]) on the GPU.
    pub clustered: u32,
}
/// One run of consecutive clusters of a partly visible instance: an index range
/// of the batch geometry drawn for one instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterDraw {
    pub batch: u32,
    /// Position of the instance in `rows`, `instances` and `objects`.
    pub instance: u32,
    pub first_index: u32,
    pub index_count: u32,
}
#[derive(Clone)]
pub struct CloudBatch {
    pub cloud: SphereCloud,
    pub instances: Range<u32>,
}
#[derive(Default, Clone, Copy, Debug)]
pub struct ViewStats {
    pub considered: usize,
    pub culled: usize,
    pub simplified: usize,
    pub triangles: u64,
    pub spheres_considered: usize,
    pub spheres_visible: usize,
    pub cloud_instances_visible: usize,
    /// Rows of the retained [`InstanceTable`] rewritten by this extraction.
    pub refreshed: usize,
    /// Clusters of partly visible instances that were tested, and those in view.
    pub clusters: usize,
    pub clusters_visible: usize,
}

/// `instances` and `objects` are parallel and grouped by `batches`.
/// `cloud_instances` and `cloud_objects` are parallel and grouped by `cloud_batches`.
/// `groups`, `visible`, `mask`, `cloud_groups`, and `cloud_visible` are extraction scratch space.
/// `table` is retained between extractions of the same scene.
#[derive(Default)]
pub struct RenderList {
    pub scene_id: u32,
    pub graph_epoch: u64,
    pub mesh_epoch: u64,
    pub clip: Mat4,
    pub view: Affine3A,
    pub projection: Mat4,
    pub near: f32,
    pub far: f32,
    pub eye: Vec3,
    pub parallel: Option<Vec3>,
    pub instances: Vec<Instance>,
    /// Mesh column row (and record of the GPU instance buffer) of every instance.
    pub rows: Vec<u32>,
    pub objects: Vec<Object>,
    pub batches: Vec<Batch>,
    pub cloud_batches: Vec<CloudBatch>,
    pub cloud_instances: Vec<CloudInstance>,
    pub cloud_objects: Vec<Object>,
    /// Geometry key to batch index.
    pub groups: KeyMap<usize>,
    /// (batch, mesh column row) of every accepted mesh.
    pub visible: Vec<(usize, usize)>,
    /// World boxes and packed instances of every mesh row.
    pub table: InstanceTable,
    /// One bit per mesh row: set when its world box touches the frustum.
    pub mask: Vec<u64>,
    /// Index ranges of the clustered instances that are only partly in view,
    /// ordered by instance. Consecutive clusters are merged into one range.
    pub clusters: Vec<ClusterDraw>,
    /// Set to a number of clusters to stop merging at multiples of it and record
    /// the world box of every range in `cluster_boxes`: small ranges that a GPU
    /// occlusion test can reject one by one. Zero merges freely and records no boxes.
    pub cluster_group: u32,
    /// World box of every entry of `clusters` as center and half size (`xyz` of
    /// two `vec4`), filled when `cluster_group` is not zero.
    pub cluster_boxes: Vec<[f32; 8]>,
    /// Indices into `visible` of the partly visible clustered instances, ascending.
    pub partial: Vec<u32>,
    /// Next slot of every batch's clustered tail while instances are placed.
    pub tails: Vec<u32>,
    /// Cluster culling workspace.
    pub cluster_cull: ClusterCull,
    /// SphereCloud key to cloud batch index.
    pub cloud_groups: HashMap<usize, usize>,
    /// (cloud_batch, cloud column row) of every accepted cloud instance.
    pub cloud_visible: Vec<(usize, usize)>,
    pub stats: ViewStats,
}
impl RenderList {
    pub fn new() -> Self {
        Self::default()
    }
    /// Retain exactly the draw streams for historical picking and software
    /// rendering, not extraction scratch space. A snapshot has no `rows` and no
    /// `table`, so the GPU renderers draw none of its meshes.
    pub fn snapshot(&self) -> Self {
        Self {
            scene_id: self.scene_id,
            graph_epoch: self.graph_epoch,
            mesh_epoch: self.mesh_epoch,
            clip: self.clip,
            view: self.view,
            projection: self.projection,
            near: self.near,
            far: self.far,
            eye: self.eye,
            parallel: self.parallel,
            instances: self.instances.clone(),
            objects: self.objects.clone(),
            batches: self.batches.clone(),
            clusters: self.clusters.clone(),
            cloud_batches: self.cloud_batches.clone(),
            cloud_instances: self.cloud_instances.clone(),
            cloud_objects: self.cloud_objects.clone(),
            stats: self.stats,
            ..Self::default()
        }
    }
    pub fn instances(&self) -> &[Instance] {
        &self.instances
    }
    /// Mesh rows of `instances`, in the same order. They index `table` and the
    /// GPU instance buffer uploaded from it.
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }
    pub fn objects(&self) -> &[Object] {
        &self.objects
    }
    pub fn batches(&self) -> &[Batch] {
        &self.batches
    }
    pub fn cloud_batches(&self) -> &[CloudBatch] {
        &self.cloud_batches
    }
    pub fn cloud_instances(&self) -> &[CloudInstance] {
        &self.cloud_instances
    }
    pub fn cloud_objects(&self) -> &[Object] {
        &self.cloud_objects
    }
    pub fn has_clouds(&self) -> bool {
        !self.cloud_batches.is_empty()
    }
    pub fn stats(&self) -> ViewStats {
        self.stats
    }
    pub fn view_projection(&self) -> Mat4 {
        self.clip
    }
    pub fn view_matrix(&self) -> Affine3A {
        self.view
    }
    pub fn projection_matrix(&self) -> Mat4 {
        self.projection
    }
    pub fn eye(&self) -> Vec3 {
        self.eye
    }
    /// Constant direction to the viewer for an orthographic projection.
    pub fn parallel(&self) -> Option<Vec3> {
        self.parallel
    }
    /// Update transforms first, then extract a view. Use `extract` directly after App::step.
    pub fn capture(
        &mut self,
        scene: &mut Scene,
        camera: Object,
        width: u32,
        height: u32,
    ) -> Result<(), ViewError> {
        scene.update_world();
        self.extract(scene, camera, width, height)
    }
    /// Update transforms first, then extract only shadow-casting meshes (`Mesh::cast_shadows`).
    pub fn capture_casters(
        &mut self,
        scene: &mut Scene,
        camera: Object,
        width: u32,
        height: u32,
    ) -> Result<(), ViewError> {
        scene.update_world();
        self.extract_casters(scene, camera, width, height)
    }
    pub fn extract(
        &mut self,
        scene: &Scene,
        camera: Object,
        width: u32,
        height: u32,
    ) -> Result<(), ViewError> {
        self.extract_filtered(scene, camera, width, height, false)
    }
    /// Extract only meshes with `Mesh::cast_shadows == true` for core shadow-map passes.
    pub fn extract_casters(
        &mut self,
        scene: &Scene,
        camera: Object,
        width: u32,
        height: u32,
    ) -> Result<(), ViewError> {
        self.extract_filtered(scene, camera, width, height, true)
    }
    pub fn extract_filtered(
        &mut self,
        scene: &Scene,
        camera: Object,
        width: u32,
        height: u32,
        casters_only: bool,
    ) -> Result<(), ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        if width == 0 || height == 0 {
            return Err(ViewError::EmptyViewport);
        }
        let cam = scene
            .get::<Camera>(camera)
            .ok_or(ViewError::MissingCamera)?;
        let world = scene.world_matrix(camera).ok_or(ViewError::MissingCamera)?;
        let projection = cam.projection_matrix(width as f32 / height as f32)?;
        if !world.is_finite() || world.matrix3.determinant() == 0. {
            return Err(ViewError::InvalidCamera);
        }
        let view_affine = world.inverse();
        let view = Mat4::from(view_affine);
        let clip = projection * view;
        if !clip.is_finite() {
            return Err(ViewError::InvalidCamera);
        }
        let perspective = matches!(cam.projection, Projection::Perspective { .. });
        self.scene_id = scene.id.get();
        self.graph_epoch = scene.graph.epoch;
        self.mesh_epoch = scene.components.get::<Mesh>().map_or(0, |m| m.epoch);
        self.clip = clip;
        self.view = view_affine;
        self.projection = projection;
        self.near = cam.near;
        self.far = cam.far;
        self.eye = world.translation.into();
        self.parallel = (!perspective).then(|| Vec3::from(world.matrix3.z_axis).normalize());
        self.groups.clear();
        self.batches.clear();
        self.visible.clear();
        self.clusters.clear();
        self.cluster_boxes.clear();
        self.partial.clear();
        self.cloud_groups.clear();
        self.cloud_batches.clear();
        self.cloud_visible.clear();
        self.stats = ViewStats::default();
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let planes = [w + x, w - x, w + y, w - y, z, w - z];
        if let Some(meshes) = scene.components.get::<Mesh>() {
            if meshes.ids.len() > u32::MAX as usize {
                return Err(ViewError::TooManyInstances);
            }
            self.stats.considered = meshes.ids.len();
            self.stats.refreshed = self.table.sync(scene);
            let found = simd::cull_boxes(&planes, self.table.boxes(), &mut self.mask);
            self.visible.reserve(found);
            let ctx = MeshExtractCtx {
                worlds: &scene.graph.worlds,
                view_affine,
                view3: view_affine.matrix3,
                planes,
                clip_w: w,
                cam_layers: cam.layers,
                cam_near: cam.near,
                budget: 2. * cam.lod_pixels / (height as f32 * projection.y_axis.y),
                perspective,
                casters_only,
            };
            self.classify(&ctx, meshes);
            let mut offset = 0;
            self.tails.clear();
            for b in &mut self.batches {
                let count = b.instances.end;
                let whole = count - b.clustered;
                self.stats.triangles += whole as u64 * (b.geometry.indices().len() / 3) as u64;
                b.instances = offset..offset;
                self.tails.push(offset + whole);
                offset += count;
            }
            self.stats.culled = self.stats.considered - self.visible.len();
            self.instances
                .resize(self.visible.len(), Instance::default());
            self.objects.resize(self.visible.len(), camera);
            self.rows.resize(self.visible.len(), 0);
            if self.partial.is_empty() {
                for &(batch, i) in &self.visible {
                    let end = &mut self.batches[batch].instances.end;
                    let dst = *end as usize;
                    *end += 1;
                    self.objects[dst] = meshes.ids[i];
                    self.rows[dst] = i as u32;
                    self.instances[dst] = self.table.instances[i];
                }
            } else {
                self.place_with_clusters(meshes);
            }
        } else {
            self.table.sync(scene);
            self.objects.clear();
            self.rows.clear();
            self.instances.clear();
        }
        if let Some(clouds) = scene.components.get::<SphereCloud>() {
            if clouds.ids.len() > u32::MAX as usize {
                return Err(ViewError::TooManyInstances);
            }
            let mut last = (usize::MAX, 0usize);
            for (i, (&id, c)) in clouds.ids.iter().zip(&clouds.values).enumerate() {
                self.stats.spheres_considered += c.spheres().len();
                if c.layers & cam.layers == 0 || c.spheres().is_empty() {
                    continue;
                }
                let Some(&model) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !model.is_finite() || model.matrix3.determinant() == 0. {
                    continue;
                }
                if c.bounds().half_size.max_element() > 0.0
                    && !in_frustum(c.bounds().transformed(model), &planes)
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
            let norm_planes = cloud::normalize_planes(&planes);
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
        } else {
            self.cloud_instances.clear();
            self.cloud_objects.clear();
        }
        Ok(())
    }
    /// Exact two-sided triangle and analytical sphere picking in normalized device
    /// coordinates (Y up). The ray is clipped to the camera range and uses the selected LOD.
    pub fn pick(&self, ndc: Vec2) -> Option<Hit> {
        if !ndc.is_finite()
            || ndc.abs().max_element() > 1.
            || (self.objects.is_empty() && self.cloud_objects.is_empty())
        {
            return None;
        }
        let inverse = self.clip.inverse();
        let start = inverse.project_point3(ndc.extend(1.));
        let ray = inverse.project_point3(ndc.extend(0.)) - start;
        let mut best = 1.;
        let mut hit = None;
        for b in &self.batches {
            let vertices = b.geometry.vertices();
            for index in b.instances.clone() {
                let inv = self.instances[index as usize].world().inverse();
                let o = inv.transform_point3(start);
                let d = inv.transform_vector3(ray);
                let bounds = b.geometry.bounds();
                // Slab test before the triangle walk, including axis-parallel rays.
                let p = o - bounds.center;
                if !intersects(p, d, bounds.half_size, best) {
                    continue;
                }
                for (triangle, ids) in b.geometry.indices().as_chunks::<3>().0.iter().enumerate() {
                    let [a, b, c] = ids.map(|i| Vec3::from(vertices[i as usize].position));
                    let (e1, e2) = (b - a, c - a);
                    let h = d.cross(e2);
                    let det = e1.dot(h);
                    if det == 0. {
                        continue;
                    }
                    let s = o - a;
                    let u = s.dot(h) / det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(e1);
                    let v = d.dot(q) / det;
                    if v < 0. || u + v > 1. {
                        continue;
                    }
                    let t = e2.dot(q) / det;
                    if t >= 0. && t < best {
                        best = t;
                        hit = Some(Hit {
                            object: self.objects[index as usize],
                            triangle,
                            position: start + t * ray,
                            barycentric: Vec3::new(1. - u - v, u, v),
                            cloud_sphere: None,
                        })
                    }
                }
            }
        }
        for b in &self.cloud_batches {
            let data = &b.cloud.data;
            let b_center = data.bounds.center;
            let b_rad = data.radius;
            let b_rad2 = b_rad * b_rad;
            for index in b.instances.clone() {
                let inst = self.cloud_instances[index as usize];
                let (o_local, d_local) = inst.inverse_ray(start, ray);
                if b_rad > 0.0 {
                    let inside = (o_local - b_center).length_squared() <= b_rad2;
                    if !inside
                        && cloud::intersect_sphere(o_local, d_local, b_center, b_rad, best)
                            .is_none()
                    {
                        continue;
                    }
                }
                for (idx, s) in data.spheres.iter().enumerate() {
                    let r = s.core_radius();
                    if let Some(t) =
                        cloud::intersect_sphere(o_local, d_local, s.center_vec(), r, best)
                    {
                        best = t;
                        let w_center = inst.transform_point(s.center_vec());
                        let w_radius = r * inst.scale().abs();
                        hit = Some(Hit {
                            object: self.cloud_objects[index as usize],
                            triangle: idx,
                            position: start + t * ray,
                            barycentric: Vec3::X,
                            cloud_sphere: Some((w_center, w_radius)),
                        });
                    }
                }
            }
        }
        hit
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub object: Object,
    pub triangle: usize,
    pub position: Vec3,
    pub barycentric: Vec3,
    /// `Some((world_center, world_radius))` when this hit struck a [`SphereCloud`] primitive.
    pub cloud_sphere: Option<(Vec3, f32)>,
}

/// Camera state shared by mesh classification and LOD selection.
pub struct MeshExtractCtx<'a> {
    /// Slot-indexed world matrices of the scene graph.
    pub worlds: &'a [Affine3A],
    pub view_affine: Affine3A,
    pub view3: Mat3A,
    pub planes: [Vec4; 6],
    pub clip_w: Vec4,
    pub cam_layers: u32,
    pub cam_near: f32,
    pub budget: f32,
    pub perspective: bool,
    pub casters_only: bool,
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
            self.instances[dst] = self.table.instances[i];
        }
        for (b, &tail) in self.batches.iter_mut().zip(&self.tails) {
            b.instances.end = tail;
        }
    }
    /// Cull the clusters of one visible instance unless its box lies entirely in
    /// the frustum, and record the runs in view. Kept out of line: the per-mesh
    /// loop of [`RenderList::classify`] stays small for scenes without clusters.
    #[inline(never)]
    pub fn classify_clusters(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        (clusters, world): (&Clusters, &Affine3A),
        row: usize,
        batch: usize,
    ) {
        let bounds = self.table.bounds(row);
        let (center, half) = (bounds.center.to_array(), bounds.half_size.to_array());
        if simd::box_inside_planes(&ctx.planes, center, half) {
            return;
        }
        let instance = self.visible.len() as u32;
        self.stats.clusters += clusters.len();
        self.stats.clusters_visible += self.cluster_cull.run(&ctx.planes, world, clusters);
        let (draws, triangles) = (&mut self.clusters, &mut self.stats.triangles);
        let (group, boxes, cull) = (
            self.cluster_group as usize,
            &mut self.cluster_boxes,
            &self.cluster_cull,
        );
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
            let center = Vec3::new(cull.cx[cluster], cull.cy[cluster], cull.cz[cluster]);
            let half = Vec3::new(cull.hx[cluster], cull.hy[cluster], cull.hz[cluster]);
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
    /// Filter the rows set in `mask` by layer and caster flag, select their level
    /// of detail and count them into `batches` in order of first appearance.
    /// `visible` receives `(batch, row)` in ascending row order. A clustered mesh
    /// whose box crosses the frustum is culled cluster by cluster into `clusters`,
    /// which name the instance by its index in `visible` until instances are placed.
    pub fn classify(&mut self, ctx: &MeshExtractCtx<'_>, meshes: &Column<Mesh>) {
        let mask = std::mem::take(&mut self.mask);
        let mut last = (usize::MAX, 0usize, false);
        simd::for_each_bit(&mask, |row| {
            let (Some(mesh), Some(id)) = (meshes.values.get(row), meshes.ids.get(row)) else {
                return;
            };
            if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
                return;
            }
            let g = match ctx.worlds.get(id.index()) {
                Some(&model) if mesh.has_lod() && ctx.budget > 0. => {
                    select_mesh_lod(ctx, mesh, model, self.table.bounds(row))
                }
                _ => mesh.geometry(),
            };
            let key = g.key();
            if key != mesh.geometry().key() {
                self.stats.simplified += 1;
            }
            // The memo also remembers whether the geometry has clusters, so a run
            // of one geometry never touches its shared data.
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
            if clustered
                && let Some(clusters) = g.clusters()
                && let Some(world) = ctx.worlds.get(id.index())
            {
                self.classify_clusters(ctx, (clusters, world), row, batch);
            }
            self.batches[batch].instances.end += 1;
            self.visible.push((batch, row));
        });
        self.mask = mask;
    }
}

#[inline]
pub fn select_mesh_lod<'a>(
    ctx: &MeshExtractCtx<'_>,
    mesh: &'a Mesh,
    model: Affine3A,
    bounds: Bounds,
) -> &'a Geometry {
    if mesh.has_lod() && ctx.budget > 0. {
        let scale = stretch(ctx.view3 * model.matrix3);
        let reach = if ctx.perspective {
            let z = (ctx.clip_w.dot(bounds.center.extend(1.))
                - ctx.clip_w.truncate().abs().dot(bounds.half_size))
            .max(ctx.cam_near);
            let r = ctx
                .view_affine
                .transform_point3a(bounds.center.into())
                .length()
                + scale * mesh.radius();
            z * z / r.max(z)
        } else {
            1.
        };
        mesh.select(ctx.budget * reach / scale)
    } else {
        mesh.geometry()
    }
}
/// Conservative box test against six inward-facing clip planes. Same result
/// as the batched [`simd::cull_boxes`] on every CPU.
pub fn in_frustum(b: Bounds, planes: &[Vec4; 6]) -> bool {
    simd::box_in_planes(planes, b.center.to_array(), b.half_size.to_array())
}
/// Slab test of the ray `p + t·d`, `t` in `[0, far]`, against a centered box of half size `h`.
pub fn intersects(p: Vec3, d: Vec3, h: Vec3, mut far: f32) -> bool {
    let mut near = 0_f32;
    for i in 0..3 {
        if d[i] == 0. {
            if p[i].abs() > h[i] {
                return false;
            }
            continue;
        }
        let a = (-h[i] - p[i]) / d[i];
        let b = (h[i] - p[i]) / d[i];
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far {
            return false;
        }
    }
    true
}
/// Upper bound of the largest singular value: sqrt(min(Gershgorin row sum of MᵀM,
/// Frobenius²)). Exact for rotation × axis scale; never above the Frobenius norm.
#[inline]
pub fn stretch(m: Mat3A) -> f32 {
    let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
    let (xx, yy, zz) = (x.length_squared(), y.length_squared(), z.length_squared());
    let (xy, xz, yz) = (x.dot(y).abs(), x.dot(z).abs(), y.dot(z).abs());
    (xx + xy + xz)
        .max(xy + yy + yz)
        .max(xz + yz + zz)
        .min(xx + yy + zz)
        .sqrt()
}
