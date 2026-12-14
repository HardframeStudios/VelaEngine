//! Backend-neutral, owned snapshots. Nothing in the extracted list borrows the
//! scene. Multiple cameras (or a renderer thread) can keep independent lists.
use crate::{
    cloud::{self, CloudInstance, SphereCloud},
    geometry::{Bounds, Geometry, Material, Mesh},
    scene::{Object, Scene},
};
use glam::{Affine3A, Mat3A, Mat4, Vec2, Vec3, Vec4};
use std::{collections::HashMap, fmt, ops::Range, thread};

#[derive(Clone, Copy, Debug)]
pub enum Projection {
    Perspective { fov_y: f32 },
    Orthographic { height: f32 },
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
        Self::perspective(55_f32.to_radians(), 0.05, 1000.)
    }
}
impl Camera {
    pub fn perspective(fov_y: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::Perspective { fov_y },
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
            Projection::Perspective { fov_y } if fov_y > 0. && fov_y < std::f32::consts::PI => (
                1. / (fov_y * 0.5).tan(),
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
                .extend(material.metallic.clamp(0., 1.))
                .to_array(),
            emission_roughness: material
                .emission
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
}

/// `instances` and `objects` are parallel and grouped by `batches`.
/// `cloud_instances` and `cloud_objects` are parallel and grouped by `cloud_batches`.
/// `groups`, `visible`, `cloud_groups`, and `cloud_visible` are extraction scratch space.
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
    pub objects: Vec<Object>,
    pub batches: Vec<Batch>,
    pub cloud_batches: Vec<CloudBatch>,
    pub cloud_instances: Vec<CloudInstance>,
    pub cloud_objects: Vec<Object>,
    /// Geometry key to batch index.
    pub groups: HashMap<usize, usize>,
    /// (batch, mesh column row) of every accepted mesh.
    pub visible: Vec<(usize, usize)>,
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
    /// Retain exactly the draw streams for historical picking, not extraction scratch space.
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
            let budget = 2. * cam.lod_pixels / (height as f32 * projection.y_axis.y);
            self.stats.considered = meshes.ids.len();
            let ctx = MeshExtractCtx {
                worlds: &scene.graph.worlds,
                inherited: &scene.graph.inherited,
                view_affine,
                view3: view_affine.matrix3,
                planes,
                clip_w: w,
                cam_layers: cam.layers,
                cam_near: cam.near,
                budget,
                perspective,
                casters_only,
                disordered: meshes.disordered,
            };
            let workers = if meshes.ids.len() >= 32_768 {
                thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(8)
            } else {
                1
            };
            if workers <= 1 {
                classify_mesh_serial(
                    &ctx,
                    &meshes.ids,
                    &meshes.values,
                    &mut self.groups,
                    &mut self.batches,
                    &mut self.visible,
                    &mut self.stats.simplified,
                );
            } else {
                let chunk_len = meshes.ids.len().div_ceil(workers);
                let mut chunks: Vec<MeshChunkResult> = thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for wi in 0..workers {
                        let start = wi * chunk_len;
                        if start >= meshes.ids.len() {
                            break;
                        }
                        let end = (start + chunk_len).min(meshes.ids.len());
                        let ids = &meshes.ids[start..end];
                        let vals = &meshes.values[start..end];
                        let ctx_ref = &ctx;
                        handles.push(
                            scope.spawn(move || classify_mesh_chunk(ctx_ref, ids, vals, start)),
                        );
                    }
                    handles.into_iter().filter_map(|h| h.join().ok()).collect()
                });
                let total_vis: usize = chunks.iter().map(|c| c.visible.len()).sum();
                self.visible.reserve(total_vis);
                for chunk in &mut chunks {
                    self.stats.simplified += chunk.simplified;
                    let mut remap = Vec::with_capacity(chunk.batches.len());
                    for b in &chunk.batches {
                        let key = b.geometry.key();
                        let global = *self.groups.entry(key).or_insert_with(|| {
                            self.batches.push(Batch {
                                geometry: b.geometry.clone(),
                                instances: 0..0,
                            });
                            self.batches.len() - 1
                        });
                        self.batches[global].instances.end += b.instances.end;
                        remap.push(global);
                    }
                    for &(local_b, row) in &chunk.visible {
                        self.visible.push((remap[local_b], row));
                    }
                }
            }
            let mut offset = 0;
            for b in &mut self.batches {
                self.stats.triangles +=
                    b.instances.end as u64 * (b.geometry.indices().len() / 3) as u64;
                let count = b.instances.end;
                b.instances = offset..offset;
                offset += count;
            }
            self.stats.culled = self.stats.considered - self.visible.len();
            self.instances
                .resize(self.visible.len(), Instance::default());
            self.objects.resize(self.visible.len(), camera);
            let worlds = &scene.graph.worlds;
            for &(batch, i) in &self.visible {
                let end = &mut self.batches[batch].instances.end;
                let id = meshes.ids[i];
                let dst = *end as usize;
                *end += 1;
                self.objects[dst] = id;
                if let Some(&world) = worlds.get(id.index()) {
                    self.instances[dst] = Instance::new(world, meshes.values[i].material);
                }
            }
        } else {
            self.objects.clear();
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

/// Shared immutable context for single- and multi-threaded mesh frustum/LOD classification.
pub struct MeshExtractCtx<'a> {
    pub worlds: &'a [Affine3A],
    pub inherited: &'a [u8],
    pub view_affine: Affine3A,
    pub view3: Mat3A,
    pub planes: [Vec4; 6],
    pub clip_w: Vec4,
    pub cam_layers: u32,
    pub cam_near: f32,
    pub budget: f32,
    pub perspective: bool,
    pub casters_only: bool,
    pub disordered: bool,
}

/// Per-chunk classification result merged deterministically in slice order.
#[derive(Default)]
pub struct MeshChunkResult {
    pub batches: Vec<Batch>,
    pub visible: Vec<(usize, usize)>,
    pub simplified: usize,
}

/// Non-faulting software cache prefetch for disordered world-transform gathers.
#[inline]
pub fn prefetch_world(worlds: &[Affine3A], slot: usize) {
    if let Some(target) = worlds.get(slot) {
        let ptr = core::ptr::from_ref(target).cast::<u8>();
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `_mm_prefetch` is a non-faulting read hint on a valid reference into `worlds`.
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `prfm pldl1keep` is a non-faulting read-only cache hint with no flag or stack effects.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(nostack, preserves_flags, readonly),
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = ptr;
    }
}

pub fn classify_mesh_chunk(
    ctx: &MeshExtractCtx<'_>,
    ids: &[Object],
    meshes: &[Mesh],
    base_row: usize,
) -> MeshChunkResult {
    let mut out = MeshChunkResult::default();
    let mut groups: HashMap<usize, usize> = HashMap::new();
    let mut last = (usize::MAX, 0usize);
    for (local_i, (&id, mesh)) in ids.iter().zip(meshes).enumerate() {
        if ctx.disordered
            && let Some(&next_id) = ids.get(local_i + 16)
        {
            prefetch_world(ctx.worlds, next_id.index());
        }
        if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
            continue;
        }
        let slot = id.index();
        if ctx.inherited.get(slot).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&model) = ctx.worlds.get(slot) else {
            continue;
        };
        let bounds = mesh.bounds().transformed(model);
        if !in_frustum(bounds, &ctx.planes)
            || !model.is_finite()
            || model.matrix3.determinant() == 0.
        {
            continue;
        }
        let g = select_mesh_lod(ctx, mesh, model, bounds);
        if g.key() != mesh.geometry().key() {
            out.simplified += 1;
        }
        let batch = if last.0 == g.key() {
            last.1
        } else {
            let b = *groups.entry(g.key()).or_insert_with(|| {
                out.batches.push(Batch {
                    geometry: g.clone(),
                    instances: 0..0,
                });
                out.batches.len() - 1
            });
            last = (g.key(), b);
            b
        };
        out.batches[batch].instances.end += 1;
        out.visible.push((batch, base_row + local_i));
    }
    out
}

pub fn classify_mesh_serial(
    ctx: &MeshExtractCtx<'_>,
    ids: &[Object],
    meshes: &[Mesh],
    groups: &mut HashMap<usize, usize>,
    batches: &mut Vec<Batch>,
    visible: &mut Vec<(usize, usize)>,
    simplified: &mut usize,
) {
    let mut last = (usize::MAX, 0usize);
    for (i, (&id, mesh)) in ids.iter().zip(meshes).enumerate() {
        if ctx.disordered
            && let Some(&next_id) = ids.get(i + 16)
        {
            prefetch_world(ctx.worlds, next_id.index());
        }
        if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
            continue;
        }
        let slot = id.index();
        if ctx.inherited.get(slot).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&model) = ctx.worlds.get(slot) else {
            continue;
        };
        let bounds = mesh.bounds().transformed(model);
        if !in_frustum(bounds, &ctx.planes)
            || !model.is_finite()
            || model.matrix3.determinant() == 0.
        {
            continue;
        }
        let g = select_mesh_lod(ctx, mesh, model, bounds);
        if g.key() != mesh.geometry().key() {
            *simplified += 1;
        }
        let batch = if last.0 == g.key() {
            last.1
        } else {
            let b = *groups.entry(g.key()).or_insert_with(|| {
                batches.push(Batch {
                    geometry: g.clone(),
                    instances: 0..0,
                });
                batches.len() - 1
            });
            last = (g.key(), b);
            b
        };
        batches[batch].instances.end += 1;
        visible.push((batch, i));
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
/// Conservative box test against six inward-facing clip planes.
pub fn in_frustum(b: Bounds, planes: &[Vec4; 6]) -> bool {
    planes
        .iter()
        .all(|p| p.dot(b.center.extend(1.)) + p.truncate().abs().dot(b.half_size) >= 0.)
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
