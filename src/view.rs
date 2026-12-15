//! Backend-neutral, owned snapshots. Nothing in the extracted list borrows the
//! scene. Multiple cameras (or a renderer thread) can keep independent lists.
use crate::{
    cloud::{CloudInstance, SphereCloud},
    clusters::{ClusterCull, Clusters},
    geometry::{Bounds, Geometry, Material, Mesh},
    scene::{Object, Scene},
    simd,
    store::{Column, KeyMap},
    three::InstancedMesh,
};
use glam::{Affine3A, Mat3A, Mat4, Vec3, Vec4};
use std::{collections::HashMap, fmt, ops::Range};

#[path = "view_lod.rs"]
pub mod lod;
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
    /// Asymmetric orthographic bounds matching three.js `OrthographicCamera(left, right, top, bottom, near, far)`.
    OrthographicOffCenter {
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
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
    /// Asymmetric orthographic camera matching three.js `OrthographicCamera(left, right, top, bottom, near, far)`.
    pub fn orthographic_off_center(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            projection: Projection::OrthographicOffCenter {
                left,
                right,
                top,
                bottom,
            },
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
        let matrix = match self.projection {
            Projection::Perspective { fov } if fov > 0. && fov < 180. => {
                let y = 1. / (fov.to_radians() * 0.5).tan();
                Mat4::from_cols(
                    Vec4::X * (y / aspect),
                    Vec4::Y * y,
                    Vec4::new(0., 0., n / (f - n), -1.),
                    Vec4::new(0., 0., n * (f / (f - n)), 0.),
                )
            }
            Projection::Orthographic { height } if height > 0. && height.is_finite() => {
                let y = 2. / height;
                Mat4::from_cols(
                    Vec4::X * (y / aspect),
                    Vec4::Y * y,
                    Vec4::new(0., 0., 1. / (f - n), 0.),
                    Vec4::new(0., 0., f / (f - n), 1.),
                )
            }
            Projection::OrthographicOffCenter {
                left,
                right,
                top,
                bottom,
            } if left.is_finite()
                && right.is_finite()
                && top.is_finite()
                && bottom.is_finite()
                && right != left
                && top != bottom =>
            {
                let inv_w = 1. / (right - left);
                let inv_h = 1. / (top - bottom);
                Mat4::from_cols(
                    Vec4::new(2. * inv_w, 0., 0., 0.),
                    Vec4::new(0., 2. * inv_h, 0., 0.),
                    Vec4::new(0., 0., 1. / (f - n), 0.),
                    Vec4::new(
                        -(right + left) * inv_w,
                        -(top + bottom) * inv_h,
                        f / (f - n),
                        1.,
                    ),
                )
            }
            _ => return Err(ViewError::InvalidCamera),
        };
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
    /// Linear RGB and metalness. Negative W encodes `-SurfaceDetail` for
    /// dielectrics; custom shaders should use `max(base.w, 0.0)` for metalness.
    pub color_metallic: [f32; 4],
    pub emission_roughness: [f32; 4],
}
impl Instance {
    #[inline]
    pub fn new(world: Affine3A, material: Material) -> Self {
        let x = world.matrix3.x_axis;
        let y = world.matrix3.y_axis;
        let z = world.matrix3.z_axis;
        let t = world.translation;
        Self {
            rows: [
                [x.x, y.x, z.x, t.x],
                [x.y, y.y, z.y, t.y],
                [x.z, y.z, z.z, t.z],
            ],
            color_metallic: [
                material.color.x,
                material.color.y,
                material.color.z,
                material.metalness.clamp(0., 1.),
            ],
            emission_roughness: [
                material.emissive.x,
                material.emissive.y,
                material.emissive.z,
                material.roughness.clamp(0.08, 1.),
            ],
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
    /// Visible objects drawing two levels in the current transition band.
    pub fading: usize,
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
    pub instanced_epoch: u64,
    pub clip: Mat4,
    pub view: Affine3A,
    pub projection: Mat4,
    pub near: f32,
    pub far: f32,
    /// Camera screen-space LOD error threshold in pixels (`0.0` = max detail).
    pub lod_pixels: f32,
    pub eye: Vec3,
    pub parallel: Option<Vec3>,
    pub instances: Vec<Instance>,
    /// Mesh column row (and record of the GPU instance buffer) of every instance.
    pub rows: Vec<u32>,
    /// GPU crossfade half-width relative to each LOD threshold (0 = hard cuts).
    /// Leave zero for software rendering or exact single-level extraction.
    pub lod_fade: f32,
    /// Packed GPU draw rows, empty when no mesh is transitioning.
    pub lod_rows: Vec<u32>,
    /// Coverage and polarity in classification order, before batch placement.
    pub lod_tags: Vec<u8>,
    /// Per-worker scratch for large GPU views. No retained geometry references between frames.
    pub lod_chunks: Vec<std::sync::Mutex<lod::LodChunk>>,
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
    /// When `true`, clustered meshes are routed directly to GPU cluster culling
    /// without running CPU `ClusterCull::run` or returning early on wholly-inside boxes.
    pub gpu_clusters: bool,
    /// When `true`, GPU-only extraction skips copying 80-byte [`Instance`] records into
    /// `self.instances`, leaving `self.rows` + `self.table.instances` as the source of truth.
    pub skip_cpu_instances: bool,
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
    /// Configure whether extraction skips copying 80-byte [`Instance`] structs into
    /// `self.instances` (for GPU pipelines reading `self.rows()` + `self.table`).
    #[inline]
    pub fn with_skip_cpu_instances(mut self, skip: bool) -> Self {
        self.skip_cpu_instances = skip;
        self
    }
    /// Return the packed [`Instance`] for draw slot `draw_index`, transparently falling back
    /// to `self.table.instances[self.rows[draw_index]]` when [`Self::skip_cpu_instances`] is set.
    #[inline]
    pub fn instance_at(&self, draw_index: usize) -> Option<&Instance> {
        if !self.instances.is_empty() {
            self.instances.get(draw_index)
        } else {
            let row = *self.rows.get(draw_index)? as usize;
            self.table.instances.get(row)
        }
    }
    /// Retain exactly the draw streams for historical picking and software
    /// rendering, not extraction scratch space. A snapshot has no `rows` and no
    /// `table`, so the GPU renderers draw none of its meshes.
    pub fn snapshot(&self) -> Self {
        let instances = if self.instances.is_empty() && !self.rows.is_empty() {
            let mut out = Vec::with_capacity(self.rows.len());
            for &r in &self.rows {
                out.push(
                    self.table
                        .instances
                        .get(r as usize)
                        .copied()
                        .unwrap_or_default(),
                );
            }
            out
        } else {
            self.instances.clone()
        };
        Self {
            scene_id: self.scene_id,
            graph_epoch: self.graph_epoch,
            mesh_epoch: self.mesh_epoch,
            instanced_epoch: self.instanced_epoch,
            clip: self.clip,
            view: self.view,
            projection: self.projection,
            near: self.near,
            far: self.far,
            lod_pixels: self.lod_pixels,
            eye: self.eye,
            parallel: self.parallel,
            instances,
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
    /// Extract multiple camera views from one clean `Scene` concurrently across scoped threads.
    pub fn extract_many(
        scene: &Scene,
        views: &mut [(&mut RenderList, Object, u32, u32)],
    ) -> Result<(), ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        if views.len() <= 1 {
            if let Some((list, cam, w, h)) = views.first_mut() {
                list.extract(scene, *cam, *w, *h)?;
            }
            return Ok(());
        }
        let mut results: Vec<Result<(), ViewError>> = vec![Ok(()); views.len()];
        std::thread::scope(|scope| {
            for ((list, cam, w, h), out) in views.iter_mut().zip(results.iter_mut()) {
                let (cam, w, h) = (*cam, *w, *h);
                scope.spawn(move || {
                    *out = list.extract(scene, cam, w, h);
                });
            }
        });
        for res in results {
            res?;
        }
        Ok(())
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
        let meshes_col = scene.components.get::<Mesh>();
        let instanced_col = scene
            .components
            .get::<InstancedMesh>()
            .filter(|c| !c.ids.is_empty());
        self.scene_id = scene.id.get();
        self.graph_epoch = scene.graph.epoch;
        self.mesh_epoch = meshes_col.map_or(0, |m| m.epoch);
        self.instanced_epoch = instanced_col.map_or(0, |c| c.epoch);
        self.clip = clip;
        self.view = view_affine;
        self.projection = projection;
        self.near = cam.near;
        self.far = cam.far;
        self.lod_pixels = cam.lod_pixels;
        self.eye = world.translation.into();
        self.parallel = (!perspective).then(|| Vec3::from(world.matrix3.z_axis).normalize());
        self.groups.clear();
        self.batches.clear();
        self.visible.clear();
        self.lod_rows.clear();
        self.lod_tags.clear();
        self.clusters.clear();
        self.cluster_boxes.clear();
        self.partial.clear();
        self.cloud_groups.clear();
        self.cloud_batches.clear();
        self.cloud_visible.clear();
        self.stats = ViewStats::default();
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let planes = [w + x, w - x, w + y, w - y, z, w - z];
        if meshes_col.is_some() || instanced_col.is_some() {
            let considered = meshes_col.map_or(0, |m| m.ids.len())
                + instanced_col.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum());
            if considered > u32::MAX as usize {
                return Err(ViewError::TooManyInstances);
            }
            self.stats.considered = considered;
            self.stats.refreshed = self.table.sync(scene);
            let found = simd::cull_boxes(&planes, self.table.boxes(), &mut self.mask);
            let fading = self.table.any_lod && self.fade_width() > 0. && !casters_only;
            if fading && found > u32::MAX as usize / 2 {
                return Err(ViewError::TooManyInstances);
            }
            self.visible.reserve(if fading { found * 2 } else { found });
            if fading {
                self.lod_tags.reserve(found * 2);
            }
            let budget = 2. * cam.lod_pixels / (height as f32 * projection.y_axis.y);
            let ctx = MeshExtractCtx {
                worlds: &scene.graph.worlds,
                view_affine,
                view3: view_affine.matrix3,
                planes,
                clip_w: w,
                cam_layers: cam.layers,
                cam_near: cam.near,
                budget,
                inv_budget: if budget > 0. { 1. / budget } else { 0. },
                perspective,
                casters_only,
            };
            if self.table.instanced_meta.is_empty() {
                if let Some(meshes) = meshes_col {
                    if self.gpu_clusters
                        && self.table.any_lod
                        && found >= lod::PARALLEL_VISIBLE
                        && crate::workers::cpu_count() > 1
                    {
                        self.classify_gpu_parallel(&ctx, meshes, found);
                    } else {
                        self.classify(&ctx, meshes);
                    }
                }
            } else {
                self.classify_with_instanced(&ctx, meshes_col, instanced_col);
            }
            let mut offset = 0;
            self.tails.clear();
            if self.partial.is_empty() {
                for b in &mut self.batches {
                    let count = b.instances.end;
                    self.stats.triangles += count as u64 * (b.geometry.indices().len() / 3) as u64;
                    b.instances = offset..offset;
                    offset += count;
                }
            } else {
                self.tails.reserve(self.batches.len());
                for b in &mut self.batches {
                    let count = b.instances.end;
                    let whole = count - b.clustered;
                    self.stats.triangles += whole as u64 * (b.geometry.indices().len() / 3) as u64;
                    b.instances = offset..offset;
                    self.tails.push(offset + whole);
                    offset += count;
                }
            }
            self.stats.culled = self.stats.considered - (self.visible.len() - self.stats.fading);
            if self.skip_cpu_instances {
                self.instances.clear();
            } else {
                self.instances
                    .resize(self.visible.len(), Instance::default());
            }
            self.objects.resize(self.visible.len(), camera);
            self.rows.resize(self.visible.len(), 0);
            if self.stats.fading > 0 {
                self.lod_rows.resize(self.visible.len(), 0);
                self.lod_tags.resize(self.visible.len(), 0);
                if self.gpu_clusters
                    && self.skip_cpu_instances
                    && self.table.instanced_meta.is_empty()
                    && let Some(meshes) = meshes_col
                {
                    self.place_gpu_fades(meshes);
                } else {
                    self.place_with_clusters_instanced(meshes_col, camera);
                }
            } else if self.partial.is_empty() {
                if self.table.instanced_meta.is_empty() {
                    if let Some(meshes) = meshes_col {
                        if self.skip_cpu_instances {
                            for &(batch, i) in &self.visible {
                                let end = &mut self.batches[batch].instances.end;
                                let dst = *end as usize;
                                *end += 1;
                                self.objects[dst] = meshes.ids[i];
                                self.rows[dst] = i as u32;
                            }
                        } else {
                            for &(batch, i) in &self.visible {
                                let end = &mut self.batches[batch].instances.end;
                                let dst = *end as usize;
                                *end += 1;
                                self.objects[dst] = meshes.ids[i];
                                self.rows[dst] = i as u32;
                                self.instances[dst] = self.table.instances[i];
                            }
                        }
                    }
                } else {
                    self.place_whole_with_instanced(meshes_col, camera);
                }
            } else if self.table.instanced_meta.is_empty() {
                if let Some(meshes) = meshes_col {
                    self.place_with_clusters(meshes);
                }
            } else {
                self.place_with_clusters_instanced(meshes_col, camera);
            }
        } else {
            self.table.sync(scene);
            self.objects.clear();
            self.rows.clear();
            self.instances.clear();
        }
        self.extract_clouds(scene, camera, cam.layers, &planes)
    }
}

#[path = "view_extract.rs"]
pub mod extract;

#[path = "view_pick.rs"]
pub mod pick;
pub use pick::{Hit, intersects};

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
    pub inv_budget: f32,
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
    pub fn classify_clusters(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        (clusters, world): (&Clusters, &Affine3A),
        row: usize,
        batch: usize,
    ) {
        let bounds = self.table.bounds(row);
        let (center, half) = (bounds.center.to_array(), bounds.half_size.to_array());
        if self.cluster_group == 0 && simd::box_inside_planes(&ctx.planes, center, half) {
            return;
        }
        let instance = self.visible.len() as u32;
        self.stats.clusters += clusters.len();
        let mesh_bounds = self.batches[batch].geometry.bounds();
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
    /// Filter the rows set in `mask` by layer and caster flag, select their level
    /// of detail and count them into `batches` in order of first appearance.
    /// `visible` receives `(batch, row)` in ascending row order. A clustered mesh
    /// whose box crosses the frustum is culled cluster by cluster into `clusters`,
    /// which name the instance by its index in `visible` until instances are placed.
    pub fn classify(&mut self, ctx: &MeshExtractCtx<'_>, meshes: &Column<Mesh>) {
        let mask = std::mem::take(&mut self.mask);
        if !self.table.any_clustered && (!self.table.any_lod || ctx.budget <= 0.) {
            let mut last = (usize::MAX, 0usize);
            simd::for_each_bit(&mask, |row| {
                let Some(mesh) = meshes.values.get(row) else {
                    return;
                };
                if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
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
            return;
        }
        let mut last = (usize::MAX, 0usize, false);
        simd::for_each_bit(&mask, |row| {
            let (Some(mesh), Some(id)) = (meshes.values.get(row), meshes.ids.get(row)) else {
                return;
            };
            if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
                return;
            }
            self.classify_mesh(
                ctx,
                mesh,
                ctx.worlds.get(id.index()).copied(),
                row,
                &mut last,
            );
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
    let Some(levels) = &mesh.levels else {
        return mesh.geometry();
    };
    if ctx.budget <= 0. {
        return mesh.geometry();
    }
    let scale = stretch(ctx.view3 * model.matrix3);
    if ctx.perspective {
        let view_center = Vec3::from(ctx.view_affine.transform_point3a(bounds.center.into()));
        let view_sphere = simd::BoundingSphere::new(view_center, scale * mesh.radius());
        let err_scale = scale * ctx.inv_budget;
        for level in levels.iter().rev() {
            if !simd::lod_splits_perspective(
                view_sphere,
                Vec3::ZERO,
                level.error * err_scale,
                ctx.cam_near,
            ) {
                return &level.geometry;
            }
        }
        mesh.geometry()
    } else {
        mesh.select(ctx.budget / scale)
    }
}
/// Conservative box test against six inward-facing clip planes. Same result
/// as the batched [`simd::cull_boxes`] on every CPU.
pub fn in_frustum(b: Bounds, planes: &[Vec4; 6]) -> bool {
    simd::box_in_planes(planes, b.center.to_array(), b.half_size.to_array())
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
