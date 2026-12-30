//! Backend-neutral, owned snapshots. Nothing in the extracted list borrows the
//! scene. Multiple cameras (or a renderer thread) can keep independent lists.
#[cfg(feature = "clouds")]
use crate::cloud::{CloudInstance, SphereCloud};
#[cfg(feature = "virtual-geometry")]
use crate::clusters::ClusterCull;
use crate::{
    geometry::{Bounds, Geometry, Material, Mesh},
    scene::{Object, Scene},
    simd,
    store::{Column, KeyMap},
    three::InstancedMesh,
};
use glam::{Affine3A, Mat3A, Mat4, Vec3, Vec4};
#[cfg(feature = "clouds")]
use std::collections::HashMap;
use std::{fmt, ops::Range};

/// Default depth bias of the single shadow map of `gpu::Renderer` and `software::ShadowMap`. Under a
/// light with perspective it stands for half a texel of the map at any distance.
pub const SHADOW_BIAS: f32 = 0.0008;

#[path = "view_kinds.rs"]
pub mod kinds;
#[path = "view_lod.rs"]
pub mod lod;
#[cfg(feature = "advanced-lighting")]
#[path = "view_mapped.rs"]
pub mod mapped;
#[path = "view_rows.rs"]
pub mod rows;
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
            && (n > 0. || (n == 0. && !matches!(self.projection, Projection::Perspective { .. })))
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
    /// Emission, then the roughness with flags of the lighting: read [`Self::roughness`].
    pub emission_roughness: [f32; 4],
}
impl Instance {
    #[inline]
    pub fn new(world: Affine3A, material: Material) -> Self {
        Self {
            rows: Self::world_rows(world),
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
                // Keep > 0 so the negative sign bit can carry the no-contact-shadow flag.
                material.roughness.clamp(0.005, 1.),
            ],
        }
    }
    #[inline]
    pub fn world_rows(world: Affine3A) -> [[f32; 4]; 3] {
        let x = world.matrix3.x_axis;
        let y = world.matrix3.y_axis;
        let z = world.matrix3.z_axis;
        let t = world.translation;
        [
            [x.x, y.x, z.x, t.x],
            [x.y, y.y, z.y, t.y],
            [x.z, y.z, z.z, t.z],
        ]
    }
    pub fn world(&self) -> Affine3A {
        Self::world_from_rows(self.rows)
    }
    pub fn world_from_rows([a, b, c]: [[f32; 4]; 3]) -> Affine3A {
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
#[cfg(feature = "clouds")]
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
    /// Indexed triangles plus CPU-visible cluster ranges or GPU candidates
    /// before device culling. This is not a GPU readback.
    pub triangles: u64,
    pub spheres_considered: usize,
    /// Spheres in visible [`SphereCloud`] instances, or CPU frustum-tested spheres when
    /// [`RenderList::count_visible_spheres`] is enabled.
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
    /// Depth in metres that a bias given as a share of the depth is meant for, if this view was
    /// made deeper than that. See [`RenderList::bias_scale`].
    pub bias_depth: Option<f32>,
    /// Layers this view was extracted for: those of its camera, or the shadow layers of a light.
    pub layers: u32,
    pub instances: Vec<Instance>,
    /// Mesh column row (and record of the GPU instance buffer) of every instance.
    pub rows: Vec<u32>,
    /// GPU crossfade half-width relative to each LOD threshold (0 = hard cuts).
    /// Leave zero for software rendering or exact single-level extraction.
    pub lod_fade: f32,
    /// Fade selected layers out before a streaming boundary, independently of LOD error.
    #[cfg(feature = "mesh-fade")]
    pub mesh_fade: Option<lod::MeshFade>,
    /// Packed GPU draw rows, empty when no mesh is transitioning.
    pub lod_rows: Vec<u32>,
    /// Coverage and polarity in classification order, before batch placement.
    pub lod_tags: Vec<u8>,
    /// Batch (plus one) of every geometry slot of `table.kinds` drawn so far this extraction.
    pub slot_batches: Vec<Option<std::num::NonZeroU32>>,
    /// Most threads a large GPU-culled view classifies on. `None` uses up to eight.
    pub classify_workers: Option<std::num::NonZeroUsize>,
    /// Per-worker scratch of [`RenderList::classify_parallel`]; holds no geometry between frames.
    pub kind_chunks: Vec<std::sync::Mutex<kinds::KindChunk>>,
    pub objects: Vec<Object>,
    /// Layers of the instances of a copy without a `table`, a [`RenderList::snapshot`] or
    /// [`RenderList::copy_pick_from`]: one for each, or a single one that all have. Ask
    /// [`RenderList::layers_at`].
    pub instance_layers: Vec<u32>,
    pub batches: Vec<Batch>,
    /// What the last frame left out because the GPU has no room for it.
    #[cfg(feature = "gpu")]
    pub refused: Vec<crate::gpu::Refused>,
    #[cfg(feature = "clouds")]
    pub cloud_batches: Vec<CloudBatch>,
    #[cfg(feature = "clouds")]
    pub cloud_instances: Vec<CloudInstance>,
    #[cfg(feature = "clouds")]
    pub cloud_objects: Vec<Object>,
    /// Layers of every cloud instance.
    #[cfg(feature = "clouds")]
    pub cloud_layers: Vec<u32>,
    /// Geometry key to batch index.
    pub groups: KeyMap<usize>,
    /// Batch of every mesh kind while casters are extracted. See
    /// [`RenderList::extract_casters_from_table`].
    pub kind_batches: Vec<u32>,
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
    #[cfg(feature = "virtual-geometry")]
    pub cluster_cull: ClusterCull,
    /// When `true`, clustered meshes are routed directly to GPU cluster culling
    /// without running CPU `ClusterCull::run` or returning early on wholly-inside boxes.
    pub gpu_clusters: bool,
    /// When `true`, GPU-only extraction skips copying 80-byte [`Instance`] records into
    /// `self.instances`, leaving `self.rows` + `self.table.instances` as the source of truth.
    pub skip_cpu_instances: bool,
    /// When `true`, [`ViewStats::spheres_visible`] tests every sphere of visible clouds against
    /// the frustum on the CPU; otherwise it sums the spheres of visible cloud instances.
    pub count_visible_spheres: bool,
    /// SphereCloud key to cloud batch index.
    #[cfg(feature = "clouds")]
    pub cloud_groups: HashMap<usize, usize>,
    /// (cloud_batch, cloud column row) of every accepted cloud instance.
    #[cfg(feature = "clouds")]
    pub cloud_visible: Vec<(usize, usize)>,
    /// Which clouds the list may hold.
    #[cfg(feature = "clouds")]
    pub cloud_rows: rows::CloudRows,
    pub stats: ViewStats,
    /// CPU extraction time in milliseconds for the most recent `extract_filtered` call.
    pub extract_ms: f64,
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
    /// Configure whether extraction frustum-tests every sphere on the CPU for
    /// [`ViewStats::spheres_visible`] instead of summing spheres of visible cloud instances.
    #[inline]
    pub fn with_count_visible_spheres(mut self, count: bool) -> Self {
        self.count_visible_spheres = count;
        self
    }
    /// Return the packed [`Instance`] for draw slot `draw_index`, transparently falling back
    /// to `self.table.instances[self.rows[draw_index]]` when [`Self::skip_cpu_instances`] is set.
    #[inline]
    pub fn instance_at(&self, draw_index: usize) -> Option<&Instance> {
        if !self.instances.is_empty() {
            self.instances.get(draw_index)
        } else {
            let row = (*self.rows.get(draw_index)? & lod::ROW_MASK) as usize;
            self.table.instances.get(row)
        }
    }
    /// Whether the rows index this list's own table as it was at the extraction. Those of a
    /// caster list may index the table of another one.
    pub fn has_own_table(&self) -> bool {
        self.table.scene_id == self.scene_id
            && self.table.graph_epoch == self.graph_epoch
            && self.table.mesh_epoch == self.mesh_epoch
            && self.table.instanced_epoch == self.instanced_epoch
    }
    /// Layers of the mesh that an instance belongs to, or `None` if the list does not know.
    pub fn layers_at(&self, draw_index: usize) -> Option<u32> {
        self.layers_by_index()(draw_index)
    }
    /// [`Self::layers_at`] for many instances: where to look is decided once.
    pub fn layers_by_index(&self) -> impl Fn(usize) -> Option<u32> {
        let own = self.instance_layers.is_empty() && self.has_own_table();
        let rows = if own { &self.rows[..] } else { &[] };
        move |index| match self.instance_layers[..] {
            [] => {
                let &row = rows.get(index)?;
                Some(self.table.kind_of((row & lod::ROW_MASK) as usize).layers)
            }
            [all] => Some(all),
            ref each => each.get(index).copied(),
        }
    }
    /// Write what [`Self::instance_layers`] of a copy of this list has to be.
    pub fn copy_layers(&self, to: &mut Vec<u32>) {
        to.clear();
        to.extend_from_slice(&self.instance_layers);
        if !to.is_empty() || !self.has_own_table() {
            return;
        }
        if let Some(all) = self.table.shared_layers() {
            to.push(all);
        } else {
            let layers = |&row: &u32| self.table.kind_of((row & lod::ROW_MASK) as usize).layers;
            to.extend(self.rows.iter().map(layers));
        }
    }
    /// Retain exactly the draw streams for historical picking and software
    /// rendering, not extraction scratch space. A snapshot has no `rows` and no
    /// `table`, so the GPU renderers draw none of its meshes.
    pub fn snapshot(&self) -> Self {
        let mut instance_layers = Vec::new();
        self.copy_layers(&mut instance_layers);
        let instances = if self.instances.is_empty() && !self.rows.is_empty() {
            let mut out = Vec::with_capacity(self.rows.len());
            for &r in &self.rows {
                out.push(
                    self.table
                        .instances
                        .get((r & lod::ROW_MASK) as usize)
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
            bias_depth: self.bias_depth,
            layers: self.layers,
            instances,
            objects: self.objects.clone(),
            instance_layers,
            batches: self.batches.clone(),
            clusters: self.clusters.clone(),
            #[cfg(feature = "clouds")]
            cloud_batches: self.cloud_batches.clone(),
            #[cfg(feature = "clouds")]
            cloud_instances: self.cloud_instances.clone(),
            #[cfg(feature = "clouds")]
            cloud_objects: self.cloud_objects.clone(),
            #[cfg(feature = "clouds")]
            cloud_layers: self.cloud_layers.clone(),
            stats: self.stats,
            extract_ms: self.extract_ms,
            ..Self::default()
        }
    }
    /// Factor for a shadow bias given as a share of the depth of this light view. It keeps the
    /// distance that the bias stands for when the view was made deeper to reach a receiver.
    pub fn bias_scale(&self) -> f32 {
        self.bias_depth.map_or(1., |d| d / (self.far - self.near))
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
    #[cfg(feature = "clouds")]
    pub fn cloud_batches(&self) -> &[CloudBatch] {
        &self.cloud_batches
    }
    #[cfg(feature = "clouds")]
    pub fn cloud_instances(&self) -> &[CloudInstance] {
        &self.cloud_instances
    }
    #[cfg(feature = "clouds")]
    pub fn cloud_objects(&self) -> &[Object] {
        &self.cloud_objects
    }
    pub fn cloud_count(&self) -> usize {
        #[cfg(feature = "clouds")]
        {
            self.cloud_objects.len()
        }
        #[cfg(not(feature = "clouds"))]
        {
            0
        }
    }
    pub fn has_clouds(&self) -> bool {
        #[cfg(feature = "clouds")]
        {
            !self.cloud_batches.is_empty()
        }
        #[cfg(not(feature = "clouds"))]
        {
            false
        }
    }
    pub fn stats(&self) -> ViewStats {
        self.stats
    }
    pub fn view_projection(&self) -> Mat4 {
        self.clip
    }
    /// Six inward-facing reverse-Z frustum planes for this frame's `clip` matrix.
    pub fn frustum_planes(&self) -> [Vec4; 6] {
        frustum_planes(self.clip)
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
    /// Extract multiple camera views from one clean `Scene` using persistent workers for large scenes.
    pub fn extract_many(
        scene: &Scene,
        views: &mut [(&mut RenderList, Object, u32, u32)],
    ) -> Result<(), ViewError> {
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        if views.len() <= 1 || scene.len() < 4096 {
            return views
                .iter_mut()
                .try_for_each(|(list, cam, w, h)| list.extract(scene, *cam, *w, *h));
        }
        let jobs: Vec<_> = views.iter_mut().map(std::sync::Mutex::new).collect();
        crate::workers::parallel_map(jobs.len(), jobs.len(), |index| {
            let mut job = jobs[index]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (list, cam, w, h) = &mut **job;
            list.extract(scene, *cam, *w, *h)
        })
        .into_iter()
        .collect()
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
        let world = scene.world_matrix(camera).ok_or(ViewError::MissingCamera)?;
        self.extract_filtered_with_world(scene, camera, world, [width, height], casters_only)
    }

    pub fn extract_filtered_with_world(
        &mut self,
        scene: &Scene,
        camera: Object,
        world: Affine3A,
        extent: [u32; 2],
        casters_only: bool,
    ) -> Result<(), ViewError> {
        let [width, height] = extent;
        let extract_start = vela_time::Instant::now();
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        if width == 0 || height == 0 {
            return Err(ViewError::EmptyViewport);
        }
        let cam = scene
            .get::<Camera>(camera)
            .ok_or(ViewError::MissingCamera)?;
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
        self.bias_depth = None;
        self.layers = cam.layers;
        self.groups.clear();
        self.batches.clear();
        self.visible.clear();
        self.lod_rows.clear();
        self.lod_tags.clear();
        self.clusters.clear();
        self.cluster_boxes.clear();
        self.partial.clear();
        self.instance_layers.clear();
        #[cfg(feature = "clouds")]
        {
            self.cloud_groups.clear();
            self.cloud_batches.clear();
            self.cloud_visible.clear();
        }
        self.stats = ViewStats::default();
        let w = clip.row(3);
        let planes = frustum_planes(clip);
        if meshes_col.is_some() || instanced_col.is_some() {
            let considered = meshes_col.map_or(0, |m| m.ids.len())
                + instanced_col.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum());
            if considered > u32::MAX as usize {
                return Err(ViewError::TooManyInstances);
            }
            self.stats.refreshed = self.table.sync(scene);
            #[cfg(feature = "advanced-lighting")]
            self.table.note_whole(meshes_col, instanced_col);
            self.stats.considered = self.table.len();
            let found = simd::cull_boxes(&planes, self.table.boxes(), &mut self.mask);
            let fading = self.table.any_lod && self.fade_width() > 0. && !casters_only;
            #[cfg(feature = "mesh-fade")]
            let mesh_fade = self.mesh_fade.filter(|f| !casters_only && f.valid());
            if fading && found > u32::MAX as usize / 2 {
                return Err(ViewError::TooManyInstances);
            }
            self.visible.reserve(if fading { found * 2 } else { found });
            if fading {
                self.lod_tags.reserve(found * 2);
            }
            #[cfg(feature = "mesh-fade")]
            if !fading && mesh_fade.is_some() && self.fade_width() > 0. {
                self.lod_tags.reserve(found);
            }
            let proj_px = height as f32 * projection.y_axis.y.abs();
            let screen_px_per_unit = if proj_px.is_finite() && proj_px > 0.0 {
                0.5 * proj_px
            } else {
                0.0
            };
            let budget = 2. * cam.lod_pixels / (height as f32 * projection.y_axis.y);
            let view3 = view_affine.matrix3;
            let (x, y, z) = (view3.x_axis, view3.y_axis, view3.z_axis);
            let rigid = [x.dot(x) - 1., y.dot(y) - 1., z.dot(z) - 1.]
                .into_iter()
                .chain([x.dot(y), x.dot(z), y.dot(z)])
                .all(|skew| skew.abs() <= 1e-5);
            let ctx = MeshExtractCtx {
                #[cfg(feature = "mesh-fade")]
                mesh_fade,
                view_affine,
                view3,
                rigid,
                planes,
                clip_w: w,
                cam_layers: cam.layers,
                cam_near: cam.near,
                budget,
                inv_budget: if budget > 0. { 1. / budget } else { 0. },
                screen_px_per_unit,
                perspective,
                casters_only,
            };
            self.classify(&ctx, found);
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
                    // CPU cluster runs already added their surviving index ranges.
                    let candidates = if self.gpu_clusters { count } else { whole };
                    self.stats.triangles +=
                        u64::from(candidates) * (b.geometry.indices().len() / 3) as u64;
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
            if !self.lod_tags.is_empty() {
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
        #[cfg(feature = "clouds")]
        let res = self.extract_clouds(scene, camera, cam.layers, &planes);
        #[cfg(not(feature = "clouds"))]
        let res = Ok(());
        self.extract_ms = extract_start.elapsed().as_secs_f64() * 1000.0;
        res
    }
}

#[path = "view_extract.rs"]
pub mod extract;

#[path = "view_pick.rs"]
pub mod pick;
pub use pick::{Hit, intersects};

/// Camera state shared by mesh classification and LOD selection.
pub struct MeshExtractCtx {
    #[cfg(feature = "mesh-fade")]
    pub mesh_fade: Option<lod::MeshFade>,
    pub view_affine: Affine3A,
    pub view3: Mat3A,
    /// The view neither scales nor shears: world and view lengths agree.
    pub rigid: bool,
    pub planes: [Vec4; 6],
    pub clip_w: Vec4,
    pub cam_layers: u32,
    pub cam_near: f32,
    pub budget: f32,
    pub inv_budget: f32,
    pub screen_px_per_unit: f32,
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

/// Conservative box test against six inward-facing clip planes. Same result
/// as the batched [`simd::cull_boxes`] on every CPU.
/// Extract six inward-facing reverse-Z frustum planes `[left, right, bottom, top, far, near]`
/// from a clip (view-projection) matrix (`x, y in [-w, w]`, `z in [0, w]`).
/// Unnormalized planes are exact for AABB tests via [`in_frustum`] and [`simd::cull_boxes`].
#[inline]
pub fn frustum_planes(clip: Mat4) -> [Vec4; 6] {
    let [x, y, z, w] = crate::simd::mat4_rows(clip);
    [w + x, w - x, w + y, w - y, z, w - z]
}

/// Extract six unit-normal inward-facing reverse-Z frustum planes from `clip`,
/// suitable for bounding-sphere tests such as [`simd::cull_spheres`].
#[inline]
pub fn normalized_frustum_planes(clip: Mat4) -> [Vec4; 6] {
    frustum_planes(clip).map(|p| {
        let len = p.truncate().length();
        if len > 1e-6 { p / len } else { p }
    })
}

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
