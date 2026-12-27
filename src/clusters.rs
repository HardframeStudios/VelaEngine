//! Clusters: a geometry cut into small runs of neighbouring triangles, each with
//! its own box, bounding sphere, normal cone, and local vertex/triangle index table
//! for GPU-driven culling and virtual-cluster indexed compaction.
use crate::{
    geometry::{Bounds, Data, Geometry, GeometryError},
    simd::{self, BoundingSphere, Boxes, compute_normal_cone, compute_sphere_epos14},
};
use glam::{Affine3A, Vec3, Vec4};
use std::sync::Arc;

/// A cluster size for [`crate::geometry::Mesh::with_clusters`] callers that have no better number.
pub const CLUSTER_TRIANGLES: u32 = 128;

/// Maximum triangles in one GPU virtual-cluster descriptor (`128 * 3 = 384 < 512 = 2^9` local verts).
pub const MAX_GPU_CLUSTER_TRIANGLES: usize = 128;

/// Clusters per range when a CPU view prepares ranges for legacy GPU occlusion culling
/// (see [`crate::view::RenderList::cluster_group`]): about two thousand triangles
/// that are hidden or shown together.
pub const OCCLUSION_GROUP: u32 = 16;

/// GPU-ready descriptor for one virtual cluster (`<= 128` triangles, `<= 512` local vertices).
#[repr(C)]
#[cfg_attr(feature = "asset", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuClusterDesc {
    pub center: [f32; 3],
    pub radius: f32,
    pub half: [f32; 3],
    /// Packed `snorm8x4` normal cone (`0x7F00_0000` disables backface cone culling).
    pub cone: u32,
    /// Offset into [`Clusters::local_verts`].
    pub vert_offset: u32,
    /// Number of unique local vertices (`1..=384`).
    pub vert_count: u32,
    /// Offset into [`Clusters::local_tris`].
    pub tri_offset: u32,
    /// Number of triangles (`1..=128`).
    pub tri_count: u32,
}

/// Index ranges of one geometry and their object-space boxes as parallel streams,
/// plus GPU-ready tight spheres, normal cones, and cluster-local vertex/triangle tables.
#[derive(Clone, Default, Debug)]
pub struct Clusters {
    /// First index and index count of every cluster.
    pub ranges: Vec<[u32; 2]>,
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub hz: Vec<f32>,
    /// Tight EPOS-14 + Ritter bounding sphere per cluster.
    pub spheres: Vec<BoundingSphere>,
    /// Packed `snorm8x4` normal cone per cluster.
    pub cones: Vec<u32>,
    /// Concatenated unique mesh vertex indices (`0..mesh_verts`) for each GPU cluster.
    pub local_verts: Vec<u32>,
    /// Packed triangles (`v0 | (v1 << 9) | (v2 << 18)`) indexing into each GPU cluster's local vertices.
    pub local_tris: Vec<u32>,
    /// GPU virtual-cluster descriptors (1:1 with `ranges` when `max_triangles <= 128`).
    pub gpu_clusters: Vec<GpuClusterDesc>,
    /// Optional mapping from reordered cluster triangle index back to the source geometry's
    /// original triangle index (so picking reports original triangle IDs).
    pub source_triangles: Option<Arc<[u32]>>,
    /// Optional Stage 3 watertight multi-level cluster DAG (`Geometry::virtualized`).
    pub dag: Option<Arc<crate::dag::ClusterDag>>,
}
impl Clusters {
    pub fn with_capacity(count: usize) -> Self {
        Self::with_capacities(count, 0)
    }
    pub fn with_capacities(count: usize, total_tris: usize) -> Self {
        Self {
            ranges: Vec::with_capacity(count),
            cx: Vec::with_capacity(count),
            cy: Vec::with_capacity(count),
            cz: Vec::with_capacity(count),
            hx: Vec::with_capacity(count),
            hy: Vec::with_capacity(count),
            hz: Vec::with_capacity(count),
            spheres: Vec::with_capacity(count),
            cones: Vec::with_capacity(count),
            local_verts: Vec::with_capacity(total_tris.saturating_mul(2).max(count)),
            local_tris: Vec::with_capacity(total_tris),
            gpu_clusters: Vec::with_capacity(count),
            source_triangles: None,
            dag: None,
        }
    }
    pub fn len(&self) -> usize {
        self.ranges.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
    pub fn boxes(&self) -> Boxes<'_> {
        Boxes {
            cx: &self.cx,
            cy: &self.cy,
            cz: &self.cz,
            hx: &self.hx,
            hy: &self.hy,
            hz: &self.hz,
        }
    }
}

/// Reorder `triangles` (center, triangle number) so that every run of `run`
/// consecutive entries is compact in space: split at the median of the longest
/// axis, at a multiple of `run`, and recurse into both halves.
pub fn partition(triangles: &mut [(Vec3, u32)], run: usize) {
    let mut pending = Vec::with_capacity(64);
    pending.push(triangles);
    while let Some(part) = pending.pop() {
        if part.len() <= run.max(1) {
            continue;
        }
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for (center, _) in part.iter() {
            min = min.min(*center);
            max = max.max(*center);
        }
        let extent = max - min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let middle = (part.len().div_ceil(run) / 2).max(1) * run;
        part.select_nth_unstable_by(middle, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (low, high) = part.split_at_mut(middle);
        pending.push(low);
        pending.push(high);
    }
}

/// Build one GPU virtual-cluster descriptor (`<= 128` triangles) using an O(1) stamp remap table.
pub struct ClusterPackState<'a> {
    pub vertices: &'a [crate::geometry::Vertex],
    pub triangles: &'a [[u32; 3]],
    pub vert_stamp: Vec<u32>,
    pub vert_local: Vec<u16>,
    pub stamp: u32,
    pub scratch_pts: Vec<[f32; 3]>,
    pub scratch_tris: Vec<[[f32; 3]; 3]>,
    pub scratch_vns: Vec<[[f32; 3]; 3]>,
}

impl<'a> ClusterPackState<'a> {
    pub fn new(vertices: &'a [crate::geometry::Vertex], triangles: &'a [[u32; 3]]) -> Self {
        Self {
            vertices,
            triangles,
            vert_stamp: vec![0u32; vertices.len()],
            vert_local: vec![0u16; vertices.len()],
            stamp: 0,
            scratch_pts: Vec::with_capacity(MAX_GPU_CLUSTER_TRIANGLES * 3),
            scratch_tris: Vec::with_capacity(MAX_GPU_CLUSTER_TRIANGLES),
            scratch_vns: Vec::with_capacity(MAX_GPU_CLUSTER_TRIANGLES),
        }
    }

    pub fn pack_gpu_cluster(
        &mut self,
        run: &[(Vec3, u32)],
        clusters: &mut Clusters,
    ) -> (BoundingSphere, u32) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.vert_stamp.fill(0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        let vert_offset = clusters.local_verts.len() as u32;
        let tri_offset = clusters.local_tris.len() as u32;
        let mut local_count = 0u32;
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        self.scratch_pts.clear();
        self.scratch_tris.clear();
        self.scratch_vns.clear();

        for &(_, tri_id) in run {
            let tri = self.triangles[tri_id as usize];
            let mut lv = [0u32; 3];
            let mut tp = [[0.0_f32; 3]; 3];
            let mut tn = [[0.0_f32; 3]; 3];
            for k in 0..3 {
                let gi = tri[k] as usize;
                let v = self.vertices[gi];
                tp[k] = v.position;
                tn[k] = v.normal;
                let p = Vec3::from(v.position);
                min = min.min(p);
                max = max.max(p);
                if self.vert_stamp[gi] != stamp {
                    self.vert_stamp[gi] = stamp;
                    self.vert_local[gi] = local_count as u16;
                    clusters.local_verts.push(tri[k]);
                    self.scratch_pts.push(v.position);
                    local_count += 1;
                }
                lv[k] = u32::from(self.vert_local[gi]);
            }
            clusters
                .local_tris
                .push(lv[0] | (lv[1] << 9) | (lv[2] << 18));
            self.scratch_tris.push(tp);
            self.scratch_vns.push(tn);
        }

        let sphere = compute_sphere_epos14(&self.scratch_pts);
        let cone = compute_normal_cone(&self.scratch_tris, Some(&self.scratch_vns)).pack_snorm8x4();
        let Bounds {
            center,
            half_size: half,
        } = Bounds::from_min_max(min, max);
        let mut box_r2 = 0.0_f32;
        for &p in &self.scratch_pts {
            box_r2 = box_r2.max((Vec3::from(p) - center).length_squared());
        }
        let box_radius = box_r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
        clusters.gpu_clusters.push(GpuClusterDesc {
            center: center.to_array(),
            radius: box_radius,
            half: half.to_array(),
            cone,
            vert_offset,
            vert_count: local_count,
            tri_offset,
            tri_count: run.len() as u32,
        });
        (sphere, cone)
    }
}

impl Geometry {
    /// The same triangles reordered so that neighbours in the index list are
    /// neighbours in space, with that order cut into clusters of at most
    /// `max_triangles` (at least one) with tight boxes, spheres, normal cones,
    /// and GPU local vertex/triangle tables. Shares the vertex buffer zero-copy.
    pub fn clustered(&self, max_triangles: u32) -> Result<Self, GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if max_triangles == 0 {
            return Err(GeometryError::InvalidDimension);
        }
        let vertices = self.vertices();
        let corner = |i: u32| Vec3::from(vertices[i as usize].position);
        let triangles = self.indices().as_chunks::<3>().0;
        let mut order: Vec<(Vec3, u32)> = Vec::with_capacity(triangles.len());
        for (i, t) in triangles.iter().enumerate() {
            order.push(((corner(t[0]) + corner(t[1]) + corner(t[2])) / 3., i as u32));
        }
        partition(&mut order, max_triangles as usize);
        let mut indices = Vec::with_capacity(self.indices().len());
        let mut source_tris = Vec::with_capacity(triangles.len());
        let cluster_count = order.len().div_ceil(max_triangles as usize);
        let mut clusters = Clusters::with_capacities(cluster_count, triangles.len());
        let mut pack = ClusterPackState::new(vertices, triangles);

        for run in order.chunks(max_triangles as usize) {
            let first = indices.len() as u32;
            let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for &(_, triangle) in run {
                source_tris.push(triangle);
                for &i in &triangles[triangle as usize] {
                    let p = corner(i);
                    min = min.min(p);
                    max = max.max(p);
                    indices.push(i);
                }
            }
            let Bounds {
                center,
                half_size: half,
            } = Bounds::from_min_max(min, max);
            clusters.ranges.push([first, indices.len() as u32 - first]);
            clusters.cx.push(center.x);
            clusters.cy.push(center.y);
            clusters.cz.push(center.z);
            clusters.hx.push(half.x);
            clusters.hy.push(half.y);
            clusters.hz.push(half.z);

            if run.len() <= MAX_GPU_CLUSTER_TRIANGLES {
                let (sphere, cone) = pack.pack_gpu_cluster(run, &mut clusters);
                clusters.spheres.push(sphere);
                clusters.cones.push(cone);
            } else {
                let mut merged = BoundingSphere::new(center, 0.0);
                let mut first_sub = true;
                for sub in run.chunks(MAX_GPU_CLUSTER_TRIANGLES) {
                    let (s, _) = pack.pack_gpu_cluster(sub, &mut clusters);
                    merged = if first_sub {
                        first_sub = false;
                        s
                    } else {
                        simd::merge_spheres(merged, s)
                    };
                }
                clusters.spheres.push(merged);
                clusters
                    .cones
                    .push(simd::NormalCone::UNCULLABLE.pack_snorm8x4());
            }
        }
        clusters.source_triangles = Some(Arc::from(source_tris));
        Ok(Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::clone(&self.0.vertices),
            indices: Arc::from(indices),
            bounds: self.bounds(),
            attributes: self.0.attributes.clone(),
            clusters: Some(clusters),
        })))
    }

    /// Build a Stage 3 watertight multi-level virtual geometry [`crate::dag::ClusterDag`]
    /// with default `G = 8` alternating-boundary groups, Hammer-Stroud FEM $L^2$ normal
    /// projection, 21-bit dyadic quantization, and 1-cluster root guarantee.
    pub fn virtualized(&self, max_triangles: u32) -> Result<Self, GeometryError> {
        if max_triangles == 0 {
            return Err(GeometryError::InvalidDimension);
        }
        self.virtualized_with(crate::dag::DagBuildConfig {
            max_triangles,
            ..Default::default()
        })
    }

    /// Build a watertight Stage 3 [`crate::dag::ClusterDag`] using the fast
    /// QEM-only preset (`DagBuildConfig::fast`), skipping FEM normal refitting
    /// and bidirectional Hausdorff sampling for rapid asset loading or baking.
    pub fn virtualized_fast(&self, max_triangles: u32) -> Result<Self, GeometryError> {
        if max_triangles == 0 {
            return Err(GeometryError::InvalidDimension);
        }
        self.virtualized_with(crate::dag::DagBuildConfig::fast(max_triangles))
    }

    /// Build a Stage 3 virtual geometry [`crate::dag::ClusterDag`] with explicit [`crate::dag::DagBuildConfig`].
    pub fn virtualized_with(&self, cfg: crate::dag::DagBuildConfig) -> Result<Self, GeometryError> {
        #[cfg(feature = "asset-light")]
        {
            self.virtualized_lit(cfg, &[]).map(|(geometry, _)| geometry)
        }
        #[cfg(not(feature = "asset-light"))]
        {
            self.check_virtualized(&cfg)?;
            let (indices, clusters, dag) = crate::dag::build_cluster_dag_attributes(
                self.vertices(),
                self.indices(),
                self.bounds(),
                cfg,
                #[cfg(feature = "dag-uv")]
                self.uvs(),
            );
            Ok(self.with_dag(indices, clusters, dag))
        }
    }

    /// [`Self::virtualized_with`] that also carries baked light by vertex to the clusters.
    /// `planes` holds every plane of every light of this geometry, one RGB9E5 per vertex.
    /// Returns for each plane the values of the cluster vertices, in the order of
    /// [`crate::dag::ClusterDag::light_start`].
    #[cfg(feature = "asset-light")]
    pub fn virtualized_lit(
        &self,
        cfg: crate::dag::DagBuildConfig,
        planes: &[&[u32]],
    ) -> Result<(Self, Vec<Vec<u32>>), GeometryError> {
        self.check_virtualized(&cfg)?;
        let scale = cfg.light_metres_per_unit;
        if !(scale.is_finite() && scale >= 0.) {
            return Err(GeometryError::InvalidDimension);
        }
        if planes.iter().any(|p| p.len() != self.vertices().len()) {
            return Err(GeometryError::InvalidVertex);
        }
        let uvs = self.light_uvs();
        let light =
            (uvs.is_some() || !planes.is_empty()).then_some(crate::dag::DagLight { uvs, planes });
        let (indices, clusters, dag, planes) = crate::dag::build_cluster_dag_lit(
            self.vertices(),
            self.indices(),
            self.bounds(),
            cfg,
            self.uvs(),
            light.as_ref(),
        );
        Ok((self.with_dag(indices, clusters, dag), planes))
    }

    pub fn check_virtualized(&self, cfg: &crate::dag::DagBuildConfig) -> Result<(), GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if cfg.max_triangles == 0 || cfg.max_vertices < 3 || cfg.group_size < 2 {
            return Err(GeometryError::InvalidDimension);
        }
        Ok(())
    }

    /// The same vertices drawn through a hierarchy built from them.
    pub fn with_dag(
        &self,
        indices: Vec<u32>,
        mut clusters: Clusters,
        dag: crate::dag::ClusterDag,
    ) -> Self {
        clusters.dag = Some(Arc::new(dag));
        Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::clone(&self.0.vertices),
            indices: Arc::from(indices),
            bounds: self.bounds(),
            attributes: self.0.attributes.clone(),
            clusters: Some(clusters),
        }))
    }
}

/// Reusable workspace for culling the clusters of one instance.
#[derive(Default)]
pub struct ClusterCull {
    /// One bit per cluster of the last instance: set when it touches the frustum.
    pub mask: Vec<u64>,
}
impl ClusterCull {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            mask: Vec::with_capacity(count.div_ceil(64)),
        }
    }
    /// Transform the six frustum planes once into instance local space (`M^T n_W`) and
    /// cull every cluster box in place with zero per-cluster box transforms or scratch writes.
    pub fn run(&mut self, planes: &[Vec4; 6], world: &Affine3A, clusters: &Clusters) -> usize {
        let local_planes = simd::transform_planes_to_local(planes, world);
        simd::cull_boxes(&local_planes, clusters.boxes(), &mut self.mask)
    }
    /// Same as [`ClusterCull::run`], with an `O(1)` trivial-accept fast path when
    /// `mesh_bounds` lies wholly inside the local frustum planes (`O(n / 64)` bit-fill).
    pub fn run_bounded(
        &mut self,
        planes: &[Vec4; 6],
        world: &Affine3A,
        mesh_bounds: Bounds,
        clusters: &Clusters,
    ) -> usize {
        let local_planes = simd::transform_planes_to_local(planes, world);
        if simd::box_inside_planes(
            &local_planes,
            mesh_bounds.center.to_array(),
            mesh_bounds.half_size.to_array(),
        ) {
            return simd::fill_all_visible(&mut self.mask, clusters.len());
        }
        simd::cull_boxes(&local_planes, clusters.boxes(), &mut self.mask)
    }
}
