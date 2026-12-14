//! Clusters: a geometry cut into small runs of neighbouring triangles, each with
//! its own box, so a large mesh that is only partly in view draws only the parts
//! that are. A cluster is an index range of its geometry and goes through the
//! same pipelines as a whole mesh: the first step of GPU-driven virtual geometry.
use crate::{
    geometry::{Data, Geometry, GeometryError},
    simd::{self, Boxes, BoxesMut},
};
use glam::{Affine3A, Vec3, Vec4};
use std::sync::Arc;

/// A cluster size for [`crate::geometry::Mesh::with_clusters`] callers that have no better number.
pub const CLUSTER_TRIANGLES: u32 = 128;

/// Clusters per range when a view prepares ranges for GPU occlusion culling
/// (see [`crate::view::RenderList::cluster_group`]): about two thousand triangles
/// that are hidden or shown together.
pub const OCCLUSION_GROUP: u32 = 16;

/// Index ranges of one geometry and their object-space boxes as parallel streams.
#[derive(Default, Debug)]
pub struct Clusters {
    /// First index and index count of every cluster.
    pub ranges: Vec<[u32; 2]>,
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub hz: Vec<f32>,
}
impl Clusters {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            ranges: Vec::with_capacity(count),
            cx: Vec::with_capacity(count),
            cy: Vec::with_capacity(count),
            cz: Vec::with_capacity(count),
            hx: Vec::with_capacity(count),
            hy: Vec::with_capacity(count),
            hz: Vec::with_capacity(count),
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
impl Geometry {
    /// The same triangles reordered so that neighbours in the index list are
    /// neighbours in space, with that order cut into clusters of at most
    /// `max_triangles` (at least one) with small boxes. Vertices are shared, not moved.
    pub fn clustered(&self, max_triangles: u32) -> Result<Self, GeometryError> {
        if max_triangles == 0 {
            return Err(GeometryError::InvalidDimension);
        }
        let vertices = self.vertices();
        let corner = |i: u32| Vec3::from(vertices[i as usize].position);
        let triangles = self.indices().as_chunks::<3>().0;
        let mut order: Vec<(Vec3, u32)> = triangles
            .iter()
            .zip(0u32..)
            .map(|(t, i)| ((corner(t[0]) + corner(t[1]) + corner(t[2])) / 3., i))
            .collect();
        partition(&mut order, max_triangles as usize);
        let mut indices = Vec::with_capacity(self.indices().len());
        let mut clusters = Clusters::with_capacity(order.len().div_ceil(max_triangles as usize));
        for run in order.chunks(max_triangles as usize) {
            let first = indices.len() as u32;
            let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for &(_, triangle) in run {
                for &i in &triangles[triangle as usize] {
                    min = min.min(corner(i));
                    max = max.max(corner(i));
                    indices.push(i);
                }
            }
            let (center, half) = (min * 0.5 + max * 0.5, max * 0.5 - min * 0.5);
            clusters.ranges.push([first, indices.len() as u32 - first]);
            clusters.cx.push(center.x);
            clusters.cy.push(center.y);
            clusters.cz.push(center.z);
            clusters.hx.push(half.x);
            clusters.hy.push(half.y);
            clusters.hz.push(half.z);
        }
        Ok(Self(Arc::new(Data {
            vertices: vertices.to_vec(),
            indices,
            bounds: self.bounds(),
            clusters: Some(clusters),
        })))
    }
}

/// Reusable workspace for culling the clusters of one instance.
#[derive(Default)]
pub struct ClusterCull {
    /// World boxes of the clusters of the last instance.
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub hz: Vec<f32>,
    /// One bit per cluster of the last instance: set when it touches the frustum.
    pub mask: Vec<u64>,
}
impl ClusterCull {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            cx: Vec::with_capacity(count),
            cy: Vec::with_capacity(count),
            cz: Vec::with_capacity(count),
            hx: Vec::with_capacity(count),
            hy: Vec::with_capacity(count),
            hz: Vec::with_capacity(count),
            mask: Vec::with_capacity(count.div_ceil(64)),
        }
    }
    /// Move every cluster box of an instance into the world and cull it against
    /// six inward planes with the batched kernel. Returns the clusters in view.
    pub fn run(&mut self, planes: &[Vec4; 6], world: &Affine3A, clusters: &Clusters) -> usize {
        let n = clusters.len();
        for stream in [
            &mut self.cx,
            &mut self.cy,
            &mut self.cz,
            &mut self.hx,
            &mut self.hy,
            &mut self.hz,
        ] {
            stream.resize(n, 0.);
        }
        simd::transform_boxes(
            world,
            clusters.boxes(),
            BoxesMut {
                cx: &mut self.cx,
                cy: &mut self.cy,
                cz: &mut self.cz,
                hx: &mut self.hx,
                hy: &mut self.hy,
                hz: &mut self.hz,
            },
        );
        let boxes = Boxes {
            cx: &self.cx,
            cy: &self.cy,
            cz: &self.cz,
            hx: &self.hx,
            hy: &self.hy,
            hz: &self.hz,
        };
        simd::cull_boxes(planes, boxes, &mut self.mask)
    }
}
