//! Ray picking for [`RenderList`]: Möller–Trumbore mesh picking (accelerated by
//! local-space cluster AABBs when present) and analytical sphere-cloud picking.

use crate::{cloud, scene::Object, simd, view::RenderList};
use glam::{Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub object: Object,
    pub triangle: usize,
    pub position: Vec3,
    pub barycentric: Vec3,
    /// `Some((world_center, world_radius))` when this hit struck a [`crate::cloud::SphereCloud`] primitive.
    pub cloud_sphere: Option<(Vec3, f32)>,
}

/// Slab test of the ray `p + t·d`, `t` in `[0, far]`, against a centered box of half size `h`.
#[inline]
pub fn intersects(p: Vec3, d: Vec3, h: Vec3, mut far: f32) -> bool {
    let mut near = 0_f32;
    for i in 0..3 {
        if d[i] == 0. {
            if p[i].abs() > h[i] {
                return false;
            }
            continue;
        }
        let inv = simd::rcp_nr_f32(d[i]);
        let a = (-h[i] - p[i]) * inv;
        let b = (h[i] - p[i]) * inv;
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far {
            return false;
        }
    }
    true
}

/// Local and world ray context for triangle picking.
#[derive(Clone, Copy, Debug)]
pub struct PickRay {
    pub local_origin: Vec3,
    pub local_dir: Vec3,
    pub world_start: Vec3,
    pub world_ray: Vec3,
    pub object: Object,
}

/// Test a contiguous slice of triangles against a ray using 1 reciprocal per hit test.
#[inline]
pub fn pick_triangles(
    vertices: &[crate::geometry::Vertex],
    triangles: &[[u32; 3]],
    base_triangle: usize,
    ray: PickRay,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    let (o, d) = (ray.local_origin, ray.local_dir);
    for (offset, ids) in triangles.iter().enumerate() {
        let [a, b, c] = ids.map(|i| Vec3::from(vertices[i as usize].position));
        let (e1, e2) = (b - a, c - a);
        let h = d.cross(e2);
        let det = e1.dot(h);
        if det == 0. {
            continue;
        }
        let inv_det = 1.0 / det;
        let s = o - a;
        let u = s.dot(h) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv_det;
        if v < 0. || u + v > 1. {
            continue;
        }
        let t = e2.dot(q) * inv_det;
        if t >= 0. && t < *best {
            *best = t;
            *hit = Some(Hit {
                object: ray.object,
                triangle: base_triangle + offset,
                position: ray.world_start + t * ray.world_ray,
                barycentric: Vec3::new(1. - u - v, u, v),
                cloud_sphere: None,
            });
        }
    }
}

impl RenderList {
    /// Exact two-sided triangle and analytical sphere picking in normalized device
    /// coordinates (Y up). The ray is clipped to the camera range and uses the selected LOD.
    /// Clustered geometries prune ray tests against cluster AABBs in local space.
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
            let all_tris = b.geometry.indices().as_chunks::<3>().0;
            let clusters = b.geometry.clusters();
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
                let pick_ray = PickRay {
                    local_origin: o,
                    local_dir: d,
                    world_start: start,
                    world_ray: ray,
                    object: self.objects[index as usize],
                };
                if let Some(clusters) = clusters {
                    let boxes = clusters.boxes();
                    for (ci, &[first_index, index_count]) in clusters.ranges.iter().enumerate() {
                        let c = Vec3::from(boxes.center(ci));
                        let h = Vec3::from(boxes.half(ci));
                        if !intersects(o - c, d, h, best) {
                            continue;
                        }
                        let tri_start = (first_index / 3) as usize;
                        let tri_count = (index_count / 3) as usize;
                        if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count) {
                            pick_triangles(
                                vertices, slice, tri_start, pick_ray, &mut best, &mut hit,
                            );
                        }
                    }
                } else {
                    pick_triangles(vertices, all_tris, 0, pick_ray, &mut best, &mut hit);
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
