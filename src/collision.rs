//! Kinematic queries on primitive colliders and CPU mesh surfaces.
use crate::geometry::{Bounds, Geometry};
use glam::{Affine3A, Vec3};
pub use vela_physics::*;

#[derive(Clone, Copy, Debug)]
pub struct MeshContact {
    pub contact: Contact,
    pub point: Vec3,
    /// Original triangle index, before cluster reordering.
    pub triangle: u32,
}

impl Geometry {
    /// Bake static triangles into world space once, before building a SpatialWorld.
    /// The collider ID identifies the owning object; all its faces share a filter.
    /// Faces keep their outside under a mirroring `world`, which turns the winding over.
    #[cfg(feature = "spatial")]
    pub fn append_colliders(&self, world: Affine3A, id: u32, out: &mut Vec<Collider>) {
        let triangles = self.indices().as_chunks::<3>().0;
        let mirrored = world.matrix3.determinant() < 0.;
        out.reserve(triangles.len());
        out.extend(triangles.iter().map(|indices| {
            let mut points = indices
                .map(|i| world.transform_point3(self.vertices()[i as usize].position.into()));
            if mirrored {
                points.swap(1, 2);
            }
            Collider::new(id, Shape::Triangle(points))
        }));
    }

    /// Deepest two-sided contact against the CPU surface. Use joint-attached
    /// colliders for GPU-deformed meshes. Test in world space so nonuniform
    /// scale and shear cannot turn a local sphere into an invalid proxy.
    pub fn contact_sphere(&self, world: Affine3A, sphere: Sphere) -> Option<MeshContact> {
        let overlaps = |bounds: Bounds| {
            let b = bounds.transformed(world);
            let gap = ((sphere.center - b.center).abs() - b.half_size).max(Vec3::ZERO);
            gap.length_squared() <= sphere.radius * sphere.radius
        };
        if !overlaps(self.bounds()) {
            return None;
        }
        let vertices = self.vertices();
        let faces = self.indices().as_chunks::<3>().0;
        #[cfg(feature = "virtual-geometry")]
        let source = self.clusters().and_then(|c| c.source_triangles.as_deref());
        #[cfg(not(feature = "virtual-geometry"))]
        let source: Option<&[u32]> = None;
        let outside = world.matrix3.determinant().signum();
        let mut best = None;
        let mut distance = sphere.radius * sphere.radius;
        let mut visit = |first: usize, count: usize| {
            for (i, indices) in faces[first..first + count].iter().enumerate() {
                let [a, b, c] =
                    indices.map(|j| world.transform_point3(vertices[j as usize].position.into()));
                let normal = (b - a).cross(c - a) * outside;
                if normal.length_squared() == 0. {
                    continue;
                }
                let (point, weights) =
                    crate::geometry::closest_point_on_triangle(sphere.center, a, b, c);
                let delta = sphere.center - point;
                let d2 = delta.length_squared();
                if d2 <= distance {
                    distance = d2;
                    // In the face interior the displacement is perpendicular. Normalizing
                    // barycentric roundoff at zero distance can instead give a tangent.
                    let direction = if weights.into_iter().all(|w| w > 0.) {
                        if (sphere.center - a).dot(normal) < 0. {
                            -normal
                        } else {
                            normal
                        }
                    } else {
                        delta
                    };
                    best = Some(MeshContact {
                        contact: Contact {
                            normal: direction
                                .try_normalize()
                                .unwrap_or_else(|| normal.normalize()),
                            depth: sphere.radius - d2.sqrt(),
                        },
                        point,
                        triangle: source.map_or((first + i) as u32, |ids| ids[first + i]),
                    });
                }
            }
        };
        #[cfg(feature = "virtual-geometry")]
        if let Some(clusters) = self.clusters() {
            let boxes = clusters.boxes();
            for (i, &[first, count]) in clusters.ranges.iter().enumerate() {
                if overlaps(Bounds {
                    center: boxes.center(i).into(),
                    half_size: boxes.half(i).into(),
                }) {
                    visit((first / 3) as usize, (count / 3) as usize);
                }
            }
        } else {
            visit(0, faces.len());
        }
        #[cfg(not(feature = "virtual-geometry"))]
        visit(0, faces.len());
        best
    }
}
