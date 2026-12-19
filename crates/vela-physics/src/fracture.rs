//! Runtime volumetric Voronoi fracture. Clip convex bisector polygons once,
//! emitting a single shared face for each adjacent pair of solid cells.
use crate::Aabb;
use glam::{DVec3, DVec4, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Face<'a> {
    pub cell: usize,
    /// None on the outer skin. Reverse the winding for the other cell.
    pub neighbor: Option<usize>,
    /// Outward unit normal and signed offset: n · x <= w inside.
    pub plane: Vec4,
    pub polygon: &'a [Vec3],
}

/// Reusable scratch. No per-polygon allocation. Double precision keeps small
/// faces close to nearly coplanar bisectors from opening visible cracks.
pub struct Voronoi {
    pub planes: Vec<(DVec4, Option<usize>)>,
    pub front: Vec<DVec3>,
    pub back: Vec<DVec3>,
    pub polygon: Vec<Vec3>,
}
impl Voronoi {
    pub fn new(sites: usize, cuts: usize) -> Self {
        let n = sites + cuts + 10;
        Self {
            planes: Vec::with_capacity(n),
            front: Vec::with_capacity(n),
            back: Vec::with_capacity(n),
            polygon: Vec::with_capacity(n),
        }
    }
    /// Intersect an AABB and optional additional half-spaces with each site's
    /// nearest region. Distinct sites may lie outside; empty cells emit no
    /// faces. Supply non-redundant planes. Reject invalid geometry up front.
    pub fn fracture(
        &mut self,
        bounds: Aabb,
        cuts: &[Vec4],
        sites: &[Vec3],
        mut visit: impl FnMut(Face<'_>),
    ) -> bool {
        if !bounds.center.is_finite()
            || !bounds.half.is_finite()
            || bounds.half.min_element() <= 0.
            || !(bounds.center.abs() + bounds.half).is_finite()
            || sites.is_empty()
            || sites
                .iter()
                .enumerate()
                .any(|(i, p)| !p.is_finite() || sites[..i].contains(p))
            || cuts
                .iter()
                .any(|p| !p.is_finite() || p.truncate() == Vec3::ZERO)
        {
            return false;
        }
        let center = bounds.center.as_dvec3();
        let half = bounds.half.as_dvec3();
        let radius = half.length();
        for (cell, site) in sites.iter().enumerate() {
            let origin = site.as_dvec3();
            self.planes.clear();
            for (j, p) in sites.iter().enumerate() {
                if j == cell {
                    continue;
                }
                let neighbor = p.as_dvec3();
                let n = (neighbor - origin).normalize();
                self.planes
                    .push((n.extend(n.dot((origin + neighbor) * 0.5)), Some(j)));
            }
            for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                let h = axis.dot(half);
                for n in [axis, -axis] {
                    self.planes.push((n.extend(n.dot(center) + h), None));
                }
            }
            for p in cuts {
                let v = p.as_dvec4();
                self.planes.push((v / v.truncate().length(), None));
            }
            for (i, &(plane, neighbor)) in self.planes.iter().enumerate() {
                if neighbor.is_some_and(|j| j < cell) {
                    continue;
                }
                let n = plane.truncate();
                let distance = plane.w - n.dot(center);
                if distance.abs() > n.abs().dot(half) {
                    continue;
                }
                // The projection of the enclosing sphere bounds every face.
                let c = center + n * distance;
                let u = n.any_orthonormal_vector() * radius;
                let v = n.cross(u);
                self.front.clear();
                self.front
                    .extend([c - u - v, c + u - v, c + u + v, c - u + v]);
                for (k, &(clip, _)) in self.planes.iter().enumerate() {
                    if i == k {
                        continue;
                    }
                    self.back.clear();
                    let mut a = self.front[self.front.len() - 1];
                    let mut da = clip.truncate().dot(a) - clip.w;
                    for &b in &self.front {
                        let db = clip.truncate().dot(b) - clip.w;
                        if da * db < 0. {
                            self.back.push(a.lerp(b, da / (da - db)));
                        }
                        if db <= 0. {
                            self.back.push(b);
                        }
                        (a, da) = (b, db);
                    }
                    std::mem::swap(&mut self.front, &mut self.back);
                    if self.front.len() < 3 {
                        break;
                    }
                }
                if self.front.len() < 3 {
                    continue;
                }
                self.polygon.clear();
                self.polygon.extend(self.front.iter().map(|p| p.as_vec3()));
                self.polygon.dedup();
                if self.polygon.first() == self.polygon.last() {
                    self.polygon.pop();
                }
                if self.polygon.len() < 3 {
                    continue;
                }
                visit(Face {
                    cell,
                    neighbor,
                    plane: plane.as_vec4(),
                    polygon: &self.polygon,
                });
            }
        }
        true
    }
}
