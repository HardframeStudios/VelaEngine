use crate::{Aabb, Capsule, Collider, Filter, Shape, SpatialWorld};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub id: u32,
    pub distance: f32,
    pub normal: Vec3,
    pub point: Vec3,
}
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}
impl Ray {
    /// Closed slabs. Rays starting inside a solid return distance zero.
    pub fn slab(self, b: Aabb, limit: f32) -> Option<(f32, Vec3)> {
        let offset = b.center - self.origin;
        self.relative_slabs(offset - b.half, offset + b.half, limit)
    }
    /// Packet bounds already have endpoints. Avoid a lossy round trip through
    /// center/half extents on every visited lane.
    pub fn relative_slabs(self, low: Vec3, high: Vec3, limit: f32) -> Option<(f32, Vec3)> {
        let (mut near, mut far, mut normal) = (0.0_f32, limit, -self.direction);
        for i in 0..3 {
            let d = self.direction[i];
            if d == 0. {
                if low[i] > 0. || high[i] < 0. {
                    return None;
                }
                continue;
            }
            let a = low[i] / d;
            let z = high[i] / d;
            if a.min(z) > near {
                near = a.min(z);
                normal = Vec3::ZERO;
                normal[i] = -d.signum();
            }
            far = far.min(a.max(z));
            if near > far {
                return None;
            }
        }
        Some((near, normal))
    }
    pub fn triangle(self, [a, b, c]: [Vec3; 3]) -> Option<(f32, Vec3)> {
        let (u, v) = (b - a, c - a);
        let p = self.direction.cross(v);
        let det = u.dot(p);
        if det == 0. {
            return None;
        }
        let t = self.origin - a;
        let x = t.dot(p) / det;
        let q = t.cross(u);
        let y = self.direction.dot(q) / det;
        if x < 0. || y < 0. || x + y > 1. {
            return None;
        }
        Some((q.dot(v) / det, u.cross(v).try_normalize()? * det.signum()))
    }
    pub fn capsule(self, c: Capsule) -> Option<(f32, Vec3)> {
        let p = self.origin - c.center;
        let axis = Vec3::Y * c.half_segment;
        let r2 = c.radius * c.radius;
        if (p - Vec3::Y * p.y.clamp(-c.half_segment, c.half_segment)).length_squared() <= r2 {
            return Some((0., -self.direction));
        }
        let intersect = |o: Vec3, d: Vec3| {
            let a = d.length_squared();
            let b = o.dot(d);
            // Avoid subtracting two range-squared terms for distant small targets.
            let disc = a * r2 - o.cross(d).length_squared();
            if disc < 0. || a == 0. {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (t >= 0.).then(|| (t, (o + d * t).normalize_or_zero()))
        };
        let plane = Vec3::new(1., 0., 1.);
        let side = intersect(p * plane, self.direction * plane)
            .filter(|(t, _)| (p.y + self.direction.y * t).abs() <= c.half_segment);
        [
            side,
            intersect(p - axis, self.direction),
            intersect(p + axis, self.direction),
        ]
        .into_iter()
        .flatten()
        .min_by(|a, b| a.0.total_cmp(&b.0))
    }
    pub fn hit(self, c: &Collider, limit: f32) -> Option<RayHit> {
        let (distance, normal) = match c.shape {
            Shape::Box(b) => self.slab(b, limit),
            Shape::Triangle(t) => self.triangle(t),
            Shape::Sphere(s) => self.capsule(s.into()),
            Shape::Capsule(body) => self.capsule(body),
        }?;
        (0. ..=limit).contains(&distance).then(|| RayHit {
            id: c.id,
            distance,
            normal,
            point: self.origin + self.direction * distance,
        })
    }
}
impl SpatialWorld {
    /// Direction need not be normalized. Distances and limit are world units.
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        limit: f32,
        filter: Filter,
    ) -> Option<RayHit> {
        if !origin.is_finite() || limit.is_nan() || limit < 0. {
            return None;
        }
        let ray = Ray {
            origin,
            direction: direction.try_normalize()?,
        };
        let mut nearest = None;
        let mut visit = |c: &Collider, limit: f32| {
            if filter.accepts(c)
                && let Some(hit) = ray.hit(c, limit)
                && nearest.is_none_or(|h: RayHit| hit.distance < h.distance || hit.id < h.id)
            {
                nearest = Some(hit);
                return hit.distance;
            }
            limit
        };
        let mut end = limit;
        for c in &self.dynamic {
            end = visit(c, end);
        }
        if !self.nodes.is_empty() {
            self.trace(0, ray, end, &mut visit);
        }
        nearest
    }
    pub fn trace(
        &self,
        index: usize,
        ray: Ray,
        mut limit: f32,
        visit: &mut impl FnMut(&Collider, f32) -> f32,
    ) -> f32 {
        let node = &self.nodes[index];
        for (lane, &link) in node.links[..node.count].iter().enumerate() {
            let low = Vec3::from(node.bounds.min.map(|v| v[lane]));
            let high = Vec3::from(node.bounds.max.map(|v| v[lane]));
            if ray
                .relative_slabs(low - ray.origin, high - ray.origin, limit)
                .is_some()
            {
                limit = if node.leaf {
                    visit(&self.colliders[link], limit)
                } else {
                    self.trace(link, ray, limit, visit)
                };
            }
        }
        limit
    }
}
