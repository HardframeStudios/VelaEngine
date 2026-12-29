use crate::OrientedCapsule;
use crate::{Aabb, Capsule, Collider, Filter, OrientedBox, Shape, SpatialWorld};
use glam::{Mat3A, Vec3, Vec3A, Vec3Swizzles};

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub id: u32,
    pub surface: u32,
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
    /// Transform into box-local space where distance is invariant under unit rotation.
    pub fn oriented_box(self, b: OrientedBox, limit: f32) -> Option<(f32, Vec3)> {
        if !b.valid() {
            return None;
        }
        let q = b.rotation.normalize();
        let inv = q.conjugate();
        let local_o = inv * (self.origin - b.center);
        let local_d = inv * self.direction;
        let (distance, local_n) = Ray {
            origin: local_o,
            direction: local_d,
        }
        .relative_slabs(-b.half - local_o, b.half - local_o, limit)?;
        let normal = if distance == 0. && local_n == -local_d {
            -self.direction
        } else {
            (q * local_n).normalize()
        };
        Some((distance, normal))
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
    /// Distance to a triangle and the normal of the side the ray comes from. A ray
    /// through an edge or a corner that triangles have in common hits one of them.
    pub fn triangle(self, corners: [Vec3; 3]) -> Option<(f32, Vec3)> {
        let (distance, side) = self.triangle_distance(corners)?;
        let [a, b, c] = corners.map(Vec3A::from);
        let normal = (b - a).cross(c - a).try_normalize()?;
        Some((distance, (normal * side).into()))
    }
    /// [`Self::triangle`] without the normal: the distance, and 1 if the ray comes from
    /// the side the triangle is counter-clockwise on, else -1.
    #[inline]
    pub fn triangle_distance(self, corners: [Vec3; 3]) -> Option<(f32, f32)> {
        let [a, b, c] = corners.map(Vec3A::from);
        let d = Vec3A::from(self.direction);
        let (u, v) = (b - a, c - a);
        let p = d.cross(v);
        let det = u.dot(p);
        if det == 0. {
            return None;
        }
        let side = det.signum();
        let t = Vec3A::from(self.origin) - a;
        let q = t.cross(u);
        // Twice the areas the ray cuts the triangle into. Next to an edge the rounding
        // of one may change its sign: there [`Self::crosses`] decides.
        let (x, y) = (t.dot(p) * side, d.dot(q) * side);
        let least = x.min(y).min(det.abs() - x - y);
        let wide = u.abs() + v.abs();
        let near = t.abs() + wide;
        let sizes = Mat3A::from_cols(d.abs(), near, wide).transpose();
        let rounding =
            16. * f32::EPSILON * (sizes.x_axis + sizes.y_axis + sizes.z_axis).element_product();
        if least < -rounding || least <= rounding && !self.crosses(corners) {
            return None;
        }
        Some((q.dot(v) / det, side))
    }
    /// Whether the line of the ray meets a triangle, its edges and corners included.
    /// Two triangles with a common edge never both miss a line through it: along the
    /// ray the corners become points of a plane, equal for both, and the side of an
    /// edge a point is on comes out right or zero (Woop, Benthin and Wald 2013).
    #[cold]
    pub fn crosses(self, triangle: [Vec3; 3]) -> bool {
        // Turn the axes until the ray runs mostly along the last one.
        let d = self.direction.abs();
        let axis = if d.x > d.y && d.x > d.z {
            0
        } else if d.y > d.z {
            1
        } else {
            2
        };
        let turn = |v: Vec3| match axis {
            0 => v.yzx(),
            1 => v.zxy(),
            _ => v,
        };
        let d = turn(self.direction);
        let slope = d.truncate() / d.z;
        let [a, b, c] = triangle.map(|p| {
            let p = turn(p - self.origin);
            p.truncate() - slope * p.z
        });
        let sides = [
            c.x * b.y - c.y * b.x,
            a.x * c.y - a.y * c.x,
            b.x * a.y - b.y * a.x,
        ];
        sides.iter().all(|&s| s >= 0.) || sides.iter().all(|&s| s <= 0.)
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
    pub fn oriented_capsule(self, c: OrientedCapsule) -> Option<(f32, Vec3)> {
        if !c.valid() {
            return None;
        }
        let r2 = c.radius * c.radius;
        if (self.origin - c.closest_point(self.origin)).length_squared() <= r2 {
            return Some((0., -self.direction));
        }
        // Cancellation-free cross-product discriminant matching `Ray::capsule` at long ranges.
        let intersect = |o: Vec3, d: Vec3| -> Option<(f32, Vec3)> {
            let a = d.length_squared();
            let b = o.dot(d);
            let disc = a * r2 - o.cross(d).length_squared();
            if disc < 0. || a <= 0. {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (t >= 0.).then(|| (t, (o + d * t).normalize_or_zero()))
        };
        let ab = c.b - c.a;
        let ab_len2 = ab.length_squared();
        if ab_len2 <= 1e-12 {
            return intersect(self.origin - c.a, self.direction);
        }
        let len = ab_len2.sqrt();
        let u = ab / len;
        let ao = self.origin - c.a;
        let d_perp = self.direction - u * self.direction.dot(u);
        let o_perp = ao - u * ao.dot(u);
        let side = if d_perp.length_squared() > 1e-12 {
            intersect(o_perp, d_perp).filter(|(t, _)| {
                let s = (ao + self.direction * *t).dot(u);
                (0. ..=len).contains(&s)
            })
        } else {
            None
        };
        [
            side,
            intersect(self.origin - c.a, self.direction),
            intersect(self.origin - c.b, self.direction),
        ]
        .into_iter()
        .flatten()
        .min_by(|x, y| x.0.total_cmp(&y.0))
    }
    pub fn hit(self, c: &Collider, limit: f32) -> Option<RayHit> {
        let (distance, normal) = match c.shape {
            Shape::Box(b) => self.slab(b, limit),
            Shape::OrientedBox(b) => self.oriented_box(b, limit),
            Shape::Triangle(t) => self.triangle(t),
            Shape::Sphere(s) => self.capsule(s.into()),
            Shape::Capsule(body) => self.capsule(body),
            Shape::OrientedCapsule(body) => self.oriented_capsule(body),
        }?;
        (0. ..=limit).contains(&distance).then(|| RayHit {
            id: c.id,
            surface: c.surface,
            distance,
            normal,
            point: self.origin + self.direction * distance,
        })
    }
}
/// Precomputed reciprocal ray direction for division-free BVH slab traversal.
#[derive(Clone, Copy, Debug)]
pub struct PreparedRay {
    pub ray: Ray,
    pub inv_dir: [f32; 3],
    pub axis_zero: [bool; 3],
}
impl PreparedRay {
    #[inline]
    pub fn new(ray: Ray) -> Self {
        let d = ray.direction.to_array();
        Self {
            ray,
            inv_dir: [
                if d[0] == 0. { 0. } else { d[0].recip() },
                if d[1] == 0. { 0. } else { d[1].recip() },
                if d[2] == 0. { 0. } else { d[2].recip() },
            ],
            axis_zero: [d[0] == 0., d[1] == 0., d[2] == 0.],
        }
    }
}

impl crate::broadphase::Packet {
    #[inline]
    pub fn ray_mask(&self, ray: Ray, limit: f32) -> u32 {
        self.ray_mask_prepared(PreparedRay::new(ray), limit)
    }

    #[inline]
    pub fn ray_mask_prepared(&self, prep: PreparedRay, limit: f32) -> u32 {
        let ray = prep.ray;
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: compile-time NEON; each unaligned load reads one complete
            // four-element row, and `vminnmq_f32`/`vmaxnmq_f32` are mandatory ARMv8
            // instructions that suppress NaN when a finite bound is present.
            unsafe {
                let zero = vdupq_n_f32(0.);
                let mut near = zero;
                let mut far = vdupq_n_f32(limit);
                let mut alive = vdupq_n_u32(u32::MAX);
                for axis in 0..3 {
                    let origin = vdupq_n_f32(ray.origin[axis]);
                    let low = vsubq_f32(vld1q_f32(self.min[axis].as_ptr()), origin);
                    let high = vsubq_f32(vld1q_f32(self.max[axis].as_ptr()), origin);
                    if prep.axis_zero[axis] {
                        let reject = vorrq_u32(vcgtq_f32(low, zero), vcltq_f32(high, zero));
                        alive = vbicq_u32(alive, reject);
                    } else {
                        let inv = vdupq_n_f32(prep.inv_dir[axis]);
                        let a = vmulq_f32(low, inv);
                        let b = vmulq_f32(high, inv);
                        let lo = vminnmq_f32(a, b);
                        // Conservative 4-ULP outward pad matches IEEE division rounding (Ize 2013).
                        let hi = vmulq_f32(vmaxnmq_f32(a, b), vdupq_n_f32(1. + 4. * f32::EPSILON));
                        near = vmaxnmq_f32(lo, near);
                        far = vminnmq_f32(hi, far);
                        alive = vandq_u32(alive, vcleq_f32(near, far));
                    }
                }
                vaddvq_u32(vandq_u32(alive, vld1q_u32([1, 2, 4, 8].as_ptr())))
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; each load reads one complete initialized row.
            // Place finite accumulators as the second operand of min/max so NaN
            // from any degenerate slab cannot poison `near` or `far`.
            unsafe {
                let zero = _mm_setzero_ps();
                let mut near = zero;
                let mut far = _mm_set1_ps(limit);
                let mut alive = _mm_castsi128_ps(_mm_set1_epi32(-1));
                for axis in 0..3 {
                    let origin = _mm_set1_ps(ray.origin[axis]);
                    let low = _mm_sub_ps(_mm_loadu_ps(self.min[axis].as_ptr()), origin);
                    let high = _mm_sub_ps(_mm_loadu_ps(self.max[axis].as_ptr()), origin);
                    if prep.axis_zero[axis] {
                        let reject = _mm_or_ps(_mm_cmpgt_ps(low, zero), _mm_cmplt_ps(high, zero));
                        alive = _mm_andnot_ps(reject, alive);
                    } else {
                        let inv = _mm_set1_ps(prep.inv_dir[axis]);
                        let a = _mm_mul_ps(low, inv);
                        let b = _mm_mul_ps(high, inv);
                        let hi = _mm_mul_ps(_mm_max_ps(a, b), _mm_set1_ps(1. + 4. * f32::EPSILON));
                        near = _mm_max_ps(_mm_min_ps(a, b), near);
                        far = _mm_min_ps(hi, far);
                        alive = _mm_and_ps(alive, _mm_cmple_ps(near, far));
                    }
                }
                _mm_movemask_ps(alive) as u32
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            // The same operations as with vectors, so both find the same boxes.
            let mut mask = 0;
            for lane in 0..4 {
                let (mut near, mut far, mut alive) = (0f32, limit, true);
                for axis in 0..3 {
                    let low = self.min[axis][lane] - ray.origin[axis];
                    let high = self.max[axis][lane] - ray.origin[axis];
                    if prep.axis_zero[axis] {
                        alive &= low <= 0. && high >= 0.;
                    } else {
                        let a = low * prep.inv_dir[axis];
                        let b = high * prep.inv_dir[axis];
                        near = a.min(b).max(near);
                        far = (a.max(b) * (1. + 4. * f32::EPSILON)).min(far);
                        alive &= near <= far;
                    }
                }
                mask |= u32::from(alive) << lane;
            }
            mask
        }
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
            self.trace_prepared(0, PreparedRay::new(ray), end, &mut visit);
        }
        nearest
    }
    /// Early-exit occlusion / line-of-sight query across dynamic and static colliders.
    /// Returns `true` on the first hit within `[0, limit]`, skipping distance sorting.
    pub fn raycast_any(&self, origin: Vec3, direction: Vec3, limit: f32, filter: Filter) -> bool {
        if !origin.is_finite() || limit.is_nan() || limit < 0. {
            return false;
        }
        let Some(direction) = direction.try_normalize() else {
            return false;
        };
        let ray = Ray { origin, direction };
        for c in &self.dynamic {
            if filter.accepts(c) && ray.hit(c, limit).is_some() {
                return true;
            }
        }
        if self.nodes.is_empty() {
            return false;
        }
        const DEPTH: usize = usize::BITS.div_ceil(2) as usize;
        let prep = PreparedRay::new(ray);
        let mut stack = [core::mem::MaybeUninit::<usize>::uninit(); 1 + 3 * DEPTH];
        stack[0].write(0);
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            // SAFETY: every slot in `0..top` was initialized before `top` was incremented.
            let index = unsafe { stack[top].assume_init() };
            let Some(node) = self.nodes.get(index) else {
                continue;
            };
            let lanes = (1u32 << node.count) - 1;
            let mut hits = node.bounds.ray_mask_prepared(prep, limit) & lanes;
            if node.leaf {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    if let Some(c) = self.colliders.get(node.links[lane])
                        && filter.accepts(c)
                        && ray.hit(c, limit).is_some()
                    {
                        return true;
                    }
                }
            } else {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    stack[top].write(node.links[lane]);
                    top += 1;
                }
            }
        }
        false
    }
    /// Visit the static colliders below node `index` (`0` is the root) whose
    /// bounds the ray meets within `limit`; `dynamic` is not looked at. `visit`
    /// returns the new limit, and so does this. A node that does not exist,
    /// like the root of an empty world, leaves `limit` as it is.
    pub fn trace(
        &self,
        index: usize,
        ray: Ray,
        limit: f32,
        visit: &mut impl FnMut(&Collider, f32) -> f32,
    ) -> f32 {
        self.trace_prepared(index, PreparedRay::new(ray), limit, visit)
    }
    /// [`Self::trace`] with the reciprocals of the ray computed beforehand.
    pub fn trace_prepared(
        &self,
        index: usize,
        prep: PreparedRay,
        mut limit: f32,
        visit: &mut impl FnMut(&Collider, f32) -> f32,
    ) -> f32 {
        let Some(node) = self.nodes.get(index) else {
            return limit;
        };
        let lanes = (1 << node.count) - 1;
        let mut hits = node.bounds.ray_mask_prepared(prep, limit) & lanes;
        while hits != 0 {
            let lane = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            let link = node.links[lane];
            let before = limit;
            limit = if node.leaf {
                match self.colliders.get(link) {
                    Some(c) => visit(c, limit),
                    None => limit,
                }
            } else {
                self.trace_prepared(link, prep, limit, visit)
            };
            // Visitors can tighten or extend the ray. Retest only later
            // siblings so callback order matches a lane-by-lane traversal.
            if limit != before && lane + 1 < node.count {
                let remaining = lanes & (u32::MAX << (lane + 1));
                hits = node.bounds.ray_mask_prepared(prep, limit) & remaining;
            }
        }
        limit
    }
}
