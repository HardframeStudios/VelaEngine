//! Allocation-free overlaps and continuous kinematic collision queries.
pub trait JointTransforms {
    fn joint_matrix(&self, joint: usize) -> Option<Mat4>;
}
use glam::{Mat3, Mat4, Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub center: Vec3,
    pub half: Vec3,
}
/// World-space oriented box. Keeps `Shape` compact (`Quat` instead of `Mat3`)
/// so adding hinged colliders does not bloat static triangle BVHs.
#[derive(Clone, Copy, Debug)]
pub struct OrientedBox {
    pub center: Vec3,
    pub half: Vec3,
    /// Unit rotation from box-local space to world space.
    pub rotation: Quat,
}

impl OrientedBox {
    pub fn unit(q: Quat) -> Quat {
        if q.is_finite() && q.length_squared() > 0. {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    }

    pub fn new(center: Vec3, half: Vec3, rotation: Quat) -> Self {
        Self {
            center,
            half,
            rotation: Self::unit(rotation),
        }
    }

    pub fn from_aabb(aabb: Aabb, rotation: Quat) -> Self {
        Self::new(aabb.center, aabb.half, rotation)
    }

    /// Place a local-space AABB at world `translation` and `rotation` (e.g. a hinged leaf).
    pub fn from_transform(local: Aabb, translation: Vec3, rotation: Quat) -> Self {
        let q = Self::unit(rotation);
        Self {
            center: translation + q * local.center,
            half: local.half,
            rotation: q,
        }
    }

    pub fn valid(self) -> bool {
        self.center.is_finite()
            && self.half.is_finite()
            && self.half.cmpge(Vec3::ZERO).all()
            && self.rotation.is_finite()
            && self.rotation.length_squared() > 0.
    }

    /// Tight world-space AABB enclosing this oriented box.
    pub fn bounds(self) -> Aabb {
        let q = Self::unit(self.rotation);
        let m = Mat3::from_quat(q);
        let half = m.x_axis.abs() * self.half.x
            + m.y_axis.abs() * self.half.y
            + m.z_axis.abs() * self.half.z;
        Aabb {
            center: self.center,
            half,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}
/// Minimum translation of the query shape out of the obstacle, including touching.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub normal: Vec3,
    pub depth: f32,
}
/// Time of first blocking contact, as a fraction of the requested movement.
/// Positive depth indicates an initial penetration.
#[derive(Clone, Copy, Debug)]
pub struct SweepHit {
    pub fraction: f32,
    pub contact: Contact,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Movement {
    pub displacement: Vec3,
    /// Outward normals of the blocked axes, combined component-wise.
    pub normals: Vec3,
}

impl Aabb {
    /// Cast the center through the Minkowski-expanded obstacle. Tangent and
    /// separating motion at an existing contact do not block movement.
    pub fn sweep(self, obstacle: Self, displacement: Vec3) -> Option<SweepHit> {
        if !displacement.is_finite() {
            return None;
        }
        let offset = self.center - obstacle.center;
        let extent = self.half + obstacle.half;
        if let Some(contact) = self.contact(obstacle).filter(|c| c.depth > 0.) {
            // An impact can round just inside the wall. If even applying
            // the full correction cannot move this coordinate by one ULP,
            // only further motion into the obstacle should be blocked.
            if displacement.dot(contact.normal) >= 0.
                && self.center + contact.normal * contact.depth == self.center
            {
                return None;
            }
            return Some(SweepHit {
                fraction: 0.,
                contact,
            });
        }
        let mut enter = f32::NEG_INFINITY;
        let mut exit = f32::INFINITY;
        let mut normal = Vec3::ZERO;
        for axis in 0..3 {
            let d = displacement[axis];
            if d == 0. {
                if offset[axis].abs() >= extent[axis] {
                    return None;
                }
                continue;
            }
            let a = (-extent[axis] - offset[axis]) / d;
            let b = (extent[axis] - offset[axis]) / d;
            let near = a.min(b);
            if near > enter {
                enter = near;
                normal = Vec3::ZERO;
                normal[axis] = -d.signum();
            }
            exit = exit.min(a.max(b));
        }
        ((0. ..=1.).contains(&enter)
            && (enter < exit || (enter == exit && extent.dot(normal.abs()) == 0.)))
            .then_some(SweepHit {
                fraction: enter,
                contact: Contact { normal, depth: 0. },
            })
    }

    /// Move to the earliest impact and slide along the remaining free axes.
    /// Bounded iterations also handle shallow spawn overlaps. Not a solver
    /// for contradictory constraints (e.g. spawning inside a solid wall).
    pub fn move_and_slide(&mut self, obstacles: &[Self], mut delta: Vec3) -> Movement {
        if !delta.is_finite() {
            return Movement {
                displacement: Vec3::ZERO,
                normals: Vec3::ZERO,
            };
        }
        let start = self.center;
        let mut normals = Vec3::ZERO;
        for _ in 0..6 {
            let Some(hit) = obstacles
                .iter()
                .filter_map(|&b| self.sweep(b, delta))
                .min_by(|a, b| a.fraction.total_cmp(&b.fraction))
            else {
                self.center += delta;
                break;
            };
            let Contact { normal, depth } = hit.contact;
            self.center += delta * hit.fraction + normal * depth;
            delta *= 1. - hit.fraction;
            delta -= normal * delta.dot(normal).min(0.);
            normals = normals * (Vec3::ONE - normal.abs()) + normal;
        }
        Movement {
            displacement: self.center - start,
            normals,
        }
    }
    pub fn transformed(self, m: Mat4) -> Self {
        let extent = m.x_axis.abs() * self.half.x
            + m.y_axis.abs() * self.half.y
            + m.z_axis.abs() * self.half.z;
        Self {
            center: m.transform_point3(self.center),
            half: extent.truncate(),
        }
    }
    pub fn attached(self, pose: &impl JointTransforms, joint: usize, model: Mat4) -> Option<Self> {
        Some(self.transformed(model * pose.joint_matrix(joint)?))
    }
    pub fn contact(self, obstacle: Self) -> Option<Contact> {
        let delta = self.center - obstacle.center;
        let overlap = self.half + obstacle.half - delta.abs();
        let depth = overlap.min_element();
        if !overlap.is_finite() || depth < 0. {
            return None;
        }
        let axis = if depth == overlap.x {
            0
        } else if depth == overlap.y {
            1
        } else {
            2
        };
        let mut normal = Vec3::ZERO;
        normal[axis] = delta[axis].signum();
        Some(Contact { normal, depth })
    }
}
impl Sphere {
    pub fn contact(self, obstacle: Self) -> Option<Contact> {
        let delta = self.center - obstacle.center;
        let radius = self.radius + obstacle.radius;
        let d2 = delta.length_squared();
        (d2 <= radius * radius).then(|| Contact {
            normal: delta.normalize_or(Vec3::Y),
            depth: radius - d2.sqrt(),
        })
    }
    pub fn contact_box(self, obstacle: Aabb) -> Option<Contact> {
        let local = self.center - obstacle.center;
        let nearest = local.clamp(-obstacle.half, obstacle.half);
        if local == nearest {
            return Aabb {
                center: self.center,
                half: Vec3::splat(self.radius),
            }
            .contact(obstacle);
        }
        self.contact(Self {
            center: obstacle.center + nearest,
            radius: 0.,
        })
    }
    pub fn contact_oriented_box(self, obstacle: OrientedBox) -> Option<Contact> {
        if !obstacle.valid() {
            return None;
        }
        let q = obstacle.rotation.normalize();
        let local_center = q.conjugate() * (self.center - obstacle.center);
        let mut contact = Self {
            center: local_center,
            radius: self.radius,
        }
        .contact_box(Aabb {
            center: Vec3::ZERO,
            half: obstacle.half,
        })?;
        contact.normal = (q * contact.normal).normalize();
        Some(contact)
    }
    pub fn contact_oriented_capsule(self, obstacle: OrientedCapsule) -> Option<Contact> {
        if !obstacle.valid() {
            return None;
        }
        let closest = obstacle.closest_point(self.center);
        self.contact(Self {
            center: closest,
            radius: obstacle.radius,
        })
    }
}

/// Arbitrary 3D line segment `[a, b]` swept by a sphere of `radius`.
#[derive(Clone, Copy, Debug)]
pub struct OrientedCapsule {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}
impl OrientedCapsule {
    pub const fn new(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self { a, b, radius }
    }
    /// Build an oriented capsule centered at `center`, oriented along `rotation * Vec3::Y`
    /// with segment half-length `half_segment`.
    pub fn from_transform(center: Vec3, half_segment: f32, radius: f32, rotation: Quat) -> Self {
        let half = rotation.normalize() * (Vec3::Y * half_segment.max(0.));
        Self {
            a: center - half,
            b: center + half,
            radius,
        }
    }
    pub fn valid(self) -> bool {
        self.a.is_finite() && self.b.is_finite() && self.radius.is_finite() && self.radius > 0.
    }
    pub fn center(self) -> Vec3 {
        self.a * 0.5 + self.b * 0.5
    }
    pub fn axis(self) -> Vec3 {
        self.b - self.a
    }
    pub fn bounds(self) -> Aabb {
        let r = Vec3::splat(self.radius);
        Aabb::from_min_max(self.a.min(self.b) - r, self.a.max(self.b) + r)
    }
    /// Closest point on segment `[a, b]` to `p`.
    #[inline]
    pub fn closest_point(self, p: Vec3) -> Vec3 {
        let ab = self.b - self.a;
        let len2 = ab.length_squared();
        if len2 <= 1e-12 {
            return self.a;
        }
        let t = ((p - self.a).dot(ab) / len2).clamp(0., 1.);
        self.a + ab * t
    }
}
impl From<Capsule> for OrientedCapsule {
    fn from(c: Capsule) -> Self {
        let half = Vec3::Y * c.half_segment;
        Self {
            a: c.center - half,
            b: c.center + half,
            radius: c.radius,
        }
    }
}
impl From<Sphere> for OrientedCapsule {
    fn from(s: Sphere) -> Self {
        Self {
            a: s.center,
            b: s.center,
            radius: s.radius,
        }
    }
}

/// Vertical line segment swept by a sphere; `half_segment` excludes both caps.
#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    pub center: Vec3,
    pub half_segment: f32,
    pub radius: f32,
}
impl Capsule {
    pub fn valid(self) -> bool {
        self.center.is_finite()
            && self.half_segment.is_finite()
            && self.half_segment >= 0.
            && self.radius.is_finite()
            && self.radius > 0.
    }
    pub fn bounds(self) -> Aabb {
        Aabb {
            center: self.center,
            half: Vec3::splat(self.radius) + Vec3::Y * self.half_segment,
        }
    }
}
impl From<Sphere> for Capsule {
    fn from(s: Sphere) -> Self {
        Self {
            center: s.center,
            half_segment: 0.,
            radius: s.radius,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Box(Aabb),
    OrientedBox(OrientedBox),
    Sphere(Sphere),
    Capsule(Capsule),
    OrientedCapsule(OrientedCapsule),
    Triangle([Vec3; 3]),
}
impl Shape {
    pub fn bounds(self) -> Aabb {
        match self {
            Self::Box(b) => b,
            Self::OrientedBox(b) => b.bounds(),
            Self::Sphere(s) => Capsule::from(s).bounds(),
            Self::Capsule(c) => c.bounds(),
            Self::OrientedCapsule(c) => c.bounds(),
            Self::Triangle([a, b, c]) => Aabb::from_min_max(a.min(b).min(c), a.max(b).max(c)),
        }
    }
}
impl Aabb {
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        let center = min * 0.5 + max * 0.5;
        let half = (max - center).max(center - min);
        // Subtracting the rounded midpoint can itself round down, especially
        // for intervals spanning zero. Keep exact, representable boxes exact.
        let short = (center - half).cmpgt(min) | (center + half).cmplt(max);
        let half = if short.any() {
            Vec3::select(short, half.map(f32::next_up), half)
        } else {
            half
        };
        Self { center, half }
    }
    /// Enclose both represented endpoint boxes before computing a midpoint.
    /// Outward rounding matters even when the displacement is below one ULP.
    pub fn swept_limits(self, d: Vec3) -> [Vec3; 2] {
        let end = self.center + d;
        [
            (self.center.min(end) - self.half).map(f32::next_down),
            (self.center.max(end) + self.half).map(f32::next_up),
        ]
    }
    pub fn swept(self, d: Vec3) -> Self {
        let [min, max] = self.swept_limits(d);
        Self::from_min_max(min, max)
    }
    /// Compare the same closed, rounded endpoints as static BVH packets.
    pub fn overlaps(self, b: Self) -> bool {
        ((self.center - self.half).cmple(b.center + b.half)
            & (self.center + self.half).cmpge(b.center - b.half))
        .all()
    }
}
