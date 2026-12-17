//! Allocation-free overlaps and continuous kinematic collision queries.
use crate::Pose;
use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub center: Vec3,
    pub half: Vec3,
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
    pub fn attached(self, pose: &Pose, joint: usize, model: Mat4) -> Option<Self> {
        Some(self.transformed(model * *pose.world.get(joint)?))
    }
    pub fn contact(self, obstacle: Self) -> Option<Contact> {
        let delta = self.center - obstacle.center;
        let overlap = self.half + obstacle.half - delta.abs();
        let depth = overlap.min_element();
        if depth < 0. {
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
}
