//! Allocation-free overlap queries for static environments and posed hitboxes.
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
impl Aabb {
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
