//! Contact construction and coplanar resting-end merging for [`super::ArticulatedBody`].
use super::{ArticulatedContact, Link, orthonormal_basis};
use glam::{Vec3, Vec3A};

impl Link {
    /// World velocity of a point rigidly attached to this link.
    #[inline]
    pub fn velocity_at(&self, world_point: Vec3) -> Vec3 {
        let r = Vec3A::from(world_point - self.world_pos);
        Vec3::from(self.world_vel.lin + self.world_vel.ang.cross(r))
    }
}

impl ArticulatedContact {
    /// A contact of the links `pair`, or of one with the world, before it is solved.
    #[inline]
    pub fn new(
        (link_a, link_b): (usize, Option<usize>),
        contact: crate::Contact,
        point: Vec3,
        (friction, restitution): (f32, f32),
        surface: u32,
    ) -> Self {
        let (t1, t2) = orthonormal_basis(contact.normal);
        Self {
            link_a,
            link_b,
            point,
            normal: contact.normal,
            depth: contact.depth,
            friction,
            restitution,
            surface,
            normal_impulse: 0.0,
            tangent_impulse: [0.0; 2],
            push_impulse: 0.0,
            restitution_bias: 0.0,
            push_bias: 0.0,
            inv_mass_n: 0.0,
            inv_mass_t1: 0.0,
            inv_mass_t2: 0.0,
            t1,
            t2,
            floor_velocity: Vec3::ZERO,
        }
    }
}

/// Add a point where a link lies on a flat face. Of the points on one plane only the outermost two
/// stay, so a floor of many triangles or tiles holds a link like a single flat face. Returns the
/// slot index in `contacts` (or `None` if dropped as interior).
#[inline]
pub fn add_resting(
    contacts: &mut Vec<ArticulatedContact>,
    new: ArticulatedContact,
) -> Option<usize> {
    /// Farthest a point may be off the plane, and smallest cosine between the normals.
    const PLANE: (f32, f32) = (1e-4, 0.999_99);
    let mut first_idx = None;
    let mut second_idx = None;
    for (idx, old) in contacts.iter().enumerate() {
        if (old.link_a, old.link_b, old.surface) == (new.link_a, None, new.surface)
            && old.normal.dot(new.normal) > PLANE.1
            && (old.point - new.point).dot(new.normal).abs() < PLANE.0
        {
            if first_idx.is_none() {
                first_idx = Some(idx);
            } else {
                second_idx = Some(idx);
                break;
            }
        }
    }
    if let (Some(i1), Some(i2)) = (first_idx, second_idx) {
        let p1 = contacts[i1].point;
        let p2 = contacts[i2].point;
        let length = p1.distance_squared(p2);
        let (near, far) = (
            new.point.distance_squared(p1),
            new.point.distance_squared(p2),
        );
        if near.max(far) > length {
            let slot = if near < far { i1 } else { i2 };
            contacts[slot] = new;
            Some(slot)
        } else {
            None
        }
    } else {
        let slot = contacts.len();
        contacts.push(new);
        Some(slot)
    }
}
