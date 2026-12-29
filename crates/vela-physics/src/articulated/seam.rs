//! Contacts that come only from how a floor is cut into triangles or boxes. The neighbour next to
//! the face a link lies on is nearest at their common edge, and from there it would push the link
//! aside.
use super::ArticulatedBody;
use crate::{Aabb, OrientedBox, Shape};
use glam::{Quat, Vec3};
use std::iter::successors;

/// Planar obstacle shape recorded for seam flattening.
#[derive(Clone, Copy, Debug)]
pub enum TouchedShape {
    /// Triangle corners and unnormalized face normal `(b - a) × (c - a)`.
    Triangle { corners: [Vec3; 3], face: Vec3 },
    /// Axis-aligned box (`Shape::Box`).
    Box(Aabb),
    /// Oriented box with unit `rotation` (`Shape::OrientedBox`).
    OrientedBox(OrientedBox),
}

/// A planar obstacle of the world and the contact a link made with it.
#[derive(Clone, Copy, Debug)]
pub struct TouchedSurface {
    pub link: usize,
    /// Index of the contact in [`ArticulatedBody::contacts`], or `None` when subsumed as an
    /// interior resting contact on the same plane.
    pub contact: Option<usize>,
    /// Normal of the contact.
    pub normal: Vec3,
    pub shape: TouchedShape,
    /// Index in [`ArticulatedBody::touched`] of the surface this link touched before.
    pub before: Option<usize>,
}

/// The part of a link that is nearest to an obstacle edge: a ball that touches it.
#[derive(Clone, Copy, Debug)]
pub struct EdgeBall {
    pub centre: Vec3,
    pub radius: f32,
    /// Where the edge is touched, and the normal of that contact.
    pub point: Vec3,
    pub normal: Vec3,
    /// Middle of the link.
    pub middle: Vec3,
}

/// Where a face holds a ball.
#[derive(Clone, Copy, Debug)]
pub struct FaceHold {
    pub point: Vec3,
    pub normal: Vec3,
    pub depth: f32,
}

/// How far outside or above a face still counts as on it, as a share of the radius.
/// Neighbours leave no gap between them.
pub const SEAM_RIM: f32 = 1e-3;

impl TouchedSurface {
    /// Record a triangle or box collider touched by `link`.
    #[inline]
    pub fn from_shape(
        link: usize,
        contact: Option<usize>,
        normal: Vec3,
        shape: Shape,
        before: Option<usize>,
    ) -> Option<Self> {
        let shape = match shape {
            Shape::Triangle(corners) => {
                let [a, b, c] = corners;
                TouchedShape::Triangle {
                    corners,
                    face: (b - a).cross(c - a),
                }
            }
            Shape::Box(b) => TouchedShape::Box(b),
            Shape::OrientedBox(b) => TouchedShape::OrientedBox(OrientedBox {
                rotation: b.rotation.normalize(),
                ..b
            }),
            _ => return None,
        };
        Some(Self {
            link,
            contact,
            normal,
            shape,
            before,
        })
    }

    /// Whether the contact pushes straight off a face, and not off an edge or a corner.
    #[inline]
    pub fn is_flat(&self) -> bool {
        /// Squared sine of the largest angle to a face that is still f32 rounding (`sin <= 1e-5`).
        const LEAN: f32 = 1e-10;
        match self.shape {
            TouchedShape::Triangle { face, .. } => {
                self.normal.cross(face).length_squared() <= LEAN * face.length_squared()
            }
            TouchedShape::Box(_) => axis_aligned(self.normal, LEAN),
            TouchedShape::OrientedBox(b) => {
                axis_aligned(b.rotation.conjugate() * self.normal, LEAN)
            }
        }
    }

    /// How a face of this surface holds a ball that touches an edge of another obstacle. `None` if
    /// the ball is not over the face, if the edge sticks out of its plane, as that of a floor does
    /// in front of a wall, or if the link is partly through the face, so that its side is in doubt.
    #[inline]
    pub fn hold(&self, ball: &EdgeBall) -> Option<FaceHold> {
        match self.shape {
            TouchedShape::Triangle { corners, face } => {
                hold_triangle(corners, face, self.normal, ball)
            }
            TouchedShape::Box(b) => hold_aabb(b, self.normal, ball),
            TouchedShape::OrientedBox(b) => hold_obb(b, self.normal, ball),
        }
    }
}

/// Whether `normal` aligns with one of the three coordinate axes within `lean` (squared sine).
#[inline]
pub fn axis_aligned(normal: Vec3, lean: f32) -> bool {
    let a = normal.abs();
    let other2 = if a.x >= a.y && a.x >= a.z {
        a.y * a.y + a.z * a.z
    } else if a.y >= a.z {
        a.x * a.x + a.z * a.z
    } else {
        a.x * a.x + a.y * a.y
    };
    other2 <= lean * normal.length_squared()
}

/// How a triangle face holds a ball that touches an edge of another surface.
#[inline]
pub fn hold_triangle(
    corners: [Vec3; 3],
    face: Vec3,
    contact_normal: Vec3,
    ball: &EdgeBall,
) -> Option<FaceHold> {
    let rim = SEAM_RIM * ball.radius;
    let [a, b, c] = corners;
    let inside = [(a, b), (b, c), (c, a)].into_iter().all(|(from, to)| {
        let side = to - from;
        let past = -side.cross(ball.centre - from).dot(face);
        past <= 0.0 || past <= rim * face.length() * side.length()
    });
    if !inside {
        return None;
    }
    let side = face.dot(ball.normal);
    let normal = (face * side.signum()).try_normalize()?;
    let height = (ball.centre - a).dot(normal);
    (0.0..ball.radius).contains(&height).then_some(())?;
    let same_side = (ball.middle - a).dot(normal) > 0.0 && contact_normal.dot(normal) > 0.0;
    (same_side && (ball.point - a).dot(normal) <= rim).then(|| FaceHold {
        point: ball.centre - normal * height,
        normal,
        depth: ball.radius - height,
    })
}

/// How a face of a box in its local frame holds a ball, returning `(axis_index, sign, height)`.
#[inline]
pub fn hold_box_local(
    half: Vec3,
    c: Vec3,
    p: Vec3,
    m: Vec3,
    bn: Vec3,
    un: Vec3,
    radius: f32,
) -> Option<(usize, f32, f32)> {
    /// Minimum alignment of the contact normal with the candidate face normal, filtering
    /// quaternion rotation rounding on orthogonal axes.
    const FACE_DOT: f32 = 1e-3;
    let rim = SEAM_RIM * radius;
    let mut best: Option<(f32, usize, f32, f32)> = None;
    for k in 0..3 {
        let s = bn[k].signum();
        let align = bn[k] * s;
        if align <= FACE_DOT || un[k] * s <= FACE_DOT {
            continue;
        }
        let height = c[k] * s - half[k];
        if !(0.0..radius).contains(&height) {
            continue;
        }
        if m[k] * s - half[k] <= 0.0 || p[k] * s - half[k] > rim {
            continue;
        }
        let i1 = (k + 1) % 3;
        let i2 = (k + 2) % 3;
        if c[i1].abs() > half[i1] + rim || c[i2].abs() > half[i2] + rim {
            continue;
        }
        if best.is_none_or(|(best_align, _, _, _)| align > best_align) {
            best = Some((align, k, s, height));
        }
    }
    best.map(|(_, k, s, height)| (k, s, height))
}

/// How a face of an axis-aligned box holds a ball that touches an edge of another surface.
#[inline]
pub fn hold_aabb(b: Aabb, contact_normal: Vec3, ball: &EdgeBall) -> Option<FaceHold> {
    let (k, s, height) = hold_box_local(
        b.half,
        ball.centre - b.center,
        ball.point - b.center,
        ball.middle - b.center,
        ball.normal,
        contact_normal,
        ball.radius,
    )?;
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let normal = axes[k] * s;
    Some(FaceHold {
        point: ball.centre - normal * height,
        normal,
        depth: ball.radius - height,
    })
}

/// How a face of an oriented box (with unit `rotation`) holds a ball.
#[inline]
pub fn hold_obb(b: OrientedBox, contact_normal: Vec3, ball: &EdgeBall) -> Option<FaceHold> {
    let rot: Quat = b.rotation;
    let inv = rot.conjugate();
    let (k, s, height) = hold_box_local(
        b.half,
        inv * (ball.centre - b.center),
        inv * (ball.point - b.center),
        inv * (ball.middle - b.center),
        inv * ball.normal,
        inv * contact_normal,
        ball.radius,
    )?;
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let normal = rot * (axes[k] * s);
    Some(FaceHold {
        point: ball.centre - normal * height,
        normal,
        depth: ball.radius - height,
    })
}

/// Middle of a link and the radius its contacts with planar obstacles have: a box counts as a
/// capsule.
#[inline]
pub fn core_ball(shape: Shape) -> Option<(Vec3, f32)> {
    match shape {
        Shape::Sphere(sphere) => Some((sphere.center, sphere.radius)),
        Shape::Capsule(capsule) => Some((capsule.center, capsule.radius)),
        Shape::OrientedCapsule(capsule) => Some((capsule.center(), capsule.radius)),
        Shape::OrientedBox(OrientedBox { center, half, .. }) => {
            Some((center, half.min_element().max(1e-4)))
        }
        Shape::Box(b) => Some((b.center, b.half.min_element().max(1e-4))),
        Shape::Triangle(_) => None,
    }
}

impl ArticulatedBody {
    /// Forget the planar surfaces of the last step.
    pub fn clear_touched(&mut self) {
        self.touched.clear();
        self.last_touched.resize(self.links.len(), None);
        self.last_touched.fill(None);
    }

    /// Turn the contacts with seams of a triangle or box floor into contacts with the face under
    /// the link, and drop those that repeat the contact this face has. Edges that stick out of the
    /// floor, and those a link hangs over, stay as they are.
    pub fn flatten_seams(&mut self) {
        /// How far apart two contacts with a face are the same, as a share of the radius.
        const SAME: f32 = 1e-3;
        let mut repeats = false;
        for (edge_idx, edge) in self
            .touched
            .iter()
            .enumerate()
            .filter(|(_, touched)| !touched.is_flat())
        {
            let Some(edge_slot) = edge.contact else {
                continue;
            };
            let contact = self.contacts[edge_slot];
            // add_resting can reuse this slot for a farther face contact.
            // Reconstructing its centre with the old edge normal makes it roll.
            if contact.normal != edge.normal && self.support_only() {
                continue;
            }
            let core = self.shape_scratch[edge.link].and_then(core_ball);
            // An axis that went through the obstacle has no nearest point.
            let Some((middle, radius)) = core.filter(|&(_, radius)| radius > contact.depth) else {
                continue;
            };
            let ball = EdgeBall {
                centre: contact.point + edge.normal * (radius - contact.depth),
                radius,
                point: contact.point,
                normal: edge.normal,
                middle,
            };
            let mut others =
                successors(self.last_touched[edge.link], |&at| self.touched[at].before)
                    .filter(|&at| at != edge_idx)
                    .map(|at| &self.touched[at]);
            let Some(hold) = others.find_map(|under| under.hold(&ball)) else {
                continue;
            };
            let mut plane_pair: [Option<Vec3>; 2] = [None, None];
            let mut repeat = false;
            for (i, known) in self.contacts.iter().enumerate() {
                if i == edge_slot
                    || known.link_a != edge.link
                    || known.link_b.is_some()
                    || known.normal == Vec3::ZERO
                {
                    continue;
                }
                let align = known.normal.dot(hold.normal);
                if align > 1.0 - SAME
                    && known.point.distance_squared(hold.point) <= (SAME * radius).powi(2)
                {
                    repeat = true;
                    break;
                }
                if align > 0.999_99 && (known.point - hold.point).dot(hold.normal).abs() < 1e-4 {
                    if plane_pair[0].is_none() {
                        plane_pair[0] = Some(known.point);
                    } else if plane_pair[1].is_none() {
                        plane_pair[1] = Some(known.point);
                    }
                }
            }
            if !repeat
                && let [Some(p1), Some(p2)] = plane_pair
                && hold
                    .point
                    .distance_squared(p1)
                    .max(hold.point.distance_squared(p2))
                    <= p1.distance_squared(p2)
            {
                repeat = true;
            }
            repeats |= repeat;
            let contact = &mut self.contacts[edge_slot];
            if repeat {
                contact.normal = Vec3::ZERO;
            } else {
                contact.depth = hold.depth;
                (contact.point, contact.normal) = (hold.point, hold.normal);
                (contact.t1, contact.t2) = super::orthonormal_basis(hold.normal);
            }
        }
        if repeats {
            self.contacts.retain(|contact| contact.normal != Vec3::ZERO);
        }
    }

    /// Check the incoming speeds before changing the resting manifold.
    pub fn support_only(&self) -> bool {
        self.contacts.iter().all(|c| {
            let velocity = self.links[c.link_a].velocity_at(c.point) - c.floor_velocity;
            velocity.dot(c.normal) >= -Self::IMPACT_SPEED
        })
    }

    /// Drop speculative (`depth <= 0`) resting ends from adjacent tiles when no contact on that
    /// link touches the same plane (`depth > 0`), matching a single continuous face.
    pub fn prune_unsupported_resting(&mut self) {
        self.prune_resting(None);
    }

    /// On a loaded level floor, a different link can confirm the plane.
    /// Keep the signed gap as the travel allowed before the end is stopped.
    /// Impacts still require an actual touch on the same link.
    pub fn prune_resting(&mut self, support: Option<Vec3>) {
        let support = support.filter(|_| self.support_only());
        let mut drop_any = false;
        for i in 0..self.contacts.len() {
            let ct = self.contacts[i];
            if ct.depth > 0.0 || ct.link_b.is_some() {
                continue;
            }
            let shared = ct.friction > 0.0
                && support.is_some_and(|up| ct.normal.dot(up) >= 1.0 - f32::EPSILON);
            let supported = self.contacts.iter().any(|other| {
                (other.link_a == ct.link_a || shared)
                    && other.link_b.is_none()
                    && other.surface == ct.surface
                    && other.depth > 0.0
                    && other.normal.dot(ct.normal) > 0.999_99
                    && (other.point - ct.point).dot(ct.normal).abs() < 1e-4
            });
            if !supported {
                self.contacts[i].normal = Vec3::ZERO;
                drop_any = true;
            }
        }
        if drop_any {
            self.contacts.retain(|ct| ct.normal != Vec3::ZERO);
        }
    }
}
