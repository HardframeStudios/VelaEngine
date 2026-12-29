//! Contacts that come only from how a floor is cut into triangles. The triangle next to the one a
//! link lies on is nearest at their common edge, and from there it would push the link aside.
use super::ArticulatedBody;
use crate::{OrientedBox, Shape};
use glam::Vec3;
use std::iter::successors;

/// A triangle of the world and the contact a link made with it.
#[derive(Clone, Copy, Debug)]
pub struct TouchedTriangle {
    pub link: usize,
    /// Index of the contact in [`ArticulatedBody::contacts`].
    pub contact: usize,
    /// Normal of the contact.
    pub normal: Vec3,
    pub corners: [Vec3; 3],
    /// Normal of the triangle, as long as twice its area.
    pub face: Vec3,
    /// Index in [`ArticulatedBody::touched`] of the triangle this link touched before.
    pub before: Option<usize>,
}

/// The part of a link that is nearest to the edge of a triangle: a ball that touches it.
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

impl TouchedTriangle {
    /// Whether the contact pushes straight off the face, and not off an edge or a corner.
    #[inline]
    pub fn is_flat(&self) -> bool {
        /// Squared sine of the largest angle to the face that is still rounding.
        const LEAN: f32 = 2e-6;
        self.normal.cross(self.face).length_squared() <= LEAN * self.face.length_squared()
    }

    /// How this face holds a ball that touches an edge of another triangle. `None` if the ball is
    /// not over the face, if the edge sticks out of its plane, as that of a floor does in front of
    /// a wall, or if the link is partly through the face, so that its side is in doubt.
    #[inline]
    pub fn hold(&self, ball: &EdgeBall) -> Option<FaceHold> {
        /// How far outside or above the face still counts as on it, as a share of the radius.
        /// Neighbours leave no gap between them.
        const RIM: f32 = 1e-3;
        let rim = RIM * ball.radius;
        let [a, b, c] = self.corners;
        let inside = [(a, b), (b, c), (c, a)].into_iter().all(|(from, to)| {
            let side = to - from;
            let past = -side.cross(ball.centre - from).dot(self.face);
            past <= 0.0 || past <= rim * self.face.length() * side.length()
        });
        if !inside {
            return None;
        }
        let side = self.face.dot(ball.normal);
        let normal = (self.face * side.signum()).try_normalize()?;
        let height = (ball.centre - a).dot(normal);
        (0.0..ball.radius).contains(&height).then_some(())?;
        let same_side = (ball.middle - a).dot(normal) > 0.0 && self.normal.dot(normal) > 0.0;
        (same_side && (ball.point - a).dot(normal) <= rim).then(|| FaceHold {
            point: ball.centre - normal * height,
            normal,
            depth: ball.radius - height,
        })
    }
}

/// Middle of a link and the radius its contacts with triangles have: a box counts as a capsule.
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
    /// Forget the triangles of the last step.
    pub fn clear_touched(&mut self) {
        self.touched.clear();
        self.last_touched.fill(None);
    }

    /// Turn the contacts with seams of a floor into contacts with the face under the link, and
    /// drop those that repeat the contact this face has. Edges that stick out of the floor, and
    /// those a link hangs over, stay as they are.
    pub fn flatten_seams(&mut self) {
        /// How far apart two contacts with a face are the same, as a share of the radius.
        const SAME: f32 = 1e-3;
        let mut repeats = false;
        for edge in self.touched.iter().filter(|touched| !touched.is_flat()) {
            let contact = self.contacts[edge.contact];
            let core = self.shape_scratch[edge.link].and_then(core_ball);
            // An axis that went through the triangle has no nearest point.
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
                    .map(|at| &self.touched[at]);
            let Some((hold, under)) = others.find_map(|under| Some((under.hold(&ball)?, under)))
            else {
                continue;
            };
            let known = self.contacts[under.contact];
            let apart = known.point.distance_squared(hold.point);
            let repeat = under.contact != edge.contact
                && known.depth > 0.0
                && known.normal.dot(hold.normal) > 1.0 - SAME
                && apart <= (SAME * radius).powi(2);
            repeats |= repeat;
            let contact = &mut self.contacts[edge.contact];
            contact.depth = if repeat { 0.0 } else { hold.depth };
            (contact.point, contact.normal) = (hold.point, hold.normal);
            (contact.t1, contact.t2) = super::orthonormal_basis(hold.normal);
        }
        if repeats {
            self.contacts.retain(|contact| contact.depth > 0.0);
        }
    }
}
