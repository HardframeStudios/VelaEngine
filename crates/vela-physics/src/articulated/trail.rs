//! Which side of a triangle a link comes from. A triangle has no inside: a link that ends a tick
//! past it looks as if it had always been there, and would be pushed on through.
use crate::{Aabb, Collider, Contact, Filter, OrientedBox, OrientedCapsule, Shape, SpatialWorld};
use glam::{Quat, Vec3};

/// Way of a link through a tick, as the capsules it starts and ends at.
#[derive(Clone, Copy, Debug)]
pub struct LinkWay {
    pub from: OrientedCapsule,
    pub to: OrientedCapsule,
    /// The farthest a point of the link moved.
    pub length: f32,
}

impl LinkWay {
    #[inline]
    pub fn new(from: Shape, to: Shape) -> Option<Self> {
        let (from, to) = (shape_core(from)?, shape_core(to)?);
        let length = from.a.distance(to.a).max(from.b.distance(to.b));
        Some(Self { from, to, length })
    }

    /// The way as seen from a triangle that moved in the same tick: its start goes along.
    pub fn carried(self, last: [Vec3; 3], now: [Vec3; 3]) -> Self {
        let start =
            carried_point(last, now, self.from.a).zip(carried_point(last, now, self.from.b));
        let Some((a, b)) = start else {
            return self;
        };
        Self {
            from: OrientedCapsule { a, b, ..self.from },
            length: a.distance(self.to.a).max(b.distance(self.to.b)),
            ..self
        }
    }

    /// Contact with a triangle, the point on it, and whether the link went through. One that did
    /// is pushed back to its side.
    #[inline]
    pub fn contact(&self, triangle: [Vec3; 3]) -> Option<(Contact, Vec3, bool)> {
        let (contact, point) = self.to.contact_point(Shape::Triangle(triangle))?;
        if self.to.radius - contact.depth > self.length {
            return Some((contact, point, false));
        }
        self.sided_contact(triangle, contact, point)
    }

    /// [`Self::contact`] of a link that came near enough to go through, given its contact as it
    /// stands.
    pub fn sided_contact(
        &self,
        triangle: [Vec3; 3],
        contact: Contact,
        point: Vec3,
    ) -> Option<(Contact, Vec3, bool)> {
        let (before, now) = (self.from, self.to);
        let [origin, second, third] = triangle;
        let normal = (second - origin).cross(third - origin).try_normalize()?;
        let height = |point: Vec3| (point - origin).dot(normal);
        let mut through: Option<(Contact, Vec3)> = None;
        for (start, end) in [
            (before.a, now.a),
            (before.b, now.b),
            (before.center(), now.center()),
        ] {
            let (above, below) = (height(start), height(end));
            if above == 0.0 || above * below > 0.0 {
                continue;
            }
            let depth = now.radius + below.abs();
            if through.is_none_or(|(deepest, _)| deepest.depth < depth)
                && holds(triangle, normal, start.lerp(end, above / (above - below)))
            {
                let contact = Contact {
                    normal: normal * above.signum(),
                    depth,
                };
                through = Some((contact, end - normal * below));
            }
        }
        if let Some((contact, point)) = through {
            return Some((contact, point, true));
        }
        // Past the plane but not through this triangle: its neighbour, if any, pushes back.
        let side = contact.normal.dot(normal);
        if side != 0.0 {
            let axis = now.b - now.a;
            let along = (point - now.a).dot(axis) / axis.length_squared().max(f32::MIN_POSITIVE);
            let start = before.a.lerp(before.b, along.clamp(0.0, 1.0));
            if height(start) * side < 0.0 {
                return None;
            }
        }
        Some((contact, point, false))
    }
}

/// Whether a body stands where the last step left it. The pose is computed anew since, so its last
/// digits may differ. Farther off it was put there by hand.
#[inline]
pub fn same_pose(last: (Vec3, Quat), now: (Vec3, Quat)) -> bool {
    /// Farthest the poses may be apart, in metres and as `1 - |cos(angle / 2)|`.
    const NEAR: (f32, f32) = (1e-3, 1e-5);
    last.0.distance_squared(now.0) <= NEAR.0 * NEAR.0 && last.1.dot(now.1).abs() >= 1.0 - NEAR.1
}

/// Bounds of two boxes.
#[inline]
pub fn joined_bounds(a: Aabb, b: Aabb) -> Aabb {
    let low = (a.center - a.half).min(b.center - b.half);
    let high = (a.center + a.half).max(b.center + b.half);
    Aabb {
        center: (low + high) * 0.5,
        half: (high - low) * 0.5,
    }
}

/// The capsule that stands for a shape against triangles: a box is one along its longest side.
#[inline]
pub fn shape_core(shape: Shape) -> Option<OrientedCapsule> {
    match shape {
        Shape::Sphere(sphere) => Some(sphere.into()),
        Shape::Capsule(capsule) => Some(capsule.into()),
        Shape::OrientedCapsule(capsule) => Some(capsule),
        Shape::OrientedBox(b) => {
            let radius = b.half.min_element();
            let h = (b.half - Vec3::splat(radius)).max(Vec3::ZERO);
            let axis = if h.x >= h.y && h.x >= h.z {
                Vec3::X * h.x
            } else if h.y >= h.z {
                Vec3::Y * h.y
            } else {
                Vec3::Z * h.z
            };
            let half = b.rotation.normalize() * axis;
            Some(OrientedCapsule::new(
                b.center - half,
                b.center + half,
                radius.max(1e-4),
            ))
        }
        Shape::Box(b) => shape_core(Shape::OrientedBox(OrientedBox::from_aabb(
            b,
            Quat::IDENTITY,
        ))),
        Shape::Triangle(_) => None,
    }
}

/// A triangle that a link touched, and where it is a tick later.
#[derive(Clone, Copy, Debug)]
pub struct FloorMove {
    /// [`crate::Collider::id`] of the triangle.
    pub id: u32,
    /// Its place in [`SpatialWorld::colliders`]; `None` in [`SpatialWorld::dynamic`].
    pub index: Option<usize>,
    pub last: [Vec3; 3],
    pub now: [Vec3; 3],
    /// The farthest a corner may have moved, squared: half the shortest edge. Farther off it is a
    /// neighbour, for all triangles of an object may share its id. Less once the triangle is found.
    pub reach: f32,
}

impl FloorMove {
    /// A triangle that has not moved.
    pub fn still(id: u32, index: Option<usize>, triangle: [Vec3; 3]) -> Self {
        let [a, b, c] = triangle;
        let edge = (a.distance_squared(b))
            .min(b.distance_squared(c))
            .min(c.distance_squared(a));
        Self {
            id,
            index,
            last: triangle,
            now: triangle,
            reach: edge * 0.25,
        }
    }

    #[inline]
    pub fn moved(&self) -> bool {
        self.now != self.last
    }

    /// Take `col` for this triangle if it is the nearest one so far.
    #[inline]
    pub fn follow(&mut self, col: &Collider) {
        if let Shape::Triangle(now) = col.shape
            && col.id == self.id
        {
            let far = (self.last.iter().zip(now))
                .fold(0.0f32, |far, (from, to)| far.max(from.distance_squared(to)));
            if far < self.reach {
                (self.now, self.reach) = (now, far);
            }
        }
    }
}

/// Find where the triangles touched in the last tick are now. Returns how far they went at most
/// along each axis, down and up: a link they passed is that far from them. `rebuilt` tells that
/// [`SpatialWorld::colliders`] may have changed since.
pub fn follow_floors(
    world: &SpatialWorld,
    filter: Filter,
    rebuilt: bool,
    floors: &mut [FloorMove],
) -> [Vec3; 2] {
    let mut area: Option<Aabb> = None;
    for floor in floors.iter_mut() {
        // Most floors stand still: look first where the triangle was in the list.
        let stands = floor.index.is_some_and(|index| {
            !rebuilt
                || world.colliders.get(index).is_some_and(|col| {
                    col.id == floor.id
                        && matches!(col.shape, Shape::Triangle(now) if now == floor.last)
                })
        });
        if stands {
            floor.reach = 0.0;
        } else if rebuilt {
            let bounds = Shape::Triangle(floor.last).bounds();
            let around = Aabb {
                half: bounds.half + Vec3::splat(floor.reach.sqrt()),
                ..bounds
            };
            area = Some(area.map_or(around, |area| joined_bounds(area, around)));
        } else {
            for col in world.dynamic.iter().filter(|col| filter.accepts(col)) {
                floor.follow(col);
            }
        }
    }
    if let Some(area) = area {
        world.query(area, filter, |col| {
            for floor in floors.iter_mut() {
                floor.follow(col);
            }
        });
    }
    let shifts = (floors.iter().filter(|floor| floor.moved()))
        .flat_map(|floor| (floor.now.iter().zip(floor.last)).map(|(&now, last)| now - last));
    shifts.fold([Vec3::ZERO; 2], |[low, high], shift| {
        [low.min(shift), high.max(shift)]
    })
}

/// How a triangle moved since the last tick, if that is known from those touched then.
pub fn floor_move(floors: &[FloorMove], id: u32, triangle: [Vec3; 3]) -> Option<&FloorMove> {
    let exact = floors
        .iter()
        .find(|floor| floor.id == id && floor.now == triangle);
    exact.or_else(|| {
        let joins = |floor: &&FloorMove| floor.now.iter().any(|corner| triangle.contains(corner));
        floors.iter().filter(|floor| floor.moved()).find(joins)
    })
}

/// Where a point goes with a triangle that moves: it keeps its place over the edges and its height.
pub fn carried_point(last: [Vec3; 3], now: [Vec3; 3], point: Vec3) -> Option<Vec3> {
    let edges = |[a, b, c]: [Vec3; 3]| (b - a, c - a);
    let ((e1, e2), (to1, to2)) = (edges(last), edges(now));
    let normal = e1.cross(e2);
    let area = normal.length_squared();
    let up = to1.cross(to2).try_normalize()?;
    if area <= f32::MIN_POSITIVE {
        return None;
    }
    let from = point - last[0];
    let (u, v) = (
        from.cross(e2).dot(normal) / area,
        e1.cross(from).dot(normal) / area,
    );
    Some(now[0] + to1 * u + to2 * v + up * (from.dot(normal) / area.sqrt()))
}

/// Whether a point of the plane of a triangle lies in it. Neighbours leave no gap between them.
#[inline]
pub fn holds([a, b, c]: [Vec3; 3], normal: Vec3, point: Vec3) -> bool {
    /// Width of the rim that counts as inside, as a share of an edge.
    const RIM: f32 = 1e-4;
    [(a, b), (b, c), (c, a)].into_iter().all(|(from, to)| {
        let edge = to - from;
        edge.cross(point - from).dot(normal) >= -RIM * edge.length_squared()
    })
}
