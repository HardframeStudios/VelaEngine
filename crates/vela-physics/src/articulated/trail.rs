//! Which side of a triangle a link comes from, and how the floors under it move. A triangle has no
//! inside: a link that ends a tick past it looks as if it had always been there, and would be
//! pushed on through.
use super::{Link, solver::shape_contact_point};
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

    /// The way if it ended farther by `shift`.
    pub fn ending(self, shift: Vec3) -> Self {
        let to = OrientedCapsule {
            a: self.to.a + shift,
            b: self.to.b + shift,
            ..self.to
        };
        let length = (self.from.a.distance(to.a)).max(self.from.b.distance(to.b));
        Self { to, length, ..self }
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

/// Speed in m/s from which a link looks ahead for floors, if the body lies on one that stands.
pub const FAST: f32 = 0.5;
/// Fastest floor in m/s that a body in the air, or on a floor that moves, sees coming.
pub const RISE: f32 = 5.0;
/// How many ticks ahead a link looks: a floor has to be seen in two to tell how it moves.
pub const AHEAD: f32 = 3.0;
/// How many floors a body remembers beside those it touches, the nearest first.
pub const NEAR: usize = 64;

/// Whether a link moves faster than [`FAST`].
#[inline]
pub fn is_fast(link: &Link) -> bool {
    link.world_vel.lin.length_squared() > FAST * FAST
}

/// Where a link goes in the next [`AHEAD`] ticks, with how far a floor may come towards it by then:
/// at up to [`RISE`] if the body is `loose`, in the air or on a floor that moves, or else at the
/// speed of the link.
#[inline]
pub fn look_ahead(link: &Link, bounds: Aabb, loose: bool, dt: f32) -> (Aabb, f32) {
    let ahead = Aabb {
        center: bounds.center + Vec3::from(link.world_vel.lin) * (dt * AHEAD),
        ..bounds
    };
    let speed = link.world_vel.lin.length();
    let rise = if loose { RISE } else { speed };
    (joined_bounds(bounds, ahead), rise * dt * AHEAD)
}

/// Note a floor for the next tick. `known` is what the last tick knew of it, `share` the part of
/// its way that it took the link along. One that is only near is noted once.
#[inline]
pub fn remember(
    floors: &mut Vec<FloorMove>,
    (col, index): (&Collider, Option<usize>),
    touched: bool,
    known: Option<&FloorMove>,
    share: f32,
) {
    let Some(now) = floor_corners(col.shape) else {
        return;
    };
    let once = !touched || !matches!(col.shape, Shape::Triangle(_));
    if once && (floors.iter()).any(|floor| floor.id == col.id && floor.now == now) {
        return;
    }
    let still = FloorMove::still(col.id, index, now);
    floors.push(known.map_or(still, |known| FloorMove {
        before: known.back(now),
        share,
        ..still
    }));
}

/// Note the floors up to `margin` from `path`, to know how they move before a link touches them: the
/// [`NEAR`] nearest. `at` is where the body is; `known` and `sure` are as in [`floor_move`]. Returns
/// whether all of them fit.
pub fn note_near(
    world: &SpatialWorld,
    filter: Filter,
    (path, margin): (Aabb, f32),
    (at, known, sure): (Vec3, &[FloorMove], bool),
    floors: &mut Vec<FloorMove>,
) -> bool {
    let touched = floors.len();
    let mut gaps = [0.0f32; NEAR];
    let mut farthest = None;
    let mut all = true;
    let area = Aabb {
        half: path.half + Vec3::splat(margin),
        ..path
    };
    world.query(area, filter, |col| {
        let bounds = col.shape.bounds();
        let gap = (bounds.center - path.center).abs() - bounds.half - path.half;
        let gap = gap.max(Vec3::ZERO).length_squared();
        let noted = floors.len();
        let mut place = noted - touched;
        if place == NEAR {
            if all {
                // One that is no floor, or that a link touches, needs no place.
                let Some(now) = floor_corners(col.shape) else {
                    return;
                };
                if (floors.iter()).any(|floor| floor.id == col.id && floor.now == now) {
                    return;
                }
                all = false;
            }
            // Full: the farthest one gives way.
            let far = farthest.unwrap_or_else(|| {
                (gaps.iter().enumerate())
                    .fold(0, |far, (i, &gap)| if gap > gaps[far] { i } else { far })
            });
            farthest = Some(far);
            if gap >= gaps[far] {
                return;
            }
            place = far;
        }
        let index = world.colliders.element_offset(col);
        remember(floors, (col, index), false, None, 0.0);
        if floors.len() > noted {
            gaps[place] = gap;
            farthest = None;
            if touched + place < noted {
                floors.swap_remove(touched + place);
            }
        }
    });
    if known.iter().any(FloorMove::restless) {
        for floor in &mut floors[touched..] {
            let known = floor_move(known, sure, floor.id, floor.now);
            if let Some(known) = known.filter(|known| known.restless()) {
                (floor.before, floor.share) = (known.back(floor.now), known.stride(at).1);
            }
        }
    }
    all
}

/// A triangle or box that a link touched or came near, and where it is a tick later.
#[derive(Clone, Copy, Debug)]
pub struct FloorMove {
    /// [`crate::Collider::id`] of the floor.
    pub id: u32,
    /// Its place in [`SpatialWorld::colliders`]; `None` in [`SpatialWorld::dynamic`].
    pub index: Option<usize>,
    /// Its corners ([`floor_corners`]) two ticks ago, in the last tick and now.
    pub before: [Vec3; 3],
    pub last: [Vec3; 3],
    pub now: [Vec3; 3],
    /// Share of the way from `before` to `last` that a link on it went along, 0 to 1.
    pub share: f32,
    /// The farthest a corner may have moved, squared: half the shortest edge. Farther off it is a
    /// neighbour, for all triangles of an object may share its id. Less once the triangle is found.
    pub reach: f32,
}

impl FloorMove {
    /// A floor that has not moved.
    pub fn still(id: u32, index: Option<usize>, corners: [Vec3; 3]) -> Self {
        let [a, b, c] = corners;
        let edge = (a.distance_squared(b))
            .min(b.distance_squared(c))
            .min(c.distance_squared(a));
        Self {
            id,
            index,
            before: corners,
            last: corners,
            now: corners,
            share: 0.0,
            reach: edge * 0.25,
        }
    }

    #[inline]
    pub fn moved(&self) -> bool {
        self.now != self.last
    }

    /// Whether it moved in this tick or the last one.
    #[inline]
    pub fn restless(&self) -> bool {
        self.moved() || self.last != self.before
    }

    /// Where corners that move with this floor were in the last tick.
    pub fn back(&self, corners: [Vec3; 3]) -> [Vec3; 3] {
        if corners == self.now {
            return self.last;
        }
        corners.map(|corner| carried_point(self.now, self.last, corner).unwrap_or(corner))
    }

    /// The same floor for the next tick, for a body at `at` that hopped off it.
    pub fn followed(&self, at: Vec3) -> Self {
        Self {
            before: self.last,
            share: self.stride(at).1,
            ..Self::still(self.id, None, self.now)
        }
    }

    /// Displacement of a point on the floor, from the last pose to the current one.
    #[inline]
    pub fn displacement(&self, point: Vec3) -> Vec3 {
        floor_step(self.last, self.now, point)
    }

    /// How far it goes in this tick at a point, and which share of that it went in the last tick
    /// too: 1 for a floor that travels, 0 for one that jumps.
    pub fn stride(&self, at: Vec3) -> (Vec3, f32) {
        if !self.moved() {
            return (Vec3::ZERO, 1.0);
        }
        let shift = self.displacement(at);
        let before = -floor_step(self.last, self.before, at);
        let share = before.dot(shift) / shift.length_squared().max(f32::MIN_POSITIVE);
        (shift, share.clamp(0.0, 1.0))
    }

    /// Take `col` for this triangle if it is the nearest one so far.
    #[inline]
    pub fn follow(&mut self, col: &Collider) {
        if col.id == self.id
            && let Some(now) = floor_corners(col.shape)
        {
            let far = (self.last.iter().zip(now))
                .fold(0.0f32, |far, (from, to)| far.max(from.distance_squared(to)));
            if far < self.reach {
                (self.now, self.reach) = (now, far);
            }
        }
    }

    /// A step across the plane can exceed half an edge without reaching a neighbour.
    /// Keep all three vertices in the same columns and prefer a closer match.
    pub fn follow_lift(&mut self, col: &Collider) {
        if col.id != self.id {
            return;
        }
        let Shape::Triangle(now) = col.shape else {
            return;
        };
        let [a, b, c] = self.last;
        let delta = now[0] - a;
        if now[1] - b != delta || now[2] - c != delta {
            return;
        }
        let normal = (b - a).cross(c - a);
        if normal != Vec3::ZERO && normal.cross(delta) == Vec3::ZERO {
            let far = delta.length_squared();
            if !self.moved() || far < self.reach {
                (self.now, self.reach) = (now, far);
            }
        }
    }
}

/// Find where the floors known from the last tick are now. Returns how far they went at most in one
/// tick along each axis, down and up: a link they passed is that far from them. `rebuilt` tells that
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
        // A replacement world can have the same epoch with this floor in its dynamic list.
        let stands = floor.index.is_some_and(|index| {
            world.colliders.get(index).is_some_and(|col| {
                col.id == floor.id && floor_corners(col.shape) == Some(floor.last)
            })
        });
        if stands {
            floor.reach = 0.0;
        } else if rebuilt || floor.index.is_some() {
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
    // The local search comes first, even when a mesh reuses an id across layers.
    for floor in floors.iter_mut().filter(|f| f.reach > 0.0 && !f.moved()) {
        // A rebuild can reorder the triangles. For an axis-aligned lift only the
        // column through the old face can contain its translated counterpart.
        let [a, b, c] = floor.last;
        let axis = a.cmpeq(b) & a.cmpeq(c);
        if (rebuilt || floor.index.is_some()) && axis.any() {
            let middle = (a + b + c) / 3.0;
            let column =
                [f32::MIN, f32::MAX].map(|end| Vec3::select(axis, Vec3::splat(end), middle));
            world.query_limits(column, filter, |col| floor.follow_lift(col));
            continue;
        }
        if let Some(col) = floor.index.and_then(|i| world.colliders.get(i))
            && filter.accepts(col)
        {
            floor.follow_lift(col);
        }
        for col in world.dynamic.iter().filter(|col| filter.accepts(col)) {
            floor.follow_lift(col);
        }
    }
    let shifts = (floors.iter().filter(|floor| floor.restless())).flat_map(|floor| {
        let corners = floor.before.iter().zip(floor.last).zip(floor.now);
        corners.flat_map(|((&before, last), now)| [last - before, now - last])
    });
    shifts.fold([Vec3::ZERO; 2], |[low, high], shift| {
        [low.min(shift), high.max(shift)]
    })
}

/// How a link meets a floor that moves.
#[derive(Clone, Copy, Debug)]
pub struct Ride {
    /// How far the floor takes the link along in this tick.
    pub taken: Vec3,
    /// See [`FloorMove::share`].
    pub share: f32,
    pub touch: Option<LinkTouch>,
}

/// Contact of a link with a collider.
#[derive(Clone, Copy, Debug)]
pub struct LinkTouch {
    pub contact: Contact,
    pub point: Vec3,
    /// The link as a capsule.
    pub core: Option<OrientedCapsule>,
    /// Where the link came from if it went through a triangle.
    pub through: Option<OrientedCapsule>,
}

impl LinkTouch {
    /// Contact of a link with a shape, which `way` leads to if it is a triangle.
    #[inline(always)]
    pub fn find(shape: Shape, link: Shape, way: Option<LinkWay>) -> Option<Self> {
        if let Shape::Triangle(triangle) = shape {
            let way = way?;
            let (contact, point, through) = way.contact(triangle)?;
            return Some(Self {
                contact,
                point,
                core: Some(way.to),
                through: through.then_some(way.from),
            });
        }
        let (contact, point) = shape_contact_point(link, shape)?;
        Some(Self {
            contact,
            point,
            core: shape_core(link),
            through: None,
        })
    }
}

impl FloorMove {
    /// Contact of a link at `at` with this floor, which has the given shape now. The link meets it
    /// where both were before the tick, and has to keep up with it from there. A floor takes the
    /// link along only as far as it went in the last tick too, unless it goes away: one that jumps
    /// pushes the link out, and does not throw it.
    #[inline(never)]
    pub fn ride(&self, shape: Shape, link: Shape, at: Vec3, way: Option<LinkWay>) -> Ride {
        /// Smallest sine of the angle to the surface at which a floor goes away.
        const AWAY: f32 = 1e-3;
        let way = way.map(|way| self.seen(way));
        let touch = |taken: Vec3| {
            let way = way.map(|way| way.ending(taken));
            let touch = LinkTouch::find(shape, shifted(link, taken), way)?;
            Some(LinkTouch {
                point: touch.point - taken,
                ..touch
            })
        };
        let (shift, share) = self.stride(at);
        let along = touch(shift);
        let away = along
            .or_else(|| touch(Vec3::ZERO))
            .is_some_and(|touch| shift.dot(touch.contact.normal) < -AWAY * shift.length());
        if away || share == 1.0 {
            return Ride {
                taken: shift,
                share: 1.0,
                touch: along,
            };
        }
        let taken = shift * share;
        Ride {
            taken,
            share,
            touch: touch(taken),
        }
    }

    /// The way of a link as seen from this floor where it is now: the start goes along.
    pub fn seen(&self, way: LinkWay) -> LinkWay {
        let start = |point: Vec3| {
            let went = carried_point(self.before, self.last, point).unwrap_or(point) - point;
            point + went * self.share
        };
        let way = if self.last == self.before {
            way
        } else {
            LinkWay {
                from: OrientedCapsule {
                    a: start(way.from.a),
                    b: start(way.from.b),
                    ..way.from
                },
                ..way
            }
        };
        if self.moved() {
            way.carried(self.last, self.now)
        } else {
            way.ending(Vec3::ZERO)
        }
    }
}

/// Three corners that tell where a floor is: those of a triangle, or of the widest face of a box.
/// `None` for round shapes.
#[inline]
pub fn floor_corners(shape: Shape) -> Option<[Vec3; 3]> {
    let (center, half, rotation) = match shape {
        Shape::Triangle(corners) => return Some(corners),
        Shape::Box(b) => (b.center, b.half, None),
        Shape::OrientedBox(b) => (b.center, b.half, Some(b.rotation)),
        _ => return None,
    };
    let (e1, e2) = if half.x <= half.y && half.x <= half.z {
        (Vec3::Y * half.y, Vec3::Z * half.z)
    } else if half.y <= half.z {
        (Vec3::Z * half.z, Vec3::X * half.x)
    } else {
        (Vec3::X * half.x, Vec3::Y * half.y)
    };
    let (e1, e2) = rotation.map_or((e1, e2), |turn| (turn * e1, turn * e2));
    Some([center - e1 - e2, center + e1 - e2, center - e1 + e2])
}

/// A shape moved by `shift`.
pub fn shifted(shape: Shape, shift: Vec3) -> Shape {
    let aabb = |b: Aabb| Aabb {
        center: b.center + shift,
        ..b
    };
    match shape {
        Shape::Box(b) => Shape::Box(aabb(b)),
        Shape::OrientedBox(b) => Shape::OrientedBox(OrientedBox {
            center: b.center + shift,
            ..b
        }),
        Shape::Triangle(corners) => Shape::Triangle(corners.map(|corner| corner + shift)),
        round => shape_core(round).map_or(round, |core| {
            Shape::OrientedCapsule(OrientedCapsule::new(
                core.a + shift,
                core.b + shift,
                core.radius,
            ))
        }),
    }
}

/// How a floor moved since the last tick. One that is not known goes along with the nearest known
/// one. If the body is `sure` to have noted all floors near it, only with one that moves and shares
/// a corner with it: a lift does not take the ground beside it along.
pub fn floor_move(
    floors: &[FloorMove],
    sure: bool,
    id: u32,
    corners: [Vec3; 3],
) -> Option<&FloorMove> {
    let exact = floors
        .iter()
        .find(|floor| floor.id == id && floor.now == corners);
    if exact.is_some() {
        return exact;
    }
    // Of two that touch it the one that moves counts: the other may be a neighbour it left.
    let mut moving = floors.iter().filter(|floor| floor.restless());
    let joined = moving.find(|floor| floor.now.iter().any(|corner| corners.contains(corner)));
    if sure || joined.is_some() {
        return joined;
    }
    let apart = |floor: &FloorMove| {
        let pairs = (floor.now.iter())
            .flat_map(|&from| corners.iter().map(move |&to| from.distance_squared(to)));
        pairs.fold(f32::MAX, f32::min)
    };
    (floors.iter().map(|floor| (apart(floor), floor)))
        .min_by(|(a, one), (b, other)| a.total_cmp(b).then(other.restless().cmp(&one.restless())))
        .map(|(_, floor)| floor)
}

/// Where a triangle was in the last tick, if it is among those touched then. All triangles of an
/// object may share its id, so it is the nearest one, and none if a corner is farther off than
/// half the shortest edge: that is a neighbour.
pub fn last_place(floors: &[(u32, [Vec3; 3])], id: u32, triangle: [Vec3; 3]) -> Option<[Vec3; 3]> {
    let [a, b, c] = triangle;
    let edge = (a.distance_squared(b))
        .min(b.distance_squared(c))
        .min(c.distance_squared(a));
    let mut nearest = (edge * 0.25, None);
    for &(_, last) in floors.iter().filter(|floor| floor.0 == id) {
        let moved = (last.iter().zip(triangle))
            .fold(0.0f32, |far, (from, to)| far.max(from.distance_squared(to)));
        if moved < nearest.0 {
            nearest = (moved, Some(last));
        }
    }
    nearest.1
}

/// A translation needs no basis change. Subtracting two reconstructed positions
/// would turn their rounding error into a small extra surface velocity.
#[inline]
pub fn floor_step(last: [Vec3; 3], now: [Vec3; 3], at: Vec3) -> Vec3 {
    let delta = now[0] - last[0];
    if now[1] - last[1] == delta && now[2] - last[2] == delta {
        delta
    } else {
        carried_point(last, now, at).map_or(Vec3::ZERO, |to| to - at)
    }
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
