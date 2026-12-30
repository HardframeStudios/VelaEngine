//! Contact collection (`SpatialWorld::query_batch`), 3×3 Coulomb friction PGS solver,
//! and pose integration for [`super::ArticulatedBody`].
use super::{
    ArticulatedBody, ArticulatedContact, FloorMove, JointKind, JointLimits, LinkTouch, LinkWay,
    Ride, SpatialMat, SpatialVec, add_resting, floor_corners, floor_move, follow_floors, is_fast,
    joined_bounds, look_ahead, note_near, remember, same_pose, shape_core,
};
use crate::{Aabb, Filter, OrientedBox, OrientedCapsule, Shape, SpatialWorld};
use glam::{Mat3, Mat3A, Quat, Vec3, Vec3A};

/// Whether contacts that push with the impulse `push`, and hold with up to `grip` of friction, can
/// carry a body: it slides down a steeper slope, and a wall or a ceiling carries nothing.
#[inline]
pub fn carries(push: Vec3, grip: f32, up: Vec3) -> bool {
    /// Slope that counts as level even without friction, for rounding.
    const LEVEL: f32 = 1e-3;
    let height = push.dot(up);
    let aside = (push - up * height).length();
    height > 0.0 && aside <= height * (grip / push.length() + LEVEL)
}

impl super::Link {
    /// World velocity of a point of the link.
    pub fn velocity_at(&self, world_point: Vec3) -> Vec3 {
        let r = glam::Vec3A::from(world_point - self.world_pos);
        Vec3::from(self.world_vel.lin + self.world_vel.ang.cross(r))
    }
}

impl ArticulatedContact {
    /// A contact of the links `pair`, or of one with the world, before it is solved. `rub` is the
    /// friction and the restitution.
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
/// stay: a floor of many triangles then holds a link as one face does.
pub fn add_resting(contacts: &mut Vec<ArticulatedContact>, new: ArticulatedContact) {
    /// Farthest a point may be off the plane, and smallest cosine between the normals.
    const PLANE: (f32, f32) = (1e-4, 0.999_99);
    let mut same = contacts.iter_mut().filter(|old| {
        (old.link_a, old.link_b, old.surface) == (new.link_a, None, new.surface)
            && old.normal.dot(new.normal) > PLANE.1
            && (old.point - new.point).dot(new.normal).abs() < PLANE.0
    });
    if let (Some(one), Some(two)) = (same.next(), same.next()) {
        let length = one.point.distance_squared(two.point);
        let (near, far) = (
            new.point.distance_squared(one.point),
            new.point.distance_squared(two.point),
        );
        if near.max(far) > length {
            *(if near < far { one } else { two }) = new;
        }
    } else {
        contacts.push(new);
    }
}

impl ArticulatedBody {
    /// One batched query. In a still world no link needs a transformation into floor axes.
    pub fn gather_contacts<const MOVING: bool>(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        dt: f32,
    ) {
        self.collect_contacts::<MOVING>(world, filter, dt, None);
    }

    /// Collect contacts, optionally continuing support on a stationary floor.
    pub fn collect_contacts<const MOVING: bool>(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        dt: f32,
        support: Option<Vec3>,
    ) {
        self.clear_touched();
        // An empty world has no candidates to pack into query packets.
        if world.colliders.is_empty() && world.dynamic.is_empty() {
            return;
        }
        let contacts = &mut self.contacts;
        let touched = &mut self.touched;
        let last_touched = &mut self.last_touched;
        let shapes = &self.shape_scratch;
        let links = &self.links;
        let gravity = Vec3::from_array(self.config.gravity);
        let from_shapes = &self.from_shapes;
        let crossed = &mut self.crossed;
        let triangles = &mut self.floors;
        let floors = &mut self.floor_moves;
        let last_floors = &self.last_floor_moves;
        let sure = self.looked;
        let mut way: (usize, Option<LinkWay>) = (usize::MAX, None);
        let mut has_tilted = false;
        let mut has_speculative = false;
        world.query_batch(&self.sweep_scratch, filter, |li, col, _leaf_bounds| {
            let Some(link_shape) = shapes[li] else {
                return;
            };
            let triangle = match col.shape {
                Shape::Triangle(triangle) => Some(triangle),
                _ => None,
            };
            if triangle.is_some() && way.0 != li {
                let from = from_shapes[li].unwrap_or(link_shape);
                way = (li, LinkWay::new(from, link_shape));
            }
            let way = triangle.and(way.1);
            let floor = if MOVING {
                (floor_corners(col.shape))
                    .and_then(|now| floor_move(last_floors, sure, col.id, now))
                    .filter(|floor| floor.restless())
            } else {
                None
            };
            let ride = if let Some(floor) = floor {
                floor.ride(col.shape, link_shape, links[li].world_pos, way)
            } else {
                Ride {
                    taken: Vec3::ZERO,
                    share: 0.0,
                    touch: LinkTouch::find(col.shape, link_shape, way),
                }
            };
            let taken = ride.taken;
            let Some(LinkTouch {
                contact: ct,
                point: pt,
                core,
                through,
            }) = ride.touch
            else {
                return;
            };
            if let Some(from) = through {
                let from = Shape::OrientedCapsule(OrientedCapsule {
                    a: from.a - taken,
                    b: from.b - taken,
                    ..from
                });
                match crossed.iter_mut().find(|(link, _)| *link == li) {
                    Some(link) => link.1 = from,
                    None => crossed.push((li, from)),
                }
            }
            // The ends of a link on a rotating floor can see different velocities.
            let velocity = |pt| {
                floor.map_or(Vec3::ZERO, |floor| {
                    floor.displacement(pt) * (ride.share / dt)
                })
            };
            let cap_core = if through.is_some() {
                None
            } else {
                core.filter(|core| core.a != core.b)
            };
            // Count an end still above the face if its motion (including this tick's gravity)
            // brings it onto the face within `dt`, preventing first-tick single-end rocking.
            let arrives = |&(ct, pt): &(crate::Contact, Vec3)| {
                if ct.depth > 0.0 {
                    return true;
                }
                let v_n = (links[li].velocity_at(pt) - velocity(pt)).dot(ct.normal);
                let g_n = gravity.dot(ct.normal);
                ct.depth > (v_n + 0.5 * g_n * dt) * dt
            };
            if ct.depth <= 0.0 && (cap_core.is_none() || !arrives(&(ct, pt))) {
                return;
            }
            if ct.depth > 0.0 {
                let index = world.colliders.element_offset(col);
                if let Some(corners) = triangle {
                    triangles.push((col.id, corners));
                }
                remember(floors, (col, index), true, floor, ride.share);
            }
            let rub = (links[li].friction, links[li].restitution);
            let touch = |(ct, pt)| ArticulatedContact {
                floor_velocity: velocity(pt),
                ..ArticulatedContact::new((li, None), ct, pt, rub, col.surface)
            };
            let ends = cap_core
                .map_or([None; 2], |core| core.resting_ends(col.shape, ct))
                .map(|end| end.map(|(ct, pt)| (ct, pt - taken)).filter(arrives));
            if ends.iter().all(Option::is_none) {
                if ct.depth <= 0.0 {
                    return;
                }
                contacts.push(touch((ct, pt)));
                if (!MOVING || taken == Vec3::ZERO)
                    && let Some(surface) = super::TouchedSurface::from_shape(
                        li,
                        Some(contacts.len() - 1),
                        ct.normal,
                        col.shape,
                        last_touched[li],
                    )
                {
                    has_tilted |= !surface.is_flat();
                    last_touched[li] = Some(touched.len());
                    touched.push(surface);
                }
            } else {
                has_speculative |= ct.depth <= 0.0;
                let mut slot_recorded = None;
                let mut face_normal = ct.normal;
                for end in ends.into_iter().flatten() {
                    face_normal = end.0.normal;
                    if let Some(slot) = add_resting(contacts, touch(end)) {
                        slot_recorded.get_or_insert(slot);
                    }
                }
                if (!MOVING || taken == Vec3::ZERO)
                    && let Some(surface) = super::TouchedSurface::from_shape(
                        li,
                        slot_recorded,
                        face_normal,
                        col.shape,
                        last_touched[li],
                    )
                {
                    has_tilted |= !surface.is_flat();
                    last_touched[li] = Some(touched.len());
                    touched.push(surface);
                }
            }
        });
        if has_tilted {
            self.flatten_seams();
        }
        if has_speculative {
            self.prune_resting(support);
        }
    }

    /// Step this articulated body by `dt` seconds against a [`SpatialWorld`] using:
    /// 1. Single batched SIMD BVH query (`SpatialWorld::query_batch`) across all link AABBs.
    /// 2. Optional self-collision pairs.
    /// 3. Compression and restitution at the incoming velocity, with Coulomb friction.
    /// 4. Featherstone ABA for forces and motors, then support and split impulses.
    /// 5. Exponential-map pose integration + joint limit clamping.
    pub fn step_world(&mut self, world: &SpatialWorld, filter: Filter, dt: f32) {
        if self.links.is_empty() || dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let n = self.links.len();
        // What the last tick found is where the links come from.
        core::mem::swap(&mut self.shape_scratch, &mut self.from_shapes);
        core::mem::swap(&mut self.aabb_scratch, &mut self.from_bounds);
        self.aabb_scratch.resize(
            n,
            Aabb {
                center: Vec3::ZERO,
                half: Vec3::ZERO,
            },
        );
        self.shape_scratch.resize(n, None);
        if self.chain_scratch.capacity() < n {
            self.chain_scratch.reserve(n - self.chain_scratch.len());
        }
        if self.q_chain_scratch.capacity() < n {
            self.q_chain_scratch.reserve(n - self.q_chain_scratch.len());
        }
        self.delta_pa_scratch.resize(n, SpatialVec::ZERO);
        self.dirty.resize(n, false);
        self.synced_parent_v.resize(n, SpatialVec::ZERO);
        self.tau_scratch.resize(n, Vec3::ZERO);
        self.push_qd.resize(n, Vec3::ZERO);
        self.stops.resize(n, Vec3::ZERO);
        self.push_synced_parent_v.resize(n, SpatialVec::ZERO);
        self.push_dirty.resize(n, false);

        self.crossed.clear();
        core::mem::swap(&mut self.floors, &mut self.last_floors);
        self.floors.clear();
        core::mem::swap(&mut self.floor_moves, &mut self.last_floor_moves);
        self.floor_moves.clear();
        let rebuilt = world.epoch != self.last_epoch;
        self.last_epoch = world.epoch;

        // 1. Forward kinematics + world shapes + AABBs. The query covers the whole way of a link,
        // or a fast one would jump over a triangle.
        self.update_kinematics();
        for i in 0..n {
            let l = &self.links[i];
            let sh = l.shape.world_shape(l.world_pos, l.world_rot);
            self.shape_scratch[i] = sh;
            self.aabb_scratch[i] = sh.map_or(
                Aabb {
                    center: l.world_pos,
                    half: Vec3::splat(-1.0),
                },
                Shape::bounds,
            );
        }
        let went_on = self.from_shapes.len() == n
            && self.from_bounds.len() == n
            && (self.last_root).is_some_and(|last| same_pose(last, (self.root_pos, self.root_rot)));
        if !went_on {
            self.from_shapes.clone_from(&self.shape_scratch);
            self.from_bounds.clone_from(&self.aabb_scratch);
            self.last_floors.clear();
            self.last_floor_moves.clear();
            self.looked = false;
        }
        // A floor that moved may have passed links that did not touch it.
        let restless = self.last_floor_moves.iter().any(FloorMove::restless);
        let changes = rebuilt || !world.dynamic.is_empty();
        let [down, up] = if changes || restless {
            follow_floors(world, filter, rebuilt, &mut self.last_floor_moves)
        } else {
            [Vec3::ZERO; 2]
        };
        let moving = down != up;
        let loose = moving || self.contacts.is_empty();
        self.sweep_scratch.clear();
        let ways = self.from_bounds.iter().zip(&self.aabb_scratch);
        self.sweep_scratch
            .extend(ways.map(|(&from, &to)| joined_bounds(from, to)));
        // A passive body can unload one link for a tick while the others
        // still carry it. Include the same gravity travel used by arrives.
        let mut support = None;
        if !loose
            && went_on
            && n > 1
            && !self.fixed_base
            && self.links.iter().all(|l| l.motor.is_none())
        {
            let fall = Vec3::from_array(self.config.gravity) * (0.5 * dt * dt);
            let up = -fall.normalize_or_zero();
            if self.contacts.iter().any(|c| {
                c.link_b.is_none()
                    && c.friction > 0.0
                    && c.normal_impulse > 0.0
                    && c.normal.dot(up) >= 1.0 - f32::EPSILON
            }) {
                support = Some(up);
                for bounds in &mut self.sweep_scratch {
                    bounds.center += fall * 0.5;
                    bounds.half += fall.abs() * 0.5;
                }
            }
        }
        if moving {
            // The way as a floor sees it that took the link along for two ticks.
            for way in &mut self.sweep_scratch {
                way.center += down + up;
                way.half += up - down;
            }
        }

        // 2. Single batched SIMD BVH query for all links + self-collisions
        self.contacts.clear();
        if moving {
            self.gather_contacts::<true>(world, filter, dt);
        } else {
            self.collect_contacts::<false>(world, filter, dt, support);
        }

        // Near floors tell how they move before a link touches them, in a world where they may.
        let ahead = if changes {
            (self.links.iter().zip(&self.aabb_scratch))
                .filter(|(link, bounds)| bounds.half.x >= 0.0 && (loose || is_fast(link)))
                .map(|(link, &bounds)| look_ahead(link, bounds, loose, dt))
                .reduce(|(a, far), (b, other)| (joined_bounds(a, b), far.max(other)))
        } else {
            None
        };
        let known = (self.root_pos, &self.last_floor_moves[..], self.looked);
        self.looked = ahead
            .is_some_and(|ahead| note_near(world, filter, ahead, known, &mut self.floor_moves));

        // A body that hopped off a moving floor meets it again.
        if self.contacts.is_empty() && self.floor_moves.is_empty() {
            let gone = self.last_floor_moves.iter().filter(|floor| floor.moved());
            self.floor_moves
                .extend(gone.map(|floor| floor.followed(self.root_pos)));
        }

        // Near floors tell how they move before a link touches them, in a world where they may.
        let ahead = if changes {
            (self.links.iter().zip(&self.aabb_scratch))
                .filter(|(link, bounds)| bounds.half.x >= 0.0 && (loose || is_fast(link)))
                .map(|(link, &bounds)| look_ahead(link, bounds, loose, dt))
                .reduce(|(a, far), (b, other)| (joined_bounds(a, b), far.max(other)))
        } else {
            None
        };
        let known = (self.root_pos, &self.last_floors[..], self.looked);
        self.looked =
            ahead.is_some_and(|ahead| note_near(world, filter, ahead, known, &mut self.floors));

        // A body that hopped off a moving floor meets it again.
        if self.contacts.is_empty() && self.floors.is_empty() {
            let gone = self.last_floors.iter().filter(|floor| floor.moved());
            self.floors
                .extend(gone.map(|floor| floor.followed(self.root_pos)));
        }

        for &(a_u16, b_u16) in &self.self_pairs {
            let a = a_u16 as usize;
            let b = b_u16 as usize;
            if a >= n || b >= n || a == b {
                continue;
            }
            if let (Some(sa), Some(sb)) = (self.shape_scratch[a], self.shape_scratch[b])
                && self.aabb_scratch[a].overlaps(self.aabb_scratch[b])
                && let Some((ct, pt)) = shape_contact_point(sa, sb)
                && ct.depth > 0.0
            {
                let rub = (
                    self.links[a].friction.min(self.links[b].friction),
                    self.links[a].restitution.max(self.links[b].restitution),
                );
                let pair = (a, Some(b));
                self.contacts
                    .push(ArticulatedContact::new(pair, ct, pt, rub, 0));
            }
        }

        // A collision acts at the pose and velocity at the start of the tick. Gravity and
        // the forces holding the body up act on the way out.
        let iters = self.config.solver_iterations.max(1);
        let impact = self.prepare_contacts(dt);
        // Evaluate the forces once, at the incoming velocity. The impulse
        // response already includes implicit damping of the change in joint rates.
        let swing = self.coupled_swing();
        let gravity = Vec3A::from_array(self.config.gravity);
        self.load_with_gravity(dt, if swing { gravity * 0.5 } else { gravity });
        self.respond();
        if impact {
            self.rebound(iters);
        }
        if !self.fixed_base {
            // `a_local` is the change as seen from the turning axes of the root. Until the pose
            // moves, `root_vel` stays in the axes of the start of the tick, so add the turn back.
            let turn = self.root_vel.ang.cross(self.root_vel.lin);
            self.root_vel = self.root_vel.plus(self.links[0].a_local.scale(dt));
            self.root_vel.lin += turn * dt;
        }
        for l in self.links.iter_mut().skip(1) {
            l.qd += l.qdd * dt;
        }
        self.update_velocities();

        if !self.contacts.is_empty() {
            if impact {
                self.finish_impact(iters);
            } else {
                self.solve_contacts::<false>(iters);
            }
        }

        // Split impulses move overlapping shapes apart without changing real velocities.
        self.clear_pushes();
        // A bounce that keeps the share `e` of the speed keeps `e * e` of the height, measured from
        // the surface: that share of the depth stays and the rest goes at once.
        let inv_dt = dt.recip();
        let baumgarte = self.config.baumgarte.max(0.0);
        let slop = self.config.slop;
        let mut needs_push = false;
        let gravity_v = Vec3::from_array(self.config.gravity);
        let up = -gravity_v.normalize_or_zero();
        let mut support_plane = Vec3::ZERO;
        let mut level = false;
        let mut support_up = 0.0_f32;
        for i in 0..self.contacts.len() {
            let leaving = self.contact_speed(i).max(0.0);
            let ct = &mut self.contacts[i];
            // On a separating link the motion itself already removes some overlap.
            ct.push_bias = if ct.restitution_bias > 0.0 {
                let share = 1.0 - ct.restitution * ct.restitution;
                ((ct.depth - slop) * share).max(0.0) * inv_dt
            } else {
                ((ct.depth - slop) * inv_dt - leaving).max(0.0) * baumgarte
            };
            needs_push |= ct.push_bias > 0.0;
            // Only the part added after gravity can support the body. An impact
            // on another link does not cancel that support.
            let load = ct.normal_impulse - ct.push_impulse;
            ct.push_impulse = 0.0;
            if ct.link_b.is_none() && load > 0.0 {
                let share = if ct.normal_impulse > 0.0 {
                    load / ct.normal_impulse
                } else {
                    0.0
                };
                let impulse = ct.normal * load
                    + (ct.t1 * ct.tangent_impulse[0] + ct.t2 * ct.tangent_impulse[1]) * share;
                support_up += impulse.dot(up);
                // A static slope inside the friction cone can hold a resting foot.
                // Keep its normal separate from the tangential friction impulse.
                let cosine = ct.normal.dot(up);
                level |= cosine >= 1.0 - f32::EPSILON;
                if cosine > 0.0 && cosine * cosine * (1.0 + ct.friction * ct.friction) >= 1.0 {
                    support_plane += ct.normal * load;
                }
            }
        }
        // A bounce that keeps the share `e` of the speed keeps `e * e` of the height, measured from
        // the surface: that share of the depth stays and the rest goes at once.
        let inv_dt = dt.recip();
        let baumgarte = self.config.baumgarte.max(0.0);
        let slop = self.config.slop;
        let mut needs_push = false;
        // A body that stands on something does not fall in this tick. One contact may carry it, or
        // all of them together, as the walls of a ditch do.
        let mut stands = false;
        let up = -Vec3::from_array(self.config.gravity).normalize_or_zero();
        let (mut support, mut grip) = (Vec3::ZERO, 0.0);
        for ct in &mut self.contacts {
            let share = if ct.restitution_bias > 0.0 {
                1.0 - ct.restitution * ct.restitution
            } else {
                baumgarte
            };
            ct.push_bias = ((ct.depth - slop) * share).max(0.0) * inv_dt;
            needs_push |= ct.push_bias > 0.0;
            if ct.link_b.is_none() && ct.normal_impulse > 0.0 && ct.restitution_bias <= 0.0 {
                let push = ct.normal * ct.normal_impulse;
                let hold = ct.friction * ct.normal_impulse;
                stands |= carries(push, hold, up);
                support += push;
                grip += hold;
            }
        }
        stands |= carries(support, grip, up);
        if needs_push {
            self.solve_pushes(iters);
        }

        // 6. Integrate poses (exponential map) combining real velocity + split-impulse push velocity.
        let max_lin = self.config.max_linear_speed.max(1.0);
        let max_ang = self.config.max_angular_speed.max(1.0);
        if !self.fixed_base && self.root_vel.lin.length_squared() > max_lin * max_lin {
            self.root_vel.lin = self.root_vel.lin.clamp_length_max(max_lin);
            self.update_velocities();
        }
        // The top speed of a turn limits how far a tick turns a link and not the speed itself:
        // cut on its own, one joint would change the momentum of the whole body.
        self.stops.fill(Vec3::ZERO);
        let from = self.root_pos;
        let body = self.bends(dt).then(|| self.note_motion());
        // The mean velocity of a fall is half a step of gravity behind the final one. Only the
        // share of gravity impulse not cancelled by external contacts counts. The same
        // correction applies to the root and to the centre of mass.
        let weight = if support_up > 0.0 {
            let mass: f32 = self.links.iter().map(|l| l.inertia.mass).sum();
            mass * gravity_v.length() * dt
        } else {
            0.0
        };
        let free_fall = if weight > 1e-12 {
            (1.0 - support_up / weight).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let half_step = gravity_v * (0.5 * dt * free_fall);
        // Partial unloading on a slope must not move the supports off the
        // plane. Otherwise friction disappears on the following tick.
        let half_step = if !level && free_fall < 1.0 && support_plane != Vec3::ZERO {
            let normal = support_plane.normalize_or_zero();
            half_step - normal * half_step.dot(normal)
        } else {
            half_step
        };
        let mut drift = -half_step;
        if !self.fixed_base {
            if let Some(coast) = &body
                && needs_push
            {
                // Lift the centre of mass only for contacts that actually press or carry the
                // body, weighted smoothly by the squared supported share of weight so resting
                // bodies depenetrate cleanly while grazing deep overlaps on a spinning body do
                // not inject free potential energy.
                let mut lift = Vec3::ZERO;
                for (i, ct) in self.contacts.iter().enumerate() {
                    if ct.link_b.is_none()
                        && ct.push_impulse > 0.0
                        && (ct.normal_impulse > 0.0 || self.contact_speed(i) <= 0.0)
                    {
                        lift += ct.normal * ct.push_impulse;
                    }
                }
                let support_share = 1.0 - free_fall;
                drift += lift * ((support_share * support_share) / coast.mass);
            }
            let mut pr = self.push_root_vel;
            let pl = pr.lin.length();
            if pl > max_lin {
                pr.lin *= max_lin / pl;
            }
            let pa = pr.ang.length();
            if pa > max_ang {
                pr.ang *= max_ang / pa;
            }
            let mut total_root = self.root_vel.plus(pr);
            total_root.ang = self.root_vel.ang.clamp_length_max(max_ang) + pr.ang;
            let w_mat = self.links[0].axes;
            let v_world_lin = Vec3::from(w_mat * total_root.lin);
            let v_world_ang = Vec3::from(w_mat * total_root.ang);
            self.root_pos += (v_world_lin - half_step) * dt;
            self.root_rot = (Quat::from_scaled_axis(v_world_ang * dt) * self.root_rot).normalize();
            // The velocity does not turn with the body: express it in the new axes.
            let turn = Mat3A::from_quat(self.root_rot).transpose() * w_mat;
            self.root_vel = SpatialVec::new(turn * self.root_vel.ang, turn * self.root_vel.lin);
        }
        let predict = swing && body.is_some();
        let mut limited = false;
        if predict {
            self.swing_midpoint(dt);
        }
        for i in 1..n {
            let push_qd = self.push_qd[i];
            let l = &mut self.links[i];
            let rate = if predict { l.qdd } else { l.qd };
            match l.joint {
                JointKind::Fixed => {}
                JointKind::Revolute { .. } => {
                    let arc = rate.x.clamp(-max_ang, max_ang);
                    limited |= arc != rate.x;
                    l.q_angle += (arc + push_qd.x) * dt;
                    if let Some(JointLimits::Revolute { min, max }) = l.limits {
                        if l.q_angle < min {
                            l.q_angle = min;
                            self.stops[i] = Vec3::X;
                        } else if l.q_angle > max {
                            l.q_angle = max;
                            self.stops[i] = Vec3::NEG_X;
                        }
                    }
                }
                JointKind::Spherical => {
                    let ps = push_qd.length();
                    let push_c = if ps > max_ang {
                        push_qd * (max_ang / ps)
                    } else {
                        push_qd
                    };
                    let clamped_rate = if rate.length_squared() <= max_ang * max_ang {
                        rate
                    } else {
                        limited = true;
                        l.limited_turn(rate, max_ang)
                    };
                    l.q_quat = (l.q_quat * Quat::from_scaled_axis((clamped_rate + push_c) * dt))
                        .normalize();
                    if let Some(JointLimits::Spherical {
                        swing_x,
                        swing_z,
                        twist_min,
                        twist_max,
                    }) = l.limits
                        && !l.within_limits(swing_x, swing_z, twist_min, twist_max)
                    {
                        let (mut swing, mut twist_angle) = decompose_swing_twist_y(l.q_quat);
                        let mut clamped = false;
                        if twist_angle < twist_min {
                            twist_angle = twist_min;
                            self.stops[i] = Vec3::Y;
                            clamped = true;
                        } else if twist_angle > twist_max {
                            twist_angle = twist_max;
                            self.stops[i] = Vec3::NEG_Y;
                            clamped = true;
                        }
                        let (s_axis, s_angle) = swing.to_axis_angle();
                        let sv = s_axis * s_angle;
                        let sx = swing_x.max(1e-3);
                        let sz = swing_z.max(1e-3);
                        let ell = (sv.x / sx).powi(2) + (sv.z / sz).powi(2);
                        if ell > 1.0 {
                            let inv = ell.sqrt().recip();
                            let c_sv = Vec3::new(sv.x * inv, 0.0, sv.z * inv);
                            swing = Quat::from_scaled_axis(c_sv);
                            clamped = true;
                        }
                        if clamped {
                            l.q_quat = (swing * Quat::from_rotation_y(twist_angle)).normalize();
                        }
                    }
                }
            }
        }
        let clipped = predict && limited;
        if clipped {
            self.limit_swing_work(gravity * dt, max_ang);
        }
        self.update_kinematics();
        if let Some(body) = body {
            if !self.fixed_base {
                self.move_centre(from, &body, drift, dt);
            }
            self.transport_motion(&body, predict);
        }
        if swing {
            self.finish_arc(gravity * (0.5 * dt), clipped);
        }
        self.stop_joints();
        for &(i, from) in &self.crossed {
            self.shape_scratch[i] = Some(from);
            self.aabb_scratch[i] = from.bounds();
        }
        self.last_root = Some((self.root_pos, self.root_rot));
    }

    /// Speed at which the two sides of a contact move apart, negative while they approach.
    #[inline]
    pub fn contact_speed(&self, contact: usize) -> f32 {
        let ct = &self.contacts[contact];
        let mut velocity = self.point_velocity(ct.link_a, ct.point);
        if let Some(other) = ct.link_b {
            velocity -= self.point_velocity(other, ct.point);
        } else {
            velocity -= ct.floor_velocity;
        }
        velocity.dot(ct.normal)
    }

    /// Exact `O(depth)` cross-link velocity change at `world_point` on `query_link` caused by a
    /// unit world impulse along `dir` applied at `world_point` on `impulse_link`.
    pub fn unit_impulse_cross_velocity(
        &mut self,
        impulse_link: usize,
        query_link: usize,
        dir: Vec3,
        world_point: Vec3,
    ) -> Vec3 {
        self.unit_impulse_cross_velocity_with(impulse_link, query_link, dir, world_point, None)
    }

    /// [`Self::unit_impulse_cross_velocity`] reusing a pre-factored root inertia `root`.
    pub fn unit_impulse_cross_velocity_with(
        &mut self,
        impulse_link: usize,
        query_link: usize,
        dir: Vec3,
        world_point: Vec3,
        root: Option<&RootSolve>,
    ) -> Vec3 {
        let n = self.links.len();
        if impulse_link >= n || query_link >= n {
            return Vec3::ZERO;
        }
        if impulse_link == query_link {
            return self.unit_response(impulse_link, dir, world_point, root);
        }
        self.delta_pa_scratch.resize(n, SpatialVec::ZERO);
        let (_, dp) = self.project_impulse(impulse_link, dir, world_point);
        self.q_chain_scratch.clear();
        let mut cur_q = Some(query_link);
        while let Some(idx) = cur_q {
            self.q_chain_scratch.push(idx);
            cur_q = self.links[idx].parent;
        }
        let q_len = self.q_chain_scratch.len();
        let Some(&root_idx) = self.q_chain_scratch.last() else {
            return Vec3::ZERO;
        };
        if self.chain_scratch.last() != Some(&root_idx) {
            return Vec3::ZERO;
        }
        let mut dv = if self.fixed_base {
            SpatialVec::ZERO
        } else {
            let rhs = dp.scale(-1.0);
            match root {
                Some(factor) => factor.solve(rhs),
                None => solve_6x6(&self.links[root_idx].ia, rhs),
            }
        };
        let mut c_k = self.chain_scratch.len().saturating_sub(1);
        let mut on_impulse_chain = true;
        for k in (0..q_len.saturating_sub(1)).rev() {
            let idx = self.q_chain_scratch[k];
            let l = &self.links[idx];
            let dp_i = if on_impulse_chain && c_k > 0 && self.chain_scratch[c_k - 1] == idx {
                c_k -= 1;
                self.delta_pa_scratch[idx]
            } else {
                on_impulse_chain = false;
                SpatialVec::ZERO
            };
            let dv_prime = l.x_parent.parent_to_child_motion(dv);
            dv = match l.joint {
                JointKind::Fixed => dv_prime,
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let dqd = (-s.dot(dp_i) - l.u1.dot(dv_prime)) * l.d_inv_1;
                    dv_prime.plus(s.scale(dqd))
                }
                JointKind::Spherical => {
                    let u_t_dv =
                        l.u3_ang.transpose() * dv_prime.ang + l.u3_lin.transpose() * dv_prime.lin;
                    let dqd = l.d_inv_3 * (-dp_i.ang - u_t_dv);
                    dv_prime.plus(SpatialVec::new(dqd, Vec3A::ZERO))
                }
            };
        }
        let w_mat = self.links[query_link].axes;
        let dv_world_lin = w_mat * dv.lin;
        let dv_world_ang = w_mat * dv.ang;
        let r_w = Vec3A::from(world_point - self.links[query_link].world_pos);
        Vec3::from(dv_world_lin + dv_world_ang.cross(r_w))
    }

    /// Exact 3×3 cross-link Delassus block `K_ab`.
    #[inline]
    pub fn cross_inv_mass_3x3(&mut self, link_a: usize, link_b: usize, world_point: Vec3) -> Mat3 {
        self.cross_inv_mass_3x3_with(link_a, link_b, world_point, None)
    }

    /// [`Self::cross_inv_mass_3x3`] reusing a pre-factored root inertia `root`.
    #[inline]
    pub fn cross_inv_mass_3x3_with(
        &mut self,
        link_a: usize,
        link_b: usize,
        world_point: Vec3,
        root: Option<&RootSolve>,
    ) -> Mat3 {
        let cx = self.unit_impulse_cross_velocity_with(link_a, link_b, Vec3::X, world_point, root);
        let cy = self.unit_impulse_cross_velocity_with(link_a, link_b, Vec3::Y, world_point, root);
        let cz = self.unit_impulse_cross_velocity_with(link_a, link_b, Vec3::Z, world_point, root);
        Mat3::from_cols(cx, cy, cz)
    }

    #[inline]
    pub fn point_push_velocity(&self, link: usize, world_point: Vec3) -> Vec3 {
        let l = &self.links[link];
        let w_mat = l.axes;
        let v_lin = w_mat * l.push_vel.lin;
        let v_ang = w_mat * l.push_vel.ang;
        let r = Vec3A::from(world_point - l.world_pos);
        Vec3::from(v_lin + v_ang.cross(r))
    }

    #[inline]
    pub fn propagate_child_push_dv(&mut self, idx: usize) {
        let Some(p) = self.links[idx].parent else {
            self.push_dirty[idx] = false;
            return;
        };
        let p_vel = self.links[p].push_vel;
        let dv_parent = p_vel.minus(self.push_synced_parent_v[idx]);
        self.push_synced_parent_v[idx] = p_vel;
        self.push_dirty[idx] = false;
        if dv_parent.ang.length_squared() + dv_parent.lin.length_squared() <= 1e-24 {
            return;
        }
        let l = &mut self.links[idx];
        let dv_prime = l.x_parent.parent_to_child_motion(dv_parent);
        let dv = match l.joint {
            JointKind::Fixed => dv_prime,
            JointKind::Revolute { axis } => {
                let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                let dqd = -l.u1.dot(dv_prime) * l.d_inv_1;
                self.push_qd[idx].x += dqd;
                dv_prime.plus(s.scale(dqd))
            }
            JointKind::Spherical => {
                let u_t_dv =
                    l.u3_ang.transpose() * dv_prime.ang + l.u3_lin.transpose() * dv_prime.lin;
                let dqd = l.d_inv_3 * (-u_t_dv);
                self.push_qd[idx] += Vec3::from(dqd);
                dv_prime.plus(SpatialVec::new(dqd, Vec3A::ZERO))
            }
        };
        l.push_vel = l.push_vel.plus(dv);
    }

    #[inline]
    pub fn ensure_push_fresh(&mut self, link: usize) {
        if !self.push_dirty[link] {
            return;
        }
        self.chain_scratch.clear();
        let mut cur = Some(link);
        while let Some(idx) = cur {
            if !self.push_dirty[idx] {
                break;
            }
            self.chain_scratch.push(idx);
            cur = self.links[idx].parent;
        }
        for k in (0..self.chain_scratch.len()).rev() {
            let idx = self.chain_scratch[k];
            self.propagate_child_push_dv(idx);
        }
    }

    pub fn apply_world_push_impulse(&mut self, link: usize, impulse: Vec3, world_point: Vec3) {
        self.apply_impulse::<true>(link, impulse, world_point, None);
    }

    pub fn flush_push_velocities(&mut self) {
        let n = self.links.len();
        for idx in 1..n {
            if self.push_dirty[idx] {
                self.propagate_child_push_dv(idx);
            }
        }
        if !self.push_dirty.is_empty() {
            self.push_dirty[0] = false;
        }
    }
}

/// Narrowphase contact + world point between a link's shape and an obstacle shape.
#[inline]
pub fn shape_contact_point(a: Shape, b: Shape) -> Option<(crate::Contact, Vec3)> {
    match a {
        Shape::OrientedCapsule(cap) => cap.contact_point(b),
        Shape::Sphere(sp) => OrientedCapsule::from(sp).contact_point(b),
        Shape::Capsule(cap) => OrientedCapsule::from(cap).contact_point(b),
        Shape::OrientedBox(obb) => {
            // A capsule along the longest side stands for the box (`shape_core`), except against
            // a sphere or an oriented capsule, which know their contact with a box: flip it.
            match b {
                Shape::Sphere(s) => {
                    let mut ct = s.contact_oriented_box(obb)?;
                    ct.normal = -ct.normal;
                    let pt = s.center - ct.normal * s.radius;
                    Some((ct, pt))
                }
                Shape::OrientedCapsule(cap) => {
                    let (mut ct, pt) = cap.contact_point(Shape::OrientedBox(obb))?;
                    ct.normal = -ct.normal;
                    Some((ct, pt))
                }
                _ => shape_core(a)?.contact_point(b),
            }
        }
        Shape::Box(ab) => shape_contact_point(
            Shape::OrientedBox(OrientedBox::from_aabb(ab, Quat::IDENTITY)),
            b,
        ),
        Shape::Triangle(_) => None,
    }
}

/// Decompose a unit quaternion into `(swing, twist_angle_rad)` around local `+Y`.
#[inline]
pub fn decompose_swing_twist_y(q: Quat) -> (Quat, f32) {
    let q = q.normalize();
    let twist_raw = Quat::from_xyzw(0.0, q.y, 0.0, q.w);
    let len2 = twist_raw.length_squared();
    let twist = if len2 > 1e-10 {
        twist_raw * len2.sqrt().recip()
    } else {
        Quat::IDENTITY
    };
    let swing = (q * twist.conjugate()).normalize();
    let mut angle = 2.0 * twist.y.atan2(twist.w);
    if angle > core::f32::consts::PI {
        angle -= core::f32::consts::TAU;
    } else if angle < -core::f32::consts::PI {
        angle += core::f32::consts::TAU;
    }
    (swing, angle)
}

#[inline]
pub fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t1 = n.cross(ref_v).normalize_or(Vec3::X);
    let t2 = n.cross(t1).normalize_or(Vec3::Z);
    (t1, t2)
}

/// Inverse of a symmetric matrix with no negative eigenvalue, of any scale: links of a gram work
/// like links of a ton. Directions that rounding made flat are held up a little, and a matrix of
/// zeros gives zeros, so nothing moves along it.
#[inline]
pub fn safe_inv_mat3a(m: Mat3A) -> Mat3A {
    /// Determinant over the cube of the mean eigenvalue below which a matrix is flat.
    const FLAT: f32 = 1e-7;
    /// Smallest determinant whose terms are far from the end of the range of `f32`.
    const SMALL: f32 = 1e-30;
    let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
    let xy = x.cross(y);
    let det = z.dot(xy);
    let mean = (x.x + y.y + z.z) / 3.0;
    if det > (FLAT * mean * mean * mean).max(SMALL) && det.is_finite() {
        let scale = det.recip();
        Mat3A::from_cols(y.cross(z) * scale, z.cross(x) * scale, xy * scale).transpose()
    } else {
        lifted_inverse(m, mean)
    }
}

/// [`safe_inv_mat3a`] of a tiny or flat matrix with the mean eigenvalue `mean`.
#[cold]
pub fn lifted_inverse(m: Mat3A, mean: f32) -> Mat3A {
    /// What is added to the diagonal of the matrix scaled to a mean eigenvalue of 1.
    const LIFT: f32 = 1e-6;
    if !(mean > f32::MIN_POSITIVE && mean.is_finite()) {
        return Mat3A::ZERO;
    }
    let scale = mean.recip();
    (m * scale + Mat3A::from_diagonal(Vec3::splat(LIFT))).inverse() * scale
}

/// Solve symmetric 6×6 positive-definite linear system `I * x = rhs` via block Schur complement.
#[inline]
pub fn solve_6x6(m: &SpatialMat, rhs: SpatialVec) -> SpatialVec {
    RootSolve::new(m).solve(rhs)
}

/// The two inverses used by a Schur solve. Every contact in a sweep sees the same
/// root inertia. Keep the factorization on the stack for just that sweep.
#[derive(Clone, Copy, Debug)]
pub struct RootSolve {
    pub a_inv: Mat3A,
    pub b: Mat3A,
    pub bt: Mat3A,
    pub s_inv: Mat3A,
}

impl RootSolve {
    #[inline]
    pub fn new(m: &SpatialMat) -> Self {
        let a_inv = safe_inv_mat3a(m.a);
        let bt = m.b.transpose();
        let schur = m.d - bt * a_inv * m.b;
        let s_inv = safe_inv_mat3a(schur);
        Self {
            a_inv,
            b: m.b,
            bt,
            s_inv,
        }
    }

    #[inline]
    pub fn solve(&self, rhs: SpatialVec) -> SpatialVec {
        let lin = self.s_inv * (rhs.lin - self.bt * (self.a_inv * rhs.ang));
        let ang = self.a_inv * (rhs.ang - self.b * lin);
        SpatialVec::new(ang, lin)
    }
}
