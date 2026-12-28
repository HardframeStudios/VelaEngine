//! Contact collection (`SpatialWorld::query_batch`), 3×3 Coulomb friction PGS solver,
//! and pose integration for [`super::ArticulatedBody`].
use super::{
    ArticulatedBody, ArticulatedContact, FloorMove, JointKind, JointLimits, LinkTouch, LinkWay,
    Ride, SpatialMat, SpatialVec, floor_corners, floor_move, follow_floors, is_fast, joined_bounds,
    look_ahead, note_near, remember, same_pose, shape_core,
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
    /// Step this articulated body by `dt` seconds against a [`SpatialWorld`] using:
    /// 1. Single batched SIMD BVH query (`SpatialWorld::query_batch`) across all link AABBs.
    /// 2. Optional self-collision pairs.
    /// 3. Featherstone ABA forward dynamics with active PD joint motors & limits.
    /// 4. 3×3 Coulomb friction PGS contact solver with `O(depth)` lazy impulse propagation.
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
        self.delta_pa_scratch.resize(n, SpatialVec::ZERO);
        self.dirty.resize(n, false);
        self.synced_parent_v.resize(n, SpatialVec::ZERO);
        self.tau_scratch.resize(n, Vec3::ZERO);
        self.push_qd.resize(n, Vec3::ZERO);
        self.push_synced_parent_v.resize(n, SpatialVec::ZERO);
        self.push_dirty.resize(n, false);

        self.crossed.clear();
        core::mem::swap(&mut self.floors, &mut self.last_floors);
        self.floors.clear();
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
        }
        // A floor that moved may have passed links that did not touch it.
        let restless = self.last_floors.iter().any(FloorMove::restless);
        let changes = rebuilt || !world.dynamic.is_empty();
        let [down, up] = if changes || restless {
            follow_floors(world, filter, rebuilt, &mut self.last_floors)
        } else {
            [Vec3::ZERO; 2]
        };
        let moving = down != up;
        let loose = moving || self.contacts.is_empty();
        self.sweep_scratch.clear();
        let ways = self.from_bounds.iter().zip(&self.aabb_scratch);
        self.sweep_scratch
            .extend(ways.map(|(&from, &to)| joined_bounds(from, to)));
        if moving {
            // The way as a floor sees it that took the link along for two ticks.
            for way in &mut self.sweep_scratch {
                way.center += down + up;
                way.half += up - down;
            }
        }

        // 2. Single batched SIMD BVH query for all links + self-collisions
        self.contacts.clear();
        let contacts = &mut self.contacts;
        let shapes = &self.shape_scratch;
        let links = &self.links;
        let from_shapes = &self.from_shapes;
        let crossed = &mut self.crossed;
        let floors = &mut self.floors;
        let last_floors = &self.last_floors;
        let sure = self.looked;
        let mut way: (usize, Option<LinkWay>) = (usize::MAX, None);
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
            let way = way.1;
            let floor = if moving {
                (floor_corners(col.shape))
                    .and_then(|now| floor_move(last_floors, sure, col.id, now))
                    .filter(|floor| floor.restless())
            } else {
                None
            };
            let ride = if let Some(floor) = floor {
                floor.ride(col.shape, link_shape, links[li].world_pos, way)
            } else {
                let touch = LinkTouch::find(col.shape, link_shape, way);
                let apart = |it: LinkTouch| it.contact.depth <= 0.0 && it.through.is_none();
                if touch.is_none_or(apart) {
                    return;
                }
                Ride {
                    taken: Vec3::ZERO,
                    share: 0.0,
                    touch,
                }
            };
            let taken = ride.taken;
            let touched = ride.touch.is_some_and(|touch| touch.contact.depth > 0.0);
            if touched {
                let index = world.colliders.element_offset(col);
                remember(floors, (col, index), true, floor, ride.share);
            }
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
            if ct.depth <= 0.0 {
                return;
            }
            let rub = (links[li].friction, links[li].restitution);
            let touch = |(ct, pt)| ArticulatedContact {
                floor_velocity: taken / dt,
                ..ArticulatedContact::new((li, None), ct, pt, rub, col.surface)
            };
            // An end that is still over the floor counts if it gets there within this tick. Held
            // only once it is in the floor, the link would rock from one end to the other for ever.
            let arrives = |&(ct, pt): &(crate::Contact, Vec3)| {
                ct.depth > 0.0 || {
                    let speed = links[li].velocity_at(pt) * dt - taken;
                    ct.depth > speed.dot(ct.normal)
                }
            };
            let ends = (core.filter(|core| core.a != core.b))
                .map_or([None; 2], |core| {
                    core.resting_ends(col.shape, (ct, pt + taken))
                })
                .map(|end| end.map(|(ct, pt)| (ct, pt - taken)).filter(arrives));
            if ends.iter().all(Option::is_none) {
                contacts.push(touch((ct, pt)));
            }
            for end in ends.into_iter().flatten() {
                add_resting(contacts, touch(end));
            }
        });

        // Near floors tell how they move before a link touches them, in a world where they may.
        let ahead = if changes {
            (self.links.iter().zip(&self.aabb_scratch))
                .filter(|(link, bounds)| bounds.half.x >= 0.0 && (loose || is_fast(link)))
                .map(|(link, &bounds)| look_ahead(link, bounds, loose, dt))
                .reduce(|(a, far), (b, other)| (joined_bounds(a, b), far.max(other)))
        } else {
            None
        };
        if let Some(ahead) = ahead {
            let known = (self.root_pos, &self.last_floors[..], self.looked);
            note_near(world, filter, ahead, known, &mut self.floors);
        }
        self.looked = ahead.is_some();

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

        // Speed of approach, before the forces of this tick change it.
        for c in 0..self.contacts.len() {
            self.contacts[c].restitution_bias = self.contact_speed(c);
        }

        // 3. Featherstone ABA forward dynamics (implicit joint damping) -> unconstrained velocity update
        self.compute_aba_with_dt(dt);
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
        self.update_kinematics();

        // 4. Precompute 3×3 Delassus effective inverse masses & initial restitution bias once.
        for c in 0..self.contacts.len() {
            let ct = self.contacts[c];
            let mut k = self.effective_inv_mass_3x3(ct.link_a, ct.point);
            if let Some(lb) = ct.link_b {
                let k_bb = self.effective_inv_mass_3x3(lb, ct.point);
                let k_ab = self.cross_inv_mass_3x3(ct.link_a, lb, ct.point);
                // Symmetric Delassus for two links on the same articulated tree: K_aa + K_bb - K_ab - K_ba.
                k = k + k_bb - k_ab - k_ab.transpose();
            }
            let kn = ct.normal.dot(k * ct.normal);
            let kt1 = ct.t1.dot(k * ct.t1);
            let kt2 = ct.t2.dot(k * ct.t2);
            self.contacts[c].inv_mass_n = if kn > 1e-8 { kn.recip() } else { 0.0 };
            self.contacts[c].inv_mass_t1 = if kt1 > 1e-8 { kt1.recip() } else { 0.0 };
            self.contacts[c].inv_mass_t2 = if kt2 > 1e-8 { kt2.recip() } else { 0.0 };
            // The body stands where the tick began, so the bounce turns the speed it had there.
            // What pulls it back acts on the way out. Turning that as well would add energy.
            let approach = ct.restitution_bias;
            self.contacts[c].restitution_bias = if approach < -0.5 {
                let pull = (self.contact_speed(c) - approach).min(0.0);
                (pull - ct.restitution * approach).max(0.0)
            } else {
                // An end that is still over the floor comes down to where it rests, and no further.
                if ct.depth > 0.0 {
                    0.0
                } else {
                    (ct.depth - self.config.slop) / dt
                }
            };
        }

        // 5a. Velocity PGS: restitution + 3×3 Coulomb friction with O(depth) lazy propagation.
        let iters = self.config.solver_iterations.max(1);
        for _ in 0..iters {
            for c in 0..self.contacts.len() {
                let ct = self.contacts[c];
                self.ensure_velocity_fresh(ct.link_a);
                let mut v_rel = self.point_velocity(ct.link_a, ct.point);
                if let Some(lb) = ct.link_b {
                    self.ensure_velocity_fresh(lb);
                    v_rel -= self.point_velocity(lb, ct.point);
                } else {
                    v_rel -= ct.floor_velocity;
                }
                let vn = v_rel.dot(ct.normal);
                let dn = (ct.restitution_bias - vn) * ct.inv_mass_n;
                let old_n = self.contacts[c].normal_impulse;
                let new_n = (old_n + dn).max(0.0);
                let applied_n = new_n - old_n;
                self.contacts[c].normal_impulse = new_n;
                if applied_n.abs() > 1e-8 {
                    let imp = ct.normal * applied_n;
                    self.apply_world_impulse(ct.link_a, imp, ct.point);
                    if let Some(lb) = ct.link_b {
                        self.apply_world_impulse(lb, -imp, ct.point);
                    }
                }

                // Coulomb cone friction (2 tangent axes clamped to mu * normal_impulse)
                let max_f = ct.friction * new_n;
                if max_f > 1e-8 {
                    self.ensure_velocity_fresh(ct.link_a);
                    let mut vr2 = self.point_velocity(ct.link_a, ct.point);
                    if let Some(lb) = ct.link_b {
                        self.ensure_velocity_fresh(lb);
                        vr2 -= self.point_velocity(lb, ct.point);
                    } else {
                        vr2 -= ct.floor_velocity;
                    }
                    let old_t1 = self.contacts[c].tangent_impulse[0];
                    let old_t2 = self.contacts[c].tangent_impulse[1];
                    let mut new_t1 = old_t1 - vr2.dot(ct.t1) * ct.inv_mass_t1;
                    let mut new_t2 = old_t2 - vr2.dot(ct.t2) * ct.inv_mass_t2;
                    let mag = new_t1.hypot(new_t2);
                    if mag > max_f {
                        let scale = max_f / mag;
                        new_t1 *= scale;
                        new_t2 *= scale;
                    }
                    let dt1 = new_t1 - old_t1;
                    let dt2 = new_t2 - old_t2;
                    self.contacts[c].tangent_impulse = [new_t1, new_t2];
                    if dt1.abs() + dt2.abs() > 1e-8 {
                        let f_imp = ct.t1 * dt1 + ct.t2 * dt2;
                        self.apply_world_impulse(ct.link_a, f_imp, ct.point);
                        if let Some(lb) = ct.link_b {
                            self.apply_world_impulse(lb, -f_imp, ct.point);
                        }
                    }
                }
            }
        }
        self.flush_velocities();

        // 5b. Split-impulse penetration recovery: resolves position overlap into `push_vel` /
        // `push_qd` without injecting pop-up energy into real velocities.
        self.push_root_vel = SpatialVec::ZERO;
        self.push_qd.fill(Vec3::ZERO);
        self.push_synced_parent_v.fill(SpatialVec::ZERO);
        self.push_dirty.fill(false);
        for l in &mut self.links {
            l.push_vel = SpatialVec::ZERO;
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
            for _ in 0..iters {
                for c in 0..self.contacts.len() {
                    let ct = self.contacts[c];
                    let target_push = ct.push_bias;
                    if target_push <= 0.0 && ct.push_impulse <= 0.0 {
                        continue;
                    }
                    self.ensure_push_fresh(ct.link_a);
                    let mut v_push = self.point_push_velocity(ct.link_a, ct.point);
                    if let Some(lb) = ct.link_b {
                        self.ensure_push_fresh(lb);
                        v_push -= self.point_push_velocity(lb, ct.point);
                    }
                    let dn = (target_push - v_push.dot(ct.normal)) * ct.inv_mass_n;
                    let old_p = self.contacts[c].push_impulse;
                    let new_p = (old_p + dn).max(0.0);
                    let applied = new_p - old_p;
                    self.contacts[c].push_impulse = new_p;
                    if applied.abs() > 1e-8 {
                        let imp = ct.normal * applied;
                        self.apply_world_push_impulse(ct.link_a, imp, ct.point);
                        if let Some(lb) = ct.link_b {
                            self.apply_world_push_impulse(lb, -imp, ct.point);
                        }
                    }
                }
            }
            self.flush_push_velocities();
        }

        // 6. Integrate poses (exponential map) combining real velocity + split-impulse push velocity.
        let max_lin = self.config.max_linear_speed.max(1.0);
        let max_ang = self.config.max_angular_speed.max(1.0);
        if !self.fixed_base {
            let lin_speed = self.root_vel.lin.length();
            if lin_speed > max_lin {
                self.root_vel.lin *= max_lin / lin_speed;
            }
            let ang_speed = self.root_vel.ang.length();
            if ang_speed > max_ang {
                self.root_vel.ang *= max_ang / ang_speed;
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
            let total_root = self.root_vel.plus(pr);
            let w_mat = Mat3A::from_quat(self.root_rot);
            let v_world_lin = Vec3::from(w_mat * total_root.lin);
            let v_world_ang = Vec3::from(w_mat * total_root.ang);
            // The mean velocity of a fall is half a step of gravity behind the final one. Only
            // gravity counts here: the same for stiff joints would make them swing up.
            let half_step = if stands {
                Vec3::ZERO
            } else {
                Vec3::from_array(self.config.gravity) * (0.5 * dt)
            };
            self.root_pos += (v_world_lin - half_step) * dt;
            self.root_rot = (Quat::from_scaled_axis(v_world_ang * dt) * self.root_rot).normalize();
            // The velocity does not turn with the body: express it in the new axes.
            let turn = Mat3A::from_quat(self.root_rot).transpose() * w_mat;
            self.root_vel = SpatialVec::new(turn * self.root_vel.ang, turn * self.root_vel.lin);
        }
        for i in 1..n {
            let push_qd = self.push_qd[i];
            let l = &mut self.links[i];
            match l.joint {
                JointKind::Fixed => {}
                JointKind::Revolute { .. } => {
                    l.qd.x = l.qd.x.clamp(-max_ang, max_ang);
                    l.q_angle += (l.qd.x + push_qd.x) * dt;
                    if let Some(JointLimits::Revolute { min, max }) = l.limits {
                        if l.q_angle < min {
                            l.q_angle = min;
                            l.qd.x = l.qd.x.max(0.0);
                        } else if l.q_angle > max {
                            l.q_angle = max;
                            l.qd.x = l.qd.x.min(0.0);
                        }
                    }
                }
                JointKind::Spherical => {
                    let s = l.qd.length();
                    if s > max_ang {
                        l.qd *= max_ang / s;
                    }
                    let ps = push_qd.length();
                    let push_c = if ps > max_ang {
                        push_qd * (max_ang / ps)
                    } else {
                        push_qd
                    };
                    l.q_quat =
                        (l.q_quat * Quat::from_scaled_axis((l.qd + push_c) * dt)).normalize();
                    if let Some(JointLimits::Spherical {
                        swing_x,
                        swing_z,
                        twist_min,
                        twist_max,
                    }) = l.limits
                    {
                        let (mut swing, mut twist_angle) = decompose_swing_twist_y(l.q_quat);
                        let mut clamped = false;
                        if twist_angle < twist_min {
                            twist_angle = twist_min;
                            l.qd.y = l.qd.y.max(0.0);
                            clamped = true;
                        } else if twist_angle > twist_max {
                            twist_angle = twist_max;
                            l.qd.y = l.qd.y.min(0.0);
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
        self.update_kinematics();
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
        let n = self.links.len();
        if impulse_link >= n || query_link >= n {
            return Vec3::ZERO;
        }
        if impulse_link == query_link {
            return self.unit_impulse_velocity(impulse_link, dir, world_point);
        }
        self.delta_pa_scratch.resize(n, SpatialVec::ZERO);
        self.chain_scratch.clear();
        let mut cur = Some(impulse_link);
        while let Some(idx) = cur {
            self.chain_scratch.push(idx);
            cur = self.links[idx].parent;
        }
        let l0 = &self.links[impulse_link];
        let rot_inv = Mat3A::from_quat(l0.world_rot.conjugate());
        let f_lin = rot_inv * Vec3A::from(dir);
        let r_local = rot_inv * Vec3A::from(world_point - l0.world_pos);
        let mut dp = SpatialVec::new(r_local.cross(f_lin), f_lin).scale(-1.0);
        for k in 0..self.chain_scratch.len() {
            let idx = self.chain_scratch[k];
            self.delta_pa_scratch[idx] = dp;
            if k + 1 < self.chain_scratch.len() {
                let l = &self.links[idx];
                let dp_proj = match l.joint {
                    JointKind::Fixed => dp,
                    JointKind::Revolute { axis } => {
                        let s =
                            SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                        dp.plus(l.u1.scale(-s.dot(dp) * l.d_inv_1))
                    }
                    JointKind::Spherical => {
                        let du = l.d_inv_3 * (-dp.ang);
                        dp.plus(SpatialVec::new(l.u3_ang * du, l.u3_lin * du))
                    }
                };
                dp = l.x_parent.child_to_parent_force(dp_proj);
            }
        }
        let mut q_chain = [0usize; 64];
        let mut q_len = 0usize;
        let mut cur_q = Some(query_link);
        while let Some(idx) = cur_q {
            if q_len < q_chain.len() {
                q_chain[q_len] = idx;
                q_len += 1;
            }
            cur_q = self.links[idx].parent;
        }
        let root_idx = q_chain[q_len.saturating_sub(1)];
        let mut dv = if self.fixed_base {
            SpatialVec::ZERO
        } else {
            solve_6x6(
                &self.links[root_idx].ia,
                self.delta_pa_scratch[root_idx].scale(-1.0),
            )
        };
        for k in (0..q_len.saturating_sub(1)).rev() {
            let idx = q_chain[k];
            let l = &self.links[idx];
            let dp_i = if self.chain_scratch.contains(&idx) {
                self.delta_pa_scratch[idx]
            } else {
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
        let w_mat = Mat3A::from_quat(self.links[query_link].world_rot);
        let dv_world_lin = w_mat * dv.lin;
        let dv_world_ang = w_mat * dv.ang;
        let r_w = Vec3A::from(world_point - self.links[query_link].world_pos);
        Vec3::from(dv_world_lin + dv_world_ang.cross(r_w))
    }

    /// Exact 3×3 cross-link Delassus block `K_ab`.
    #[inline]
    pub fn cross_inv_mass_3x3(&mut self, link_a: usize, link_b: usize, world_point: Vec3) -> Mat3 {
        let cx = self.unit_impulse_cross_velocity(link_a, link_b, Vec3::X, world_point);
        let cy = self.unit_impulse_cross_velocity(link_a, link_b, Vec3::Y, world_point);
        let cz = self.unit_impulse_cross_velocity(link_a, link_b, Vec3::Z, world_point);
        Mat3::from_cols(cx, cy, cz)
    }

    #[inline]
    pub fn point_push_velocity(&self, link: usize, world_point: Vec3) -> Vec3 {
        let l = &self.links[link];
        let w_mat = Mat3A::from_quat(l.world_rot);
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
        if link >= self.links.len() || !impulse.is_finite() {
            return;
        }
        self.ensure_push_fresh(link);
        self.chain_scratch.clear();
        let mut cur = Some(link);
        while let Some(idx) = cur {
            self.chain_scratch.push(idx);
            cur = self.links[idx].parent;
        }
        let l0 = &self.links[link];
        let rot_inv = Mat3A::from_quat(l0.world_rot.conjugate());
        let f_lin = rot_inv * Vec3A::from(impulse);
        let r_local = rot_inv * Vec3A::from(world_point - l0.world_pos);
        let mut dp = SpatialVec::new(r_local.cross(f_lin), f_lin).scale(-1.0);
        for k in 0..self.chain_scratch.len() {
            let idx = self.chain_scratch[k];
            self.delta_pa_scratch[idx] = dp;
            if k + 1 < self.chain_scratch.len() {
                let l = &self.links[idx];
                let dp_proj = match l.joint {
                    JointKind::Fixed => dp,
                    JointKind::Revolute { axis } => {
                        let s =
                            SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                        dp.plus(l.u1.scale(-s.dot(dp) * l.d_inv_1))
                    }
                    JointKind::Spherical => {
                        let du = l.d_inv_3 * (-dp.ang);
                        dp.plus(SpatialVec::new(l.u3_ang * du, l.u3_lin * du))
                    }
                };
                dp = l.x_parent.child_to_parent_force(dp_proj);
            }
        }
        let root_idx = self.chain_scratch[self.chain_scratch.len() - 1];
        let mut dv_parent = if self.fixed_base {
            SpatialVec::ZERO
        } else {
            let dv0 = solve_6x6(
                &self.links[root_idx].ia,
                self.delta_pa_scratch[root_idx].scale(-1.0),
            );
            self.push_root_vel = self.push_root_vel.plus(dv0);
            self.links[root_idx].push_vel = self.links[root_idx].push_vel.plus(dv0);
            dv0
        };
        for k in (0..self.chain_scratch.len().saturating_sub(1)).rev() {
            let idx = self.chain_scratch[k];
            let p_vel = self.links[idx]
                .parent
                .map_or(SpatialVec::ZERO, |p| self.links[p].push_vel);
            let l = &mut self.links[idx];
            let dp_i = self.delta_pa_scratch[idx];
            let dv_prime = l.x_parent.parent_to_child_motion(dv_parent);
            let dv = match l.joint {
                JointKind::Fixed => dv_prime,
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let dqd = (-s.dot(dp_i) - l.u1.dot(dv_prime)) * l.d_inv_1;
                    self.push_qd[idx].x += dqd;
                    dv_prime.plus(s.scale(dqd))
                }
                JointKind::Spherical => {
                    let u_t_dv =
                        l.u3_ang.transpose() * dv_prime.ang + l.u3_lin.transpose() * dv_prime.lin;
                    let dqd = l.d_inv_3 * (-dp_i.ang - u_t_dv);
                    self.push_qd[idx] += Vec3::from(dqd);
                    dv_prime.plus(SpatialVec::new(dqd, Vec3A::ZERO))
                }
            };
            l.push_vel = l.push_vel.plus(dv);
            self.push_synced_parent_v[idx] = p_vel;
            dv_parent = dv;
        }
        self.push_dirty.fill(true);
        for &idx in &self.chain_scratch {
            self.push_dirty[idx] = false;
        }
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
    let a_inv = safe_inv_mat3a(m.a);
    let bt = m.b.transpose();
    let schur = m.d - bt * a_inv * m.b;
    let s_inv = safe_inv_mat3a(schur);
    let lin = s_inv * (rhs.lin - bt * (a_inv * rhs.ang));
    let ang = a_inv * (rhs.ang - m.b * lin);
    SpatialVec::new(ang, lin)
}
