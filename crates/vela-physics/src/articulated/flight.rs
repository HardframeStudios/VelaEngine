//! How the links go on when only their joints hold them: the body keeps its momentum, its spin and
//! its energy while the joints turn.
use super::{ArticulatedBody, JointKind, SpatialVec, safe_inv_mat3a};
use glam::{Mat3A, Quat, Vec3, Vec3A};

/// What a link takes along from the pose a tick began at, in world axes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Coasting {
    /// Velocity of the centre of mass.
    pub velocity: Vec3A,
    /// Angular momentum about the centre of mass.
    pub spin: Vec3A,
    /// Twice the energy of that spin.
    pub turning: f32,
}

/// What a whole body takes along.
#[derive(Clone, Copy, Debug, Default)]
pub struct Coast {
    pub mass: f32,
    /// Centre of mass from the origin of the root, in world axes.
    pub centre: Vec3A,
    /// Velocity of the centre of mass.
    pub velocity: Vec3A,
    /// Angular momentum about the centre of mass.
    pub spin: Vec3A,
}

impl super::Link {
    /// Limit spin and swing separately so spin around the long axis cannot
    /// stall a capsule swinging out of the floor.
    #[inline]
    pub fn limited_turn(&self, rate: Vec3, limit: f32) -> Vec3 {
        if let super::LinkShape::Capsule { a, b, .. } = self.shape
            && let Some(axis) = (b - a).try_normalize()
        {
            let axial = axis * rate.dot(axis);
            (rate - axial).clamp_length_max(limit) + axial.clamp_length_max(limit)
        } else {
            rate.clamp_length_max(limit)
        }
    }
}

impl ArticulatedBody {
    /// Whether turning joints change the velocities of this tick. For a body that rests on something
    /// they do not once their arcs are lines to `f32`; in the air even slow turns add up.
    pub fn bends(&self, dt: f32) -> bool {
        let least = if self.contacts.is_empty() {
            0.0
        } else {
            f32::EPSILON / (dt * dt)
        };
        (!self.fixed_base && self.root_vel.ang.length_squared() > least)
            || (self.links.iter().skip(1)).any(|link| link.qd.length_squared() > least)
    }

    /// A joint that reached its limit turns no further.
    pub fn stop_joints(&mut self) {
        let mut stopped = false;
        for (link, &way) in self.links.iter_mut().zip(&self.stops) {
            let into = (link.qd * way).min(Vec3::ZERO);
            if into != Vec3::ZERO {
                link.qd -= into * way;
                stopped = true;
            }
        }
        if stopped {
            self.update_velocities();
        }
    }

    /// Put the body where its centre of mass falls to from where it was with the root at `from`.
    pub fn follow_arc(&mut self, from: Vec3, body: &Coast, dt: f32) {
        let drift = Vec3::from_array(self.config.gravity) * (-0.5 * dt);
        self.move_centre(from, body, drift, dt);
    }

    /// The arc of a joint can shift the centre of mass even when a contact only
    /// turns the body. Advance it by the mean linear velocity of this tick.
    pub fn move_centre(&mut self, from: Vec3, body: &Coast, drift: Vec3, dt: f32) {
        let centre = body.centre + body.velocity * dt - self.centre_of_mass();
        let to = from + (Vec3::from(centre) + drift * dt);
        let shift = to - self.root_pos;
        self.root_pos = to;
        for link in &mut self.links {
            link.world_pos += shift;
        }
    }

    /// Velocities of all links where they stand, from those of the root and the joints.
    pub fn update_velocities(&mut self) {
        for i in 0..self.links.len() {
            let above = self.links[i].parent.map(|p| self.links[p].v_local);
            let root = if self.fixed_base {
                SpatialVec::ZERO
            } else {
                self.root_vel
            };
            let link = &mut self.links[i];
            link.v_local = above.map_or(root, |above| {
                let turn = match link.joint {
                    JointKind::Fixed => Vec3A::ZERO,
                    JointKind::Revolute { axis } => {
                        Vec3A::from(axis.normalize_or(Vec3::X)) * link.qd.x
                    }
                    JointKind::Spherical => Vec3A::from(link.qd),
                };
                self.synced_parent_v[i] = above;
                let carried = link.x_parent.parent_to_child_motion(above);
                SpatialVec::new(carried.ang + turn, carried.lin)
            });
            link.world_vel =
                SpatialVec::new(link.axes * link.v_local.ang, link.axes * link.v_local.lin);
        }
        self.dirty.fill(false);
    }

    /// Centre of mass from the origin of the root, in world axes.
    pub fn centre_of_mass(&self) -> Vec3A {
        let (mut mass, mut sum) = (0.0, Vec3A::ZERO);
        for link in &self.links {
            mass += link.inertia.mass;
            sum += link.centre_from(self.root_pos) * link.inertia.mass;
        }
        sum / mass
    }

    /// Note how every link moves, before the pose changes.
    pub fn note_motion(&mut self) -> Coast {
        let mut body = Coast::default();
        self.coasting.clear();
        for link in &self.links {
            let axes = link.axes;
            let ang = link.v_local.ang;
            let spin = link.inertia.inertia * ang;
            let own = Coasting {
                velocity: axes * (link.v_local.lin + ang.cross(link.inertia.com)),
                spin: axes * spin,
                turning: ang.dot(spin),
            };
            let (mass, at) = (link.inertia.mass, link.centre_from(self.root_pos));
            body.mass += mass;
            body.centre += at * mass;
            body.velocity += own.velocity * mass;
            body.spin += own.spin + at.cross(own.velocity) * mass;
            self.coasting.push(own);
        }
        body.centre /= body.mass;
        // A fixed base takes up whatever momentum there is.
        body.velocity = if self.fixed_base {
            Vec3A::ZERO
        } else {
            body.velocity / body.mass
        };
        body.spin -= body.centre.cross(body.velocity) * body.mass;
        body
    }

    /// Velocities at the new pose from the motion noted at the old one.
    ///
    /// Every link would go on straight and keep its spin, but the joints do not let it. The motion
    /// they allow that is nearest to it, measured by mass, keeps the momentum and never has more
    /// energy. It has a little less energy and spin than before the tick. Both are given back: the
    /// spin to the body as a whole, the rest of the energy to the motion of its links in it.
    pub fn coast(&mut self, body: &Coast) {
        self.transport_motion(body, false);
    }

    /// Project the recorded motion. A swing predictor supplies the free angular
    /// momentum already in the end frame. Otherwise it is in world axes.
    pub fn transport_motion(&mut self, body: &Coast, local_spin: bool) {
        /// Share of the energy that is lost in the rounding of the rest.
        const TOLD: f32 = 1e-6;
        if self.links.is_empty() {
            return;
        }
        self.join_inertias(0.0);
        for (link, own) in self.links.iter_mut().zip(&mut self.coasting) {
            let back = link.axes.transpose();
            // From here on in the axes of the link, and `spin` is the rate: turned by the pose, it
            // has to have the energy it had.
            let spin = if local_spin {
                own.spin
            } else {
                back * own.spin
            };
            let rate = safe_inv_mat3a(link.inertia.inertia) * spin;
            let turning = rate.dot(spin);
            let keep = if turning > 0.0 {
                (own.turning / turning).sqrt()
            } else {
                0.0
            };
            own.spin = rate * keep;
            own.velocity = back * own.velocity;
            let com = link.inertia.com;
            let off = link.v_local.lin + link.v_local.ang.cross(com) - own.velocity;
            let push = off * link.inertia.mass;
            let turn = link.inertia.inertia * (link.v_local.ang - own.spin);
            link.pa = SpatialVec::new(turn + com.cross(push), push);
        }
        self.tau_scratch.fill(Vec3::ZERO);
        self.respond();
        if !self.fixed_base {
            self.root_vel = self.root_vel.plus(self.links[0].a_local);
        }
        for link in self.links.iter_mut().skip(1) {
            link.qd += link.qdd;
        }

        // Twice the energy lost, and the way every centre of mass is off that of the body.
        let (mut lost, mut centre) = (0.0, Vec3A::ZERO);
        for (link, own) in self.links.iter_mut().zip(&mut self.coasting) {
            link.v_local = link.v_local.plus(link.a_local);
            let velocity = link.v_local.lin + link.v_local.ang.cross(link.inertia.com);
            let turn = own.spin - link.v_local.ang;
            lost += link.inertia.mass * (own.velocity - velocity).length_squared()
                + turn.dot(link.inertia.inertia * turn);
            own.velocity = link.axes * velocity - body.velocity;
            centre += link.centre_from(self.root_pos) * link.inertia.mass;
        }
        centre /= body.mass;
        let (still, within, all) = if self.fixed_base {
            let all = self.energy_within(Vec3A::ZERO, Vec3A::ZERO);
            (SpatialVec::ZERO, all, all)
        } else {
            let (mut spin, mut inertia) = (Vec3A::ZERO, Mat3A::ZERO);
            for (link, own) in self.links.iter().zip(&self.coasting) {
                let axes = link.axes;
                let at = link.centre_from(self.root_pos) - centre;
                let far = at * link.inertia.mass;
                spin += axes * (link.inertia.inertia * link.v_local.ang) + far.cross(own.velocity);
                inertia += axes * link.inertia.inertia * axes.transpose()
                    + Mat3A::from_diagonal(Vec3::splat(far.dot(at)))
                    - Mat3A::from_cols(at * far.x, at * far.y, at * far.z);
            }
            let ease = safe_inv_mat3a(inertia);
            let whole = ease * spin;
            let within = self.energy_within(centre, whole);
            let missing = body.spin - spin;
            let add = ease * missing;
            // Twice the energy the missing spin takes is `share * (share * own + with)`.
            let (own, with) = (add.dot(missing), 2.0 * whole.dot(missing));
            let share = if own + with <= lost {
                1.0
            } else {
                let root = (with * with + 4.0 * own * lost).sqrt();
                if with > 0.0 {
                    2.0 * lost / (with + root)
                } else {
                    (root - with) / (2.0 * own)
                }
            };
            lost -= share * (share * own + with);
            let back = self.links[0].axes.transpose();
            let add = add * share;
            self.root_vel =
                (self.root_vel).plus(SpatialVec::new(back * add, back * centre.cross(add)));
            let whole = whole + add;
            let still = SpatialVec::new(back * whole, back * (body.velocity + centre.cross(whole)));
            (still, within, within + whole.dot(inertia * whole))
        };
        if lost > 0.0 && within > all * TOLD {
            let more = (1.0 + lost / within).sqrt();
            self.root_vel = still.plus(self.root_vel.minus(still).scale(more));
            for link in self.links.iter_mut().skip(1) {
                link.qd *= more;
            }
        }
        self.update_velocities();
    }

    /// Twice the energy of the links against a body that turns by `whole` about `centre`, with
    /// `coasting` holding the velocities of their centres of mass against that of the body.
    pub fn energy_within(&self, centre: Vec3A, whole: Vec3A) -> f32 {
        let of = |(link, own): (&super::Link, &Coasting)| {
            let at = link.centre_from(self.root_pos) - centre;
            let turn = link.v_local.ang - link.axes.transpose() * whole;
            link.inertia.mass * (own.velocity - whole.cross(at)).length_squared()
                + turn.dot(link.inertia.inertia * turn)
        };
        self.links.iter().zip(&self.coasting).map(of).sum()
    }
}

impl ArticulatedBody {
    /// A single hinge or ball has constant inertia about its pivot. With several
    /// free joints gravity sees changing lever arms even during a free swing.
    pub fn coupled_swing(&self) -> bool {
        self.fixed_base
            && self.contacts.is_empty()
            && self.config.gravity != [0.0; 3]
            && !self
                .links
                .iter()
                .any(|link| link.motor.is_some() || link.limits.is_some())
            && self
                .links
                .iter()
                .skip(1)
                .filter(|link| !matches!(link.joint, JointKind::Fixed))
                .nth(1)
                .is_some()
    }

    /// Predict the joint speeds halfway through the drift. Reorient only the
    /// frames used by ABA. The stored joint coordinates and rates stay at the
    /// beginning of the drift until integration rebuilds the actual pose.
    pub fn swing_midpoint(&mut self, dt: f32) {
        let limit = self.config.max_angular_speed.max(1.0);
        for i in 1..self.links.len() {
            let Some(parent) = self.links[i].parent else {
                continue;
            };
            let axes = self.links[parent].axes;
            let link = &mut self.links[i];
            let rate = match link.joint {
                JointKind::Fixed => Vec3::ZERO,
                JointKind::Revolute { axis } => axis.normalize_or(Vec3::X) * link.qd.x,
                JointKind::Spherical => link.qd,
            };
            let half = Quat::from_scaled_axis(rate.clamp_length_max(limit) * (0.5 * dt));
            link.x_parent.rot *= Mat3A::from_quat(half);
            link.axes = axes * link.x_parent.rot;
        }
        // Project the starting world momenta onto the intermediate pose.
        // With zero joint torque the ABA solution qdd is the midpoint rate.
        self.join_inertias(0.0);
        self.tau_scratch.fill(Vec3::ZERO);
        for (link, own) in self.links.iter_mut().zip(&mut self.coasting) {
            // In link axes free spin obeys dL/dt = L × w. A turn about L
            // contributes nothing. Using the change of joint frame here would
            // convert bending into spin about a thin link's long axis.
            let w = link.v_local.ang;
            let spin = link.inertia.inertia * w;
            let axis = spin.normalize_or_zero();
            let turn = w - axis * w.dot(axis);
            let half = Quat::from_scaled_axis(Vec3::from(turn) * (-0.5 * dt));
            let mid = half * spin;
            own.spin = half * mid;
            let linear = link.axes.transpose() * own.velocity * link.inertia.mass;
            link.pa = SpatialVec::new(-(mid + link.inertia.com.cross(linear)), -linear);
        }
        self.respond();
    }

    /// Compute the change in gravity work from shortening the predicted
    /// turn. The midpoint ABA response still holds the unconstrained twist.
    pub fn limit_swing_work(&mut self, impulse: Vec3A, limit: f32) {
        // Independent arms of a fixed base must not share a correction.
        // Use the first movable joint as each arm's index.
        self.chain_scratch.clear();
        self.chain_scratch.push(0);
        self.tau_scratch.fill(Vec3::ZERO);
        self.delta_pa_scratch[0] = SpatialVec::ZERO;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let above = link.parent.map_or(0, |p| self.chain_scratch[p]);
            let arm = if above == 0 && !matches!(link.joint, JointKind::Fixed) {
                i
            } else {
                above
            };
            self.chain_scratch.push(arm);
            let rate = link.qdd;
            let lost = match link.joint {
                JointKind::Spherical if rate.length_squared() > limit * limit => {
                    link.limited_turn(rate, limit) - rate
                }
                JointKind::Revolute { axis } => {
                    axis.normalize_or(Vec3::X) * (rate.x.clamp(-limit, limit) - rate.x)
                }
                _ => Vec3::ZERO,
            };
            let mut change = link.parent.map_or(SpatialVec::ZERO, |parent| {
                link.x_parent
                    .parent_to_child_motion(self.delta_pa_scratch[parent])
            });
            change.ang += Vec3A::from(lost);
            self.delta_pa_scratch[i] = change;
            let com = link.inertia.com;
            let delta = link.axes * (change.lin + change.ang.cross(com));
            let twist = link.a_local;
            let v = twist.lin + twist.ang.cross(com);
            self.tau_scratch[arm].x += link.inertia.mass * impulse.dot(delta);
            self.tau_scratch[arm].y += link.inertia.mass * v.length_squared();
        }
        // The smallest mass-weighted impulse with this work is parallel
        // to the midpoint linear momenta. A torque at one joint alone
        // can instead accelerate a light neighbour through the hinge.
        for (i, link) in self.links.iter().enumerate() {
            let arm = self.tau_scratch[self.chain_scratch[i]];
            let share = if arm.y > 0.0 { arm.x / arm.y } else { 0.0 };
            let change = &mut self.delta_pa_scratch[i];
            let twist = link.a_local;
            change.lin = link.axes * (twist.lin + twist.ang.cross(link.inertia.com)) * share;
        }
    }

    /// Complete the gravity kick with moment arms at the end of the swing.
    pub fn finish_swing(&mut self, impulse: Vec3A) {
        self.finish_arc(impulse, false);
    }

    /// Apply the second half kick, including any midpoint work correction.
    pub fn finish_arc(&mut self, impulse: Vec3A, clipped: bool) {
        for (i, link) in self.links.iter_mut().enumerate() {
            let kick = if clipped {
                impulse + self.delta_pa_scratch[i].lin
            } else {
                impulse
            };
            let force = link.axes.transpose() * kick * link.inertia.mass;
            link.pa = SpatialVec::new(-link.inertia.com.cross(force), -force);
        }
        self.tau_scratch.fill(Vec3::ZERO);
        self.respond();
        for link in self.links.iter_mut().skip(1) {
            link.qd += link.qdd;
        }
        self.update_velocities();
    }
}
