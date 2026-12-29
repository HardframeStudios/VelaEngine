//! Articulated Body Algorithm: how forces, or a change of momentum, move all links at once.
use super::{ArticulatedBody, JointKind, SpatialInertia, SpatialVec, safe_inv_mat3a, solve_6x6};
use glam::{Mat3A, Vec3, Vec3A};

impl SpatialInertia {
    /// Momentum of a body that moves with `v`, both about the origin of the link.
    #[inline]
    pub fn momentum(&self, v: SpatialVec) -> SpatialVec {
        let lin = (v.lin + v.ang.cross(self.com)) * self.mass;
        SpatialVec::new(self.inertia * v.ang + self.com.cross(lin), lin)
    }
}

impl super::Link {
    /// Centre of mass from the point `origin`, in world axes.
    #[inline]
    pub fn centre_from(&self, origin: Vec3) -> Vec3A {
        Vec3A::from(self.world_pos - origin) + self.axes * self.inertia.com
    }
}

impl ArticulatedBody {
    /// Three-pass `O(n)` Featherstone Articulated Body Algorithm computing joint accelerations
    /// and caching articulated body inertias `ia` and projections for `O(depth)` impulse solves.
    pub fn compute_aba(&mut self) {
        self.compute_aba_with_dt(0.0);
    }

    /// Three-pass `O(n)` Featherstone ABA with optional implicit joint damping `(D + k_d * dt)`
    /// for unconditional stability at stiff motor/limit gains and small limb inertias.
    pub fn compute_aba_with_dt(&mut self, dt: f32) {
        self.join_inertias(dt);
        self.load_forces(dt);
        // What the links would accelerate by if no joint did: the turn of the links above.
        for i in 0..self.links.len() {
            let above = (self.links[i].parent).map(|p| self.delta_pa_scratch[p]);
            let link = &mut self.links[i];
            let bias = above.map_or(SpatialVec::ZERO, |above| {
                (link.x_parent.parent_to_child_motion(above)).plus(link.c_local)
            });
            let turned = link
                .v_local
                .cross_force(link.inertia.momentum(link.v_local));
            link.pa = link.pa.plus(turned).plus(link.inertia.momentum(bias));
            self.delta_pa_scratch[i] = bias;
        }
        self.respond();
        for (link, &bias) in self.links.iter_mut().zip(&self.delta_pa_scratch) {
            link.a_local = link.a_local.plus(bias);
        }
    }

    /// Inertia of every link together with all below it, with the damping of joints over `dt`.
    pub fn join_inertias(&mut self, dt: f32) {
        for link in &mut self.links {
            link.ia = link.inertia.spatial_mat();
        }
        for i in (1..self.links.len()).rev() {
            let Some(p) = self.links[i].parent else {
                continue;
            };
            let hold = if dt > 0.0 {
                self.joint_damping(i) * dt
            } else {
                0.0
            };
            let l = &mut self.links[i];
            l.hold = hold;
            let projected = match l.joint {
                JointKind::Fixed => l.ia,
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let u = l.ia.mul_vec(s);
                    let d = (s.dot(u).max(l.ia.least_turn()) + hold).max(f32::MIN_POSITIVE);
                    l.u1 = u;
                    l.d_inv_1 = d.recip();
                    l.ia.sub_outer_1(u, l.d_inv_1)
                }
                JointKind::Spherical => {
                    // S = [I_3; 0_3] in child frame -> U = [I_A.a; I_A.b^T], D = I_A.a + k_d * dt * I
                    l.u3_ang = l.ia.a;
                    l.u3_lin = l.ia.b.transpose();
                    let d = if hold > 0.0 {
                        l.ia.a + Mat3A::from_diagonal(Vec3::splat(hold))
                    } else {
                        l.ia.a
                    };
                    l.d_inv_3 = safe_inv_mat3a(d);
                    l.ia.past_ball(l.d_inv_3, hold)
                }
            };
            let free = hold == 0.0 && matches!(l.joint, JointKind::Spherical);
            let projected = if free {
                l.x_parent.joint_to_parent_mass(projected.d)
            } else {
                l.x_parent.child_to_parent_inertia(&projected)
            };
            self.links[p].ia = self.links[p].ia.plus(&projected);
        }
    }

    /// Gravity, damping and the torques of joints as the forces [`Self::respond`] answers.
    pub fn load_forces(&mut self, dt: f32) {
        self.load_with_gravity(dt, Vec3A::from_array(self.config.gravity));
    }

    /// Apply a share of gravity with the full motor and damping forces.
    pub fn load_with_gravity(&mut self, dt: f32, grav: Vec3A) {
        // Rates per second, the same for a link of any size. Divided like this they keep the share
        // `1 / (1 + rate * dt)` of a velocity and never turn it around.
        let damp = |rate: f32| rate.max(0.0) / (1.0 + rate.max(0.0) * dt.max(0.0));
        let lin_damp = damp(self.config.linear_damping);
        let ang_damp = damp(self.config.angular_damping_rate);
        for l in &mut self.links {
            let momentum = l.inertia.momentum(l.v_local);
            let f_g = l.axes.transpose() * grav * l.inertia.mass;
            // Damping takes its share of the momentum at the centre of mass and of the spin about
            // it, which is `momentum.ang - com × momentum.lin`.
            let arm = f_g + momentum.lin * (ang_damp - lin_damp);
            l.pa = SpatialVec::new(
                momentum.ang * ang_damp - l.inertia.com.cross(arm),
                momentum.lin * lin_damp - f_g,
            );
        }
        for i in 1..self.links.len() {
            self.tau_scratch[i] = self.joint_torque(i);
        }
    }

    /// Changes `a_local` and `qdd` of all links that answer the forces `-pa` on them and the
    /// torques `tau_scratch` in their joints, after [`Self::join_inertias`].
    pub fn respond(&mut self) {
        for i in (1..self.links.len()).rev() {
            let Some(p) = self.links[i].parent else {
                continue;
            };
            let tau = self.tau_scratch[i];
            let l = &self.links[i];
            let projected = match l.joint {
                JointKind::Fixed => l.pa,
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    l.pa.plus(l.u1.scale((tau.x - s.dot(l.pa)) * l.d_inv_1))
                }
                JointKind::Spherical => {
                    let tau = Vec3A::from(tau);
                    let du = l.d_inv_3 * (tau - l.pa.ang);
                    // `pa.ang + I_A.a * du` without the difference of large torques.
                    SpatialVec::new(tau - du * l.hold, l.pa.lin + l.u3_lin * du)
                }
            };
            let projected = l.x_parent.child_to_parent_force(projected);
            self.links[p].pa = self.links[p].pa.plus(projected);
        }
        if let Some(root) = self.links.first_mut() {
            root.a_local = if self.fixed_base {
                SpatialVec::ZERO
            } else {
                solve_6x6(&root.ia, root.pa.scale(-1.0))
            };
        }
        for i in 1..self.links.len() {
            let Some(p) = self.links[i].parent else {
                continue;
            };
            let above = self.links[p].a_local;
            let tau = self.tau_scratch[i];
            let l = &mut self.links[i];
            let carried = l.x_parent.parent_to_child_motion(above);
            match l.joint {
                JointKind::Fixed => {
                    l.qdd = Vec3::ZERO;
                    l.a_local = carried;
                }
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let qdd = (tau.x - s.dot(l.pa) - l.u1.dot(carried)) * l.d_inv_1;
                    l.qdd = Vec3::new(qdd, 0.0, 0.0);
                    l.a_local = carried.plus(s.scale(qdd));
                }
                JointKind::Spherical => {
                    let held =
                        l.u3_ang.transpose() * carried.ang + l.u3_lin.transpose() * carried.lin;
                    let qdd = l.d_inv_3 * (Vec3A::from(tau) - l.pa.ang - held);
                    l.qdd = Vec3::from(qdd);
                    l.a_local = carried.plus(SpatialVec::new(qdd, Vec3A::ZERO));
                }
            }
        }
    }
}
