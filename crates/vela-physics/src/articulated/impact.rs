//! A simultaneous normal impact followed by sliding and support.
use super::{ArticulatedBody, SpatialVec};
use glam::{Vec3, Vec3A};

impl ArticulatedBody {
    /// Fixed roots have no response to factor.
    pub fn root_solve(&self) -> Option<super::RootSolve> {
        self.links
            .first()
            .filter(|_| !self.fixed_base)
            .map(|link| super::RootSolve::new(&link.ia))
    }

    /// Incoming normal speed above which the solver treats a contact as an impact, m/s.
    pub const IMPACT_SPEED: f32 = 0.5;

    /// Gravity and motor torques act after the impact. In particular a ball
    /// heading for the floor at rest must not rebound from this tick's gravity.
    pub fn prepare_contacts(&mut self, dt: f32) -> bool {
        let mut impact = false;
        for i in 0..self.contacts.len() {
            let speed = self.contact_speed(i);
            let ct = &mut self.contacts[i];
            if speed < -Self::IMPACT_SPEED {
                // Use the independent split-impulse field to find a compression direction.
                ct.push_bias = -speed;
                impact = true;
            } else if ct.depth <= 0.0 {
                ct.restitution_bias = ct.depth / dt;
            }
        }
        self.join_inertias(dt);
        if !self.contacts.is_empty() {
            self.contact_masses();
        }
        impact
    }

    /// Diagonal entries of the relative Delassus block in the contact frame.
    pub fn contact_masses(&mut self) {
        let root = self.root_solve();
        for c in 0..self.contacts.len() {
            let ct = self.contacts[c];
            let mut k = self.contact_response(ct.link_a, ct.point, root.as_ref());
            if let Some(lb) = ct.link_b {
                let k_bb = self.contact_response(lb, ct.point, root.as_ref());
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
        }
    }

    /// The normal solver gives the direction p of compression. Along it the relative
    /// speed is -A + B x. A = p·closing and B = p·Kp. Maximum compression is at x = A / B,
    /// even when the last sweep did not bring every closing speed to zero.
    pub fn rebound(&mut self, iters: usize) {
        self.clear_pushes();
        self.solve_pushes(iters);
        let (mut approach, mut response, mut rebound) = (0.0, 0.0, 0.0);
        for ct in &self.contacts {
            if ct.push_impulse == 0.0 {
                continue;
            }
            let mut delta = self.point_push_velocity(ct.link_a, ct.point);
            if let Some(other) = ct.link_b {
                delta -= self.point_push_velocity(other, ct.point);
            }
            let work = ct.push_impulse * ct.push_bias;
            approach += work;
            rebound += work * ct.restitution.clamp(0.0, 1.0);
            response += ct.push_impulse * ct.normal.dot(delta);
        }
        if response <= 0.0 {
            return;
        }

        // Compression stores A² / (2 B). Friction and closing neighbours may
        // change the velocity along p while the normal load is held.
        self.add_normal(approach / response);
        self.solve_contacts::<true>(iters);
        if rebound > 0.0 {
            let speed: f32 = self
                .contacts
                .iter()
                .enumerate()
                .map(|(i, ct)| ct.push_impulse * self.contact_speed(i))
                .sum();
            // Return e² times the stored work. Solve B x² + 2 speed x = (e A)² / B
            // for a positive expansion impulse x p. Avoid cancellation for speed > 0.
            let root = speed.hypot(rebound);
            let release = if speed > 0.0 {
                rebound * (rebound / (root + speed))
            } else {
                root - speed
            };
            self.add_normal(release / response);
            self.solve_contacts::<true>(iters);
        }
    }

    /// Apply a multiple of the combined normal impulse and its tree response.
    pub fn add_normal(&mut self, scale: f32) {
        self.root_vel = self.root_vel.plus(self.push_root_vel.scale(scale));
        for (link, delta) in self.links.iter_mut().zip(&self.push_qd).skip(1) {
            link.qd += *delta * scale;
        }
        self.update_velocities();
        for c in &mut self.contacts {
            c.normal_impulse += c.push_impulse * scale;
        }
    }

    /// Only compress where the forces of the tick would drive a point into the floor.
    pub fn finish_impact(&mut self, iters: usize) {
        let mut pressing = false;
        for i in 0..self.contacts.len() {
            let speed = self.contact_speed(i);
            let c = &mut self.contacts[i];
            pressing |= speed < c.restitution_bias;
            if c.push_impulse > 0.0 && c.restitution > 0.0 {
                c.restitution_bias = speed.max(0.0);
            }
            // Keep the instantaneous part separate until support is known.
            c.push_impulse = c.normal_impulse;
        }
        if pressing {
            self.solve_contacts::<true>(iters);
        }
    }

    /// During an impact no normal impulse is retracted. Each friction step projects
    /// from a feasible point into a disk which can only grow.
    pub fn solve_contacts<const IMPACT: bool>(&mut self, iters: usize) {
        let root = self.root_solve();
        for _ in 0..iters {
            let mut changed = false;
            for c in 0..self.contacts.len() {
                let ct = self.contacts[c];
                let mut velocity = self.relative_velocity_a(&ct);
                let vn = velocity.dot(ct.normal.into());
                let dn = (ct.restitution_bias.min(0.0) - vn) * ct.inv_mass_n;
                let old_n = ct.normal_impulse;
                let new_n = (old_n + dn).max(if IMPACT { old_n } else { 0.0 });
                let applied_n = new_n - old_n;
                self.contacts[c].normal_impulse = new_n;
                if applied_n.abs() > 1e-8 {
                    changed = true;
                    self.apply_contact::<false>(
                        &ct,
                        Vec3A::from(ct.normal) * applied_n,
                        root.as_ref(),
                    );
                }

                // Coulomb cone friction (2 tangent axes clamped to mu * normal_impulse)
                let max_f = ct.friction.max(0.0) * new_n;
                if max_f > 1e-8 || ct.tangent_impulse != [0.0; 2] {
                    if applied_n.abs() > 1e-8 {
                        velocity = self.relative_velocity_a(&ct);
                    }
                    let [old_t1, old_t2] = ct.tangent_impulse;
                    // Project with a common step s. The largest eigenvalue of
                    // K_tt is at most its trace <= 2/s. Projection gives
                    // v_t·d <= -|d|²/s, so d cannot do positive work.
                    let (a, b) = if IMPACT {
                        let step = ct.inv_mass_t1.min(ct.inv_mass_t2);
                        (step, step)
                    } else {
                        (ct.inv_mass_t1, ct.inv_mass_t2)
                    };
                    let mut new_t1 = old_t1 - velocity.dot(ct.t1.into()) * a;
                    let mut new_t2 = old_t2 - velocity.dot(ct.t2.into()) * b;
                    // Inside the inscribed diamond the impulse already fits the disk.
                    if new_t1.abs() + new_t2.abs() > max_f {
                        let mag = new_t1.hypot(new_t2);
                        if mag > max_f {
                            let scale = max_f / mag;
                            new_t1 *= scale;
                            new_t2 *= scale;
                        }
                    }
                    let dt1 = new_t1 - old_t1;
                    let dt2 = new_t2 - old_t2;
                    self.contacts[c].tangent_impulse = [new_t1, new_t2];
                    if dt1.abs() + dt2.abs() > 1e-8 {
                        changed = true;
                        self.apply_contact::<false>(
                            &ct,
                            Vec3A::from(ct.t1) * dt1 + Vec3A::from(ct.t2) * dt2,
                            root.as_ref(),
                        );
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.flush_velocities();
        for l in &mut self.links {
            l.world_vel = SpatialVec::new(l.axes * l.v_local.ang, l.axes * l.v_local.lin);
        }
    }

    /// The caller just read the contact velocity, so the first link is fresh.
    /// For a self contact, the first impulse can invalidate the other link.
    #[inline(always)]
    pub fn apply_contact<const PUSH: bool>(
        &mut self,
        ct: &super::ArticulatedContact,
        impulse: Vec3A,
        root: Option<&super::RootSolve>,
    ) {
        self.apply_local_impulse::<PUSH, false>(ct.link_a, impulse, ct.point, root);
        if let Some(other) = ct.link_b {
            self.apply_impulse::<PUSH>(other, (-impulse).into(), ct.point, root);
        }
    }

    /// Relative point velocity including any deferred change of an ancestor.
    #[inline]
    pub fn relative_velocity(&mut self, ct: &super::ArticulatedContact) -> Vec3 {
        self.relative_velocity_a(ct).into()
    }

    #[inline]
    pub fn relative_velocity_a(&mut self, ct: &super::ArticulatedContact) -> Vec3A {
        self.ensure_velocity_fresh(ct.link_a);
        let velocity = |l: &super::Link| {
            let r = glam::Vec3A::from(ct.point - l.world_pos);
            l.axes * l.v_local.lin + (l.axes * l.v_local.ang).cross(r)
        };
        let mut v_rel = velocity(&self.links[ct.link_a]);
        if let Some(lb) = ct.link_b {
            self.ensure_velocity_fresh(lb);
            v_rel -= velocity(&self.links[lb]);
        } else {
            v_rel -= Vec3A::from(ct.floor_velocity);
        }
        v_rel
    }

    /// Centre-of-mass momentum of the separate displacement field.
    pub fn push_momentum(&self) -> glam::Vec3A {
        self.links
            .iter()
            .map(|link| {
                let v = link.push_vel;
                link.axes * (v.lin + v.ang.cross(link.inertia.com)) * link.inertia.mass
            })
            .sum()
    }

    /// Reset the independent velocity field used for normal compression and overlap.
    pub fn clear_pushes(&mut self) {
        self.push_root_vel = SpatialVec::ZERO;
        self.push_qd.fill(Vec3::ZERO);
        self.push_synced_parent_v.fill(SpatialVec::ZERO);
        self.push_dirty.fill(false);
        for l in &mut self.links {
            l.push_vel = SpatialVec::ZERO;
        }
    }

    /// Normal projected Gauss-Seidel in the independent velocity field.
    pub fn solve_pushes(&mut self, iters: usize) {
        let root = self.root_solve();
        for _ in 0..iters {
            let mut changed = false;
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
                    changed = true;
                    self.apply_contact::<true>(
                        &ct,
                        Vec3A::from(ct.normal) * applied,
                        root.as_ref(),
                    );
                }
            }
            if !changed {
                break;
            }
        }
        self.flush_push_velocities();
    }
}
