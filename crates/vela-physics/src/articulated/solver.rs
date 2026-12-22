//! Contact collection (`SpatialWorld::query_batch`), 3×3 Coulomb friction PGS solver,
//! and pose integration for [`super::ArticulatedBody`].
use super::{ArticulatedBody, ArticulatedContact, JointKind, JointLimits, SpatialMat, SpatialVec};
use crate::{Aabb, Filter, OrientedBox, OrientedCapsule, Shape, SpatialWorld};
use glam::{Mat3A, Quat, Vec3};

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

        // 1. Forward kinematics + world shapes + AABBs
        self.update_kinematics();
        for i in 0..n {
            let l = &self.links[i];
            let sh = l.shape.world_shape(l.world_pos, l.world_rot);
            self.shape_scratch[i] = sh;
            self.aabb_scratch[i] = sh.map_or(
                Aabb {
                    center: l.world_pos,
                    half: Vec3::ZERO,
                },
                Shape::bounds,
            );
        }

        // 2. Single batched SIMD BVH query for all links + self-collisions
        self.contacts.clear();
        let contacts = &mut self.contacts;
        let shapes = &self.shape_scratch;
        let links = &self.links;
        world.query_batch(&self.aabb_scratch, filter, |li, col, _leaf_bounds| {
            let Some(link_shape) = shapes[li] else {
                return;
            };
            if let Some((ct, pt)) = shape_contact_point(link_shape, col.shape)
                && ct.depth > 0.0
            {
                let (t1, t2) = orthonormal_basis(ct.normal);
                contacts.push(ArticulatedContact {
                    link_a: li,
                    link_b: None,
                    point: pt,
                    normal: ct.normal,
                    depth: ct.depth,
                    friction: links[li].friction,
                    restitution: links[li].restitution,
                    surface: col.surface,
                    normal_impulse: 0.0,
                    tangent_impulse: [0.0; 2],
                    push_impulse: 0.0,
                    inv_mass_n: 0.0,
                    inv_mass_t1: 0.0,
                    inv_mass_t2: 0.0,
                    t1,
                    t2,
                });
            }
        });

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
                let (t1, t2) = orthonormal_basis(ct.normal);
                self.contacts.push(ArticulatedContact {
                    link_a: a,
                    link_b: Some(b),
                    point: pt,
                    normal: ct.normal,
                    depth: ct.depth,
                    friction: self.links[a].friction.min(self.links[b].friction),
                    restitution: self.links[a].restitution.max(self.links[b].restitution),
                    surface: 0,
                    normal_impulse: 0.0,
                    tangent_impulse: [0.0; 2],
                    push_impulse: 0.0,
                    inv_mass_n: 0.0,
                    inv_mass_t1: 0.0,
                    inv_mass_t2: 0.0,
                    t1,
                    t2,
                });
            }
        }

        // 3. Featherstone ABA forward dynamics -> unconstrained velocity update
        self.compute_aba();
        if !self.fixed_base {
            self.root_vel = self.root_vel.plus(self.links[0].a_local.scale(dt));
        }
        for l in self.links.iter_mut().skip(1) {
            l.qd += l.qdd * dt;
        }
        self.update_kinematics();

        // 4. Precompute 3×3 Delassus effective inverse masses per contact
        for c in 0..self.contacts.len() {
            let ct = self.contacts[c];
            let mut k = self.effective_inv_mass_3x3(ct.link_a, ct.point);
            if let Some(lb) = ct.link_b {
                k += self.effective_inv_mass_3x3(lb, ct.point);
            }
            let kn = ct.normal.dot(k * ct.normal);
            let kt1 = ct.t1.dot(k * ct.t1);
            let kt2 = ct.t2.dot(k * ct.t2);
            self.contacts[c].inv_mass_n = if kn > 1e-8 { kn.recip() } else { 0.0 };
            self.contacts[c].inv_mass_t1 = if kt1 > 1e-8 { kt1.recip() } else { 0.0 };
            self.contacts[c].inv_mass_t2 = if kt2 > 1e-8 { kt2.recip() } else { 0.0 };
        }

        // 5. Projected Gauss-Seidel (PGS) 3×3 Coulomb friction contact solver with O(depth) impulse propagation
        let iters = self.config.solver_iterations.max(1);
        let baumgarte = self.config.baumgarte;
        let slop = self.config.slop;
        let inv_dt = dt.recip();
        for _ in 0..iters {
            for c in 0..self.contacts.len() {
                let ct = self.contacts[c];
                self.ensure_velocity_fresh(ct.link_a);
                let mut v_rel = self.point_velocity(ct.link_a, ct.point);
                if let Some(lb) = ct.link_b {
                    self.ensure_velocity_fresh(lb);
                    v_rel -= self.point_velocity(lb, ct.point);
                }

                // Normal impulse with Baumgarte penetration bias + restitution
                let vn = v_rel.dot(ct.normal);
                let bias = (ct.depth - slop).max(0.0) * (baumgarte * inv_dt);
                let bounce = if vn < -0.5 { -ct.restitution * vn } else { 0.0 };
                let target_vn = bias.max(bounce);
                let dn = (target_vn - vn) * ct.inv_mass_n;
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
                    let imp_t = ct.t1 * dt1 + ct.t2 * dt2;
                    if imp_t.length_squared() > 1e-14 {
                        self.apply_world_impulse(ct.link_a, imp_t, ct.point);
                        if let Some(lb) = ct.link_b {
                            self.apply_world_impulse(lb, -imp_t, ct.point);
                        }
                    }
                }
            }
        }

        // 6. Clamp extreme velocities & integrate poses (exponential map on SO(3))
        let max_lin = self.config.max_linear_speed;
        let max_ang = self.config.max_angular_speed;
        if !self.fixed_base {
            let lin_speed = self.root_vel.lin.length();
            if lin_speed > max_lin {
                self.root_vel.lin *= max_lin / lin_speed;
            }
            let ang_speed = self.root_vel.ang.length();
            if ang_speed > max_ang {
                self.root_vel.ang *= max_ang / ang_speed;
            }
            let v_world_lin = self.root_rot * Vec3::from(self.root_vel.lin);
            let v_world_ang = self.root_rot * Vec3::from(self.root_vel.ang);
            self.root_pos += v_world_lin * dt;
            self.root_rot = (Quat::from_scaled_axis(v_world_ang * dt) * self.root_rot).normalize();
        }
        for l in self.links.iter_mut().skip(1) {
            match l.joint {
                JointKind::Fixed => {}
                JointKind::Revolute { .. } => {
                    l.qd.x = l.qd.x.clamp(-max_ang, max_ang);
                    l.q_angle += l.qd.x * dt;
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
                    l.q_quat = (l.q_quat * Quat::from_scaled_axis(l.qd * dt)).normalize();
                }
            }
        }
        self.update_kinematics();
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
            // Represent OBB contact via longest-axis oriented capsule approximation against triangles/shapes,
            // or exact sphere/box flip when `b` is a sphere/capsule.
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
                _ => {
                    let r = obb.half.min_element();
                    let h = (obb.half - Vec3::splat(r)).max(Vec3::ZERO);
                    let axis = if h.x >= h.y && h.x >= h.z {
                        Vec3::X * h.x
                    } else if h.y >= h.z {
                        Vec3::Y * h.y
                    } else {
                        Vec3::Z * h.z
                    };
                    let half = obb.rotation.normalize() * axis;
                    OrientedCapsule::new(obb.center - half, obb.center + half, r.max(1e-4))
                        .contact_point(b)
                }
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

#[inline]
pub fn safe_inv_mat3a(m: Mat3A) -> Mat3A {
    let det = m.determinant();
    if det.abs() > 1e-12 && det.is_finite() {
        m.inverse()
    } else {
        let reg = m + Mat3A::from_diagonal(Vec3::splat(1e-4));
        reg.inverse()
    }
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
