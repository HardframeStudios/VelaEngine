//! Opt-in Featherstone Articulated Body Algorithm (ABA) for active ragdolls and articulated characters.
//!
//! Features reduced-coordinate 6D spatial dynamics, 1-DOF revolute and 3-DOF spherical motorized
//! joints with limits, `O(depth)` lazy impulse propagation, 3×3 Coulomb friction PGS contact
//! solving, split-impulse penetration recovery, and zero-allocation [`SpatialWorld::query_batch`]
//! environment collision.
pub mod solver;
pub mod spatial;
pub mod trail;

pub use solver::*;
pub use trail::*;

use crate::{Aabb, OrientedBox, OrientedCapsule, Shape, Sphere};
use glam::{Mat3, Mat3A, Quat, Vec3, Vec3A};
pub use spatial::{SpatialInertia, SpatialMat, SpatialTransform, SpatialVec};

/// Joint degree-of-freedom topology connecting a link to its parent.
#[derive(Clone, Copy, Debug)]
pub enum JointKind {
    /// Rigidly welded (`0` DOF).
    Fixed,
    /// 1-DOF hinge rotating around unit `axis` in the joint's local frame.
    Revolute { axis: Vec3 },
    /// 3-DOF ball/spherical joint parameterized by a unit quaternion.
    Spherical,
}

/// Optional angular limits for revolute or spherical joints.
#[derive(Clone, Copy, Debug)]
pub enum JointLimits {
    /// Allowed angle range `[min, max]` in radians for [`JointKind::Revolute`].
    Revolute { min: f32, max: f32 },
    /// Swing-twist cone limits in radians for [`JointKind::Spherical`].
    /// Twist is measured around local `+Y`; swing is bounded by ellipse `(sy/swing_x, sz/swing_z)`.
    Spherical {
        swing_x: f32,
        swing_z: f32,
        twist_min: f32,
        twist_max: f32,
    },
}

/// Proportional-derivative (PD) active-ragdoll muscle actuator for a joint.
#[derive(Clone, Copy, Debug)]
pub struct JointMotor {
    pub target_angle: f32,
    pub target_quat: Quat,
    pub stiffness: f32,
    pub damping: f32,
    pub max_torque: f32,
}

impl Default for JointMotor {
    fn default() -> Self {
        Self {
            target_angle: 0.0,
            target_quat: Quat::IDENTITY,
            stiffness: 0.0,
            damping: 0.0,
            max_torque: 0.0,
        }
    }
}

/// Collision shape attached in a link's local frame.
#[derive(Clone, Copy, Debug)]
pub enum LinkShape {
    None,
    Sphere {
        offset: Vec3,
        radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
    Box {
        offset: Vec3,
        half: Vec3,
        rotation: Quat,
    },
}

impl LinkShape {
    /// Convert this local link shape into a world-space [`Shape`] using the link pose.
    #[inline]
    pub fn world_shape(self, pos: Vec3, rot: Quat) -> Option<Shape> {
        match self {
            Self::None => None,
            Self::Sphere { offset, radius } => Some(Shape::Sphere(Sphere {
                center: pos + rot * offset,
                radius,
            })),
            Self::Capsule { a, b, radius } => Some(Shape::OrientedCapsule(OrientedCapsule {
                a: pos + rot * a,
                b: pos + rot * b,
                radius,
            })),
            Self::Box {
                offset,
                half,
                rotation,
            } => Some(Shape::OrientedBox(OrientedBox {
                center: pos + rot * offset,
                half,
                rotation: (rot * rotation).normalize(),
            })),
        }
    }
}

/// One rigid link inside an [`ArticulatedBody`]. Parent index is always strictly `< self_index`.
#[derive(Clone, Debug)]
pub struct Link {
    pub parent: Option<usize>,
    /// Joint pivot position in parent link's local frame (`Vec3::ZERO` for root).
    pub parent_to_joint: Vec3,
    /// Rest rotation from parent frame to joint frame.
    pub joint_rest: Quat,
    pub joint: JointKind,
    pub limits: Option<JointLimits>,
    pub motor: Option<JointMotor>,
    pub inertia: SpatialInertia,
    pub shape: LinkShape,
    pub restitution: f32,
    pub friction: f32,
    // Generalized coordinates & velocities
    pub q_angle: f32,
    pub q_quat: Quat,
    /// Joint velocity: `qd.x` for 1-DOF revolute, `qd` (angular velocity in child frame) for 3-DOF spherical.
    pub qd: Vec3,
    // Derived kinematics (updated by `update_kinematics`)
    pub world_pos: Vec3,
    pub world_rot: Quat,
    pub world_vel: SpatialVec,
    pub x_parent: SpatialTransform,
    pub v_local: SpatialVec,
    pub c_local: SpatialVec,
    // Cached ABA intermediates for O(depth) lazy impulse propagation
    pub ia: SpatialMat,
    pub pa: SpatialVec,
    pub u1: SpatialVec,
    pub d_inv_1: f32,
    pub u3_ang: Mat3A,
    pub u3_lin: Mat3A,
    pub d_inv_3: Mat3A,
    pub qdd: Vec3,
    pub a_local: SpatialVec,
    /// Accumulated split-impulse position bias velocity (cleared each substep).
    pub push_vel: SpatialVec,
}

impl Link {
    /// Construct a link attached to `parent` with the given joint, inertia, and collision shape.
    pub fn new(
        parent: Option<usize>,
        parent_to_joint: Vec3,
        joint: JointKind,
        inertia: SpatialInertia,
        shape: LinkShape,
    ) -> Self {
        Self {
            parent,
            parent_to_joint,
            joint_rest: Quat::IDENTITY,
            joint,
            limits: None,
            motor: None,
            inertia,
            shape,
            restitution: 0.05,
            friction: 0.65,
            q_angle: 0.0,
            q_quat: Quat::IDENTITY,
            qd: Vec3::ZERO,
            world_pos: Vec3::ZERO,
            world_rot: Quat::IDENTITY,
            world_vel: SpatialVec::ZERO,
            x_parent: SpatialTransform::IDENTITY,
            v_local: SpatialVec::ZERO,
            c_local: SpatialVec::ZERO,
            ia: SpatialMat::ZERO,
            pa: SpatialVec::ZERO,
            u1: SpatialVec::ZERO,
            d_inv_1: 0.0,
            u3_ang: Mat3A::ZERO,
            u3_lin: Mat3A::ZERO,
            d_inv_3: Mat3A::ZERO,
            qdd: Vec3::ZERO,
            a_local: SpatialVec::ZERO,
            push_vel: SpatialVec::ZERO,
        }
    }

    pub const fn with_limits(mut self, limits: JointLimits) -> Self {
        self.limits = Some(limits);
        self
    }

    pub const fn with_motor(mut self, motor: JointMotor) -> Self {
        self.motor = Some(motor);
        self
    }

    pub const fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub const fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution;
        self
    }
}

/// Solver and integration parameters for [`ArticulatedBody`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct ArticulatedConfig {
    pub gravity: [f32; 3],
    /// Rate at which a link loses velocity, 1/s.
    pub linear_damping: f32,
    /// Rate at which a link loses spin, 1/s, the same for a link of any size. The default suits a
    /// doll of human size: it also hides that a doll with loose joints gains energy at 30 Hz. Set
    /// less for a single body that rolls or spins through the air.
    pub angular_damping: f32,
    pub solver_iterations: usize,
    pub baumgarte: f32,
    pub slop: f32,
    pub max_linear_speed: f32,
    pub max_angular_speed: f32,
    pub limit_stiffness: f32,
    pub limit_damping: f32,
}

impl Default for ArticulatedConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            linear_damping: 0.04,
            angular_damping: 8.0,
            solver_iterations: 8,
            baumgarte: 0.25,
            slop: 0.002,
            max_linear_speed: 40.0,
            max_angular_speed: 35.0,
            limit_stiffness: 220.0,
            limit_damping: 18.0,
        }
    }
}

/// Contact constraint generated during [`ArticulatedBody::step_world`].
#[derive(Clone, Copy, Debug)]
pub struct ArticulatedContact {
    pub link_a: usize,
    /// `None` for environment contact, `Some(idx)` for self-collision against link `idx`.
    pub link_b: Option<usize>,
    pub point: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub friction: f32,
    pub restitution: f32,
    pub surface: u32,
    pub normal_impulse: f32,
    pub tangent_impulse: [f32; 2],
    pub push_impulse: f32,
    /// Speed at which the contact has to part after a bounce.
    pub restitution_bias: f32,
    /// Speed at which the rest of the overlap is pushed out.
    pub push_bias: f32,
    pub inv_mass_n: f32,
    pub inv_mass_t1: f32,
    pub inv_mass_t2: f32,
    pub t1: Vec3,
    pub t2: Vec3,
    /// Speed of the floor at `point`: the contact holds the link against it. Zero if it stands or
    /// has just jumped, which moves the link and must not throw it, and between two links.
    pub floor_velocity: Vec3,
}

/// Tree-structured multi-body articulated character driven by Featherstone's ABA.
#[derive(Clone, Debug)]
pub struct ArticulatedBody {
    pub links: Vec<Link>,
    pub root_pos: Vec3,
    pub root_rot: Quat,
    /// Floating base spatial velocity `[angular; linear]` in root local frame.
    pub root_vel: SpatialVec,
    pub fixed_base: bool,
    pub config: ArticulatedConfig,
    /// Optional non-adjacent link index pairs tested for self-collision.
    pub self_pairs: Vec<(u16, u16)>,
    /// Reusable preallocated scratch buffers (zero steady-state allocations).
    pub aabb_scratch: Vec<Aabb>,
    pub shape_scratch: Vec<Option<Shape>>,
    /// Shape and bounds of each link a tick ago: the side of a triangle to push it to. Of a link
    /// past a triangle they stay where it was before that, and go along with the triangle.
    pub from_shapes: Vec<Option<Shape>>,
    pub from_bounds: Vec<Aabb>,
    /// Bounds of the way of each link in this tick.
    pub sweep_scratch: Vec<Aabb>,
    /// Links that are past a triangle, with where they came from.
    pub crossed: Vec<(usize, Shape)>,
    /// Floors the links touched in this tick and the last one, and those near them if it `looked`.
    pub floors: Vec<FloorMove>,
    pub last_floors: Vec<FloorMove>,
    pub looked: bool,
    /// [`crate::SpatialWorld::epoch`] of the last step.
    pub last_epoch: u64,
    /// Where the last step left the root.
    pub last_root: Option<(Vec3, Quat)>,
    pub contacts: Vec<ArticulatedContact>,
    pub chain_scratch: Vec<usize>,
    pub delta_pa_scratch: Vec<SpatialVec>,
    pub dirty: Vec<bool>,
    /// Parent local velocity last propagated into each link for exact `O(depth)` lazy updates.
    pub synced_parent_v: Vec<SpatialVec>,
    /// Cached per-link joint torque computed once in Pass 2 of [`Self::compute_aba`].
    pub tau_scratch: Vec<Vec3>,
    /// Split-impulse pseudo-velocity for the floating root (never pollutes [`Self::root_vel`]).
    pub push_root_vel: SpatialVec,
    /// Split-impulse joint pseudo-velocities (never pollute [`Link::qd`]).
    pub push_qd: Vec<Vec3>,
    /// Parent push velocity last propagated into each link during split-impulse solving.
    pub push_synced_parent_v: Vec<SpatialVec>,
    pub push_dirty: Vec<bool>,
}

impl ArticulatedBody {
    /// Create a floating-base articulated body from topologically ordered `links` (`parent < i`).
    ///
    /// Sanitizes invalid topology (`links[0].parent = None`, any `parent >= i` clamped to `Some(0)`)
    /// so malformed graphs can never panic or loop infinitely.
    pub fn new(mut links: Vec<Link>, root_pos: Vec3, root_rot: Quat) -> Self {
        if let Some(root) = links.first_mut() {
            root.parent = None;
        }
        for (i, link) in links.iter_mut().enumerate().skip(1) {
            match link.parent {
                Some(p) if p < i => {}
                _ => link.parent = Some(0),
            }
        }
        let n = links.len();
        let root_rot = crate::OrientedBox::unit(root_rot);
        let mut body = Self {
            links,
            root_pos: if root_pos.is_finite() {
                root_pos
            } else {
                Vec3::ZERO
            },
            root_rot,
            root_vel: SpatialVec::ZERO,
            fixed_base: false,
            config: ArticulatedConfig::default(),
            self_pairs: Vec::new(),
            aabb_scratch: vec![
                Aabb {
                    center: Vec3::ZERO,
                    half: Vec3::splat(-1.0),
                };
                n
            ],
            shape_scratch: vec![None; n],
            from_shapes: vec![None; n],
            from_bounds: Vec::with_capacity(n),
            sweep_scratch: Vec::with_capacity(n),
            crossed: Vec::with_capacity(n),
            floors: Vec::with_capacity(n * 4 + NEAR),
            last_floors: Vec::with_capacity(n * 4 + NEAR),
            looked: false,
            last_epoch: 0,
            last_root: None,
            contacts: Vec::with_capacity(n * 4),
            chain_scratch: Vec::with_capacity(n),
            delta_pa_scratch: vec![SpatialVec::ZERO; n],
            dirty: vec![false; n],
            synced_parent_v: vec![SpatialVec::ZERO; n],
            tau_scratch: vec![Vec3::ZERO; n],
            push_root_vel: SpatialVec::ZERO,
            push_qd: vec![Vec3::ZERO; n],
            push_synced_parent_v: vec![SpatialVec::ZERO; n],
            push_dirty: vec![false; n],
        };
        body.update_kinematics();
        body
    }

    /// Forward kinematics pass computing world poses, local transforms, spatial velocities,
    /// and bias accelerations for every link in topological order.
    pub fn update_kinematics(&mut self) {
        let n = self.links.len();
        if n == 0 {
            return;
        }
        let root_rot = self.root_rot.normalize();
        self.root_rot = root_rot;
        for i in 0..n {
            let parent = self.links[i].parent;
            if let Some(p) = parent {
                let p_pos = self.links[p].world_pos;
                let p_rot = self.links[p].world_rot;
                let p_vel = self.links[p].v_local;
                let link = &mut self.links[i];
                let q_joint = match link.joint {
                    JointKind::Fixed => Quat::IDENTITY,
                    JointKind::Revolute { axis } => {
                        Quat::from_axis_angle(axis.normalize_or(Vec3::X), link.q_angle)
                    }
                    JointKind::Spherical => {
                        link.q_quat = link.q_quat.normalize();
                        link.q_quat
                    }
                };
                let rel_rot = (link.joint_rest * q_joint).normalize();
                let x_parent = SpatialTransform {
                    rot: Mat3A::from_quat(rel_rot),
                    pos: Vec3A::from(link.parent_to_joint),
                };
                let v_j = match link.joint {
                    JointKind::Fixed => SpatialVec::ZERO,
                    JointKind::Revolute { axis } => {
                        let ax = Vec3A::from(axis.normalize_or(Vec3::X));
                        SpatialVec::new(ax * link.qd.x, Vec3A::ZERO)
                    }
                    JointKind::Spherical => SpatialVec::new(Vec3A::from(link.qd), Vec3A::ZERO),
                };
                let v_par_in_child = x_parent.parent_to_child_motion(p_vel);
                let v_local = v_par_in_child.plus(v_j);
                let c_local = v_local.cross_motion(v_j);
                let world_rot = (p_rot * rel_rot).normalize();
                let world_pos = p_pos + p_rot * link.parent_to_joint;
                let w_mat = Mat3A::from_quat(world_rot);
                let world_vel = SpatialVec::new(w_mat * v_local.ang, w_mat * v_local.lin);

                link.x_parent = x_parent;
                link.v_local = v_local;
                link.c_local = c_local;
                link.world_pos = world_pos;
                link.world_rot = world_rot;
                link.world_vel = world_vel;
            } else {
                let v_local = if self.fixed_base {
                    SpatialVec::ZERO
                } else {
                    self.root_vel
                };
                let w_mat = Mat3A::from_quat(root_rot);
                let world_vel = SpatialVec::new(w_mat * v_local.ang, w_mat * v_local.lin);
                let link = &mut self.links[i];
                link.x_parent = SpatialTransform::IDENTITY;
                link.v_local = v_local;
                link.c_local = SpatialVec::ZERO;
                link.world_pos = self.root_pos;
                link.world_rot = root_rot;
                link.world_vel = world_vel;
            }
        }
        if self.synced_parent_v.len() != n {
            self.synced_parent_v.resize(n, SpatialVec::ZERO);
        }
        self.synced_parent_v[0] = SpatialVec::ZERO;
        for i in 1..n {
            if let Some(p) = self.links[i].parent {
                self.synced_parent_v[i] = self.links[p].v_local;
            }
        }
        self.dirty.resize(n, false);
        self.dirty.fill(false);
    }

    /// World velocity of a point `world_point` rigidly attached to `link`.
    #[inline]
    pub fn point_velocity(&self, link: usize, world_point: Vec3) -> Vec3 {
        self.links[link].velocity_at(world_point)
    }

    /// Compute joint actuator + limit torque in the joint's subspace.
    #[inline]
    pub fn joint_torque(&self, link_idx: usize) -> Vec3 {
        let l = &self.links[link_idx];
        let cfg = &self.config;
        let mut tau = Vec3::ZERO;
        match l.joint {
            JointKind::Fixed => {}
            JointKind::Revolute { .. } => {
                if let Some(m) = l.motor {
                    let err = m.target_angle - l.q_angle;
                    let t =
                        (m.stiffness * err - m.damping * l.qd.x).clamp(-m.max_torque, m.max_torque);
                    tau.x += t;
                }
                if let Some(JointLimits::Revolute { min, max }) = l.limits {
                    if l.q_angle < min {
                        tau.x +=
                            cfg.limit_stiffness * (min - l.q_angle) - cfg.limit_damping * l.qd.x;
                    } else if l.q_angle > max {
                        tau.x +=
                            cfg.limit_stiffness * (max - l.q_angle) - cfg.limit_damping * l.qd.x;
                    }
                }
            }
            JointKind::Spherical => {
                if let Some(m) = l.motor {
                    let mut dq = l.q_quat.conjugate() * m.target_quat.normalize();
                    if dq.w < 0.0 {
                        dq = -dq;
                    }
                    let (axis, angle) = dq.to_axis_angle();
                    let max_t = m.max_torque.max(0.0);
                    let t = axis * (angle * m.stiffness) - l.qd * m.damping;
                    let mag = t.length();
                    tau += if mag > max_t && mag > 1e-6 {
                        t * (max_t / mag)
                    } else {
                        t
                    };
                }
                if let Some(JointLimits::Spherical {
                    swing_x,
                    swing_z,
                    twist_min,
                    twist_max,
                }) = l.limits
                {
                    let (swing, twist_angle) = decompose_swing_twist_y(l.q_quat);
                    let mut corr = Vec3::ZERO;
                    if twist_angle < twist_min {
                        corr.y += twist_min - twist_angle;
                    } else if twist_angle > twist_max {
                        corr.y += twist_max - twist_angle;
                    }
                    let (s_axis, s_angle) = swing.to_axis_angle();
                    let sv = s_axis * s_angle;
                    let sx = swing_x.max(1e-3);
                    let sz = swing_z.max(1e-3);
                    let ell = (sv.x / sx).powi(2) + (sv.z / sz).powi(2);
                    if ell > 1.0 {
                        let inv = ell.sqrt().recip();
                        let clamped = Vec3::new(sv.x * inv, 0.0, sv.z * inv);
                        // `swing` is in parent/joint frame (`q = swing * twist`); rotate into
                        // child frame where `l.qd` and `tau` operate.
                        let twist_inv = Quat::from_rotation_y(-twist_angle);
                        corr += twist_inv * (clamped - sv);
                    }
                    if corr.length_squared() > 0.0 {
                        tau += corr * cfg.limit_stiffness - l.qd * cfg.limit_damping;
                    }
                }
            }
        }
        tau
    }

    /// Total viscous joint damping coefficient (motor + active limit) for link `i`, used for
    /// unconditionally stable implicit-Euler diagonal regularization `(D + k_d * dt)` in ABA.
    #[inline]
    pub fn joint_damping(&self, i: usize) -> f32 {
        let l = &self.links[i];
        let mut kd = l.motor.map_or(0.0, |m| m.damping.max(0.0));
        match (l.joint, l.limits) {
            (JointKind::Revolute { .. }, Some(JointLimits::Revolute { min, max }))
                if l.q_angle < min || l.q_angle > max =>
            {
                kd += self.config.limit_damping.max(0.0);
            }
            (
                JointKind::Spherical,
                Some(JointLimits::Spherical {
                    swing_x,
                    swing_z,
                    twist_min,
                    twist_max,
                }),
            ) => {
                let (swing, twist_angle) = decompose_swing_twist_y(l.q_quat);
                let (s_axis, s_angle) = swing.to_axis_angle();
                let sv = s_axis * s_angle;
                let sx = swing_x.max(1e-3);
                let sz = swing_z.max(1e-3);
                let ell = (sv.x / sx).powi(2) + (sv.z / sz).powi(2);
                if twist_angle < twist_min || twist_angle > twist_max || ell > 1.0 {
                    kd += self.config.limit_damping.max(0.0);
                }
            }
            _ => {}
        }
        kd
    }

    /// Three-pass `O(n)` Featherstone Articulated Body Algorithm computing joint accelerations
    /// and caching articulated body inertias `ia` and projections for `O(depth)` impulse solves.
    pub fn compute_aba(&mut self) {
        self.compute_aba_with_dt(0.0);
    }

    /// Three-pass `O(n)` Featherstone ABA with optional implicit joint damping `(D + k_d * dt)`
    /// for unconditional stability at stiff motor/limit gains and small limb inertias.
    pub fn compute_aba_with_dt(&mut self, dt: f32) {
        let n = self.links.len();
        if n == 0 {
            return;
        }
        let grav = Vec3A::from(Vec3::from_array(self.config.gravity));
        // Rates per second, the same for a link of any size. Divided like this they keep the share
        // `1 / (1 + rate * dt)` of a velocity and never turn it around.
        let damp = |rate: f32| rate.max(0.0) / (1.0 + rate.max(0.0) * dt.max(0.0));
        let lin_damp = damp(self.config.linear_damping);
        let ang_damp = damp(self.config.angular_damping);

        // Pass 1: initialize rigid-body inertias and bias forces (including gravity & damping)
        for l in &mut self.links {
            let im = l.inertia.spatial_mat();
            let v = l.v_local;
            // Bias force pA = v ×* (I v) - f_ext
            let momentum = im.mul_vec(v);
            let mut pa = v.cross_force(momentum);
            // Gravity force in link local frame
            let g_local = Mat3A::from_quat(l.world_rot.conjugate()) * grav;
            let f_g = g_local * l.inertia.mass;
            // Damping takes its share of the momentum at the centre of mass and of the spin about
            // it, which is `momentum.ang - com × momentum.lin`.
            let arm = f_g + momentum.lin * (ang_damp - lin_damp);
            let f_ext = SpatialVec::new(
                l.inertia.com.cross(arm) - momentum.ang * ang_damp,
                f_g - momentum.lin * lin_damp,
            );
            pa = pa.minus(f_ext);
            l.ia = im;
            l.pa = pa;
        }

        if self.tau_scratch.len() != n {
            self.tau_scratch.resize(n, Vec3::ZERO);
        }
        // Pass 2: backward recursion (leaves -> root) assembling Articulated Body Inertias
        for i in (1..n).rev() {
            let Some(p) = self.links[i].parent else {
                continue;
            };
            let tau = self.joint_torque(i);
            let kd_dt = if dt > 0.0 {
                self.joint_damping(i) * dt
            } else {
                0.0
            };
            self.tau_scratch[i] = tau;
            let l = &mut self.links[i];
            let (ia_proj, pa_proj) = match l.joint {
                JointKind::Fixed => {
                    let pa_c = l.pa.plus(l.ia.mul_vec(l.c_local));
                    (l.ia, pa_c)
                }
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let u = l.ia.mul_vec(s);
                    let d = (s.dot(u).max(l.ia.least_turn()) + kd_dt).max(f32::MIN_POSITIVE);
                    let d_inv = d.recip();
                    let u_tau = tau.x - s.dot(l.pa);
                    l.u1 = u;
                    l.d_inv_1 = d_inv;
                    let ia_c = l.ia.sub_outer_1(u, d_inv);
                    let pa_c =
                        l.pa.plus(ia_c.mul_vec(l.c_local))
                            .plus(u.scale(u_tau * d_inv));
                    (ia_c, pa_c)
                }
                JointKind::Spherical => {
                    // S = [I_3; 0_3] in child frame -> U = [I_A.a; I_A.b^T], D = I_A.a + k_d * dt * I
                    let u_ang = l.ia.a;
                    let u_lin = l.ia.b.transpose();
                    let d_mat = if kd_dt > 0.0 {
                        u_ang + Mat3A::from_diagonal(Vec3::splat(kd_dt))
                    } else {
                        u_ang
                    };
                    let d_inv = safe_inv_mat3a(d_mat);
                    let u_tau = Vec3A::from(tau) - l.pa.ang;
                    l.u3_ang = u_ang;
                    l.u3_lin = u_lin;
                    l.d_inv_3 = d_inv;
                    let ia_c = l.ia.past_ball(d_inv, kd_dt);
                    let du = d_inv * u_tau;
                    // `pa.ang + I_A.a * du` without the difference of large torques.
                    let lin = l.pa.lin + u_lin * du;
                    let pa_c = if kd_dt == 0.0 {
                        SpatialVec::new(Vec3A::from(tau), lin + ia_c.d * l.c_local.lin)
                    } else {
                        SpatialVec::new(Vec3A::from(tau) - du * kd_dt, lin)
                            .plus(ia_c.mul_vec(l.c_local))
                    };
                    (ia_c, pa_c)
                }
            };
            let x_p = l.x_parent;
            let ia_p = x_p.child_to_parent_inertia(&ia_proj);
            let pa_p = x_p.child_to_parent_force(pa_proj);
            self.links[p].ia = self.links[p].ia.plus(&ia_p);
            self.links[p].pa = self.links[p].pa.plus(pa_p);
        }

        // Pass 3: forward recursion (root -> leaves) resolving accelerations
        if self.fixed_base {
            self.links[0].a_local = SpatialVec::ZERO;
        } else {
            self.links[0].a_local = solve_6x6(&self.links[0].ia, self.links[0].pa.scale(-1.0));
        }
        for i in 1..n {
            let Some(p) = self.links[i].parent else {
                continue;
            };
            let a_p = self.links[p].a_local;
            let tau = self.tau_scratch[i];
            let l = &mut self.links[i];
            let a_prime = l.x_parent.parent_to_child_motion(a_p).plus(l.c_local);
            match l.joint {
                JointKind::Fixed => {
                    l.qdd = Vec3::ZERO;
                    l.a_local = a_prime;
                }
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let u_tau = tau.x - s.dot(l.pa);
                    let qdd = (u_tau - l.u1.dot(a_prime)) * l.d_inv_1;
                    l.qdd = Vec3::new(qdd, 0.0, 0.0);
                    l.a_local = a_prime.plus(s.scale(qdd));
                }
                JointKind::Spherical => {
                    let u_tau = Vec3A::from(tau) - l.pa.ang;
                    let u_t_a =
                        l.u3_ang.transpose() * a_prime.ang + l.u3_lin.transpose() * a_prime.lin;
                    let qdd = l.d_inv_3 * (u_tau - u_t_a);
                    l.qdd = Vec3::from(qdd);
                    l.a_local = a_prime.plus(SpatialVec::new(qdd, Vec3A::ZERO));
                }
            }
        }
    }

    /// Exact `O(depth)` velocity change at `world_point` on `link` resulting from a unit world
    /// impulse along `dir` applied at `world_point` on `link` (non-mutating Featherstone test impulse).
    pub fn unit_impulse_velocity(&mut self, link: usize, dir: Vec3, world_point: Vec3) -> Vec3 {
        if link >= self.links.len() {
            return Vec3::ZERO;
        }
        self.chain_scratch.clear();
        let mut cur = Some(link);
        while let Some(idx) = cur {
            self.chain_scratch.push(idx);
            cur = self.links[idx].parent;
        }
        let l0 = &self.links[link];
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

        let root_idx = self.chain_scratch[self.chain_scratch.len() - 1];
        let mut dv = if self.fixed_base {
            SpatialVec::ZERO
        } else {
            solve_6x6(
                &self.links[root_idx].ia,
                self.delta_pa_scratch[root_idx].scale(-1.0),
            )
        };
        for k in (0..self.chain_scratch.len().saturating_sub(1)).rev() {
            let idx = self.chain_scratch[k];
            let l = &self.links[idx];
            let dp_i = self.delta_pa_scratch[idx];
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
        let w_mat = Mat3A::from_quat(self.links[link].world_rot);
        let dv_world_lin = w_mat * dv.lin;
        let dv_world_ang = w_mat * dv.ang;
        let r_w = Vec3A::from(world_point - self.links[link].world_pos);
        Vec3::from(dv_world_lin + dv_world_ang.cross(r_w))
    }

    /// Exact full-tree 3×3 Delassus effective inverse-mass matrix at `world_point` on `link`
    /// computed via three `O(depth)` unit test impulses.
    #[inline]
    pub fn effective_inv_mass_3x3(&mut self, link: usize, world_point: Vec3) -> Mat3 {
        let cx = self.unit_impulse_velocity(link, Vec3::X, world_point);
        let cy = self.unit_impulse_velocity(link, Vec3::Y, world_point);
        let cz = self.unit_impulse_velocity(link, Vec3::Z, world_point);
        Mat3::from_cols(cx, cy, cz)
    }

    /// Propagate deferred parent delta-velocity into child `idx` using exact Featherstone
    /// joint response (`dqd = -D^-1 U^T (X dv_parent)`), conserving full-tree momentum.
    #[inline]
    pub fn propagate_child_dv(&mut self, idx: usize) {
        let Some(p) = self.links[idx].parent else {
            self.dirty[idx] = false;
            return;
        };
        let p_vel = self.links[p].v_local;
        let dv_parent = p_vel.minus(self.synced_parent_v[idx]);
        self.synced_parent_v[idx] = p_vel;
        self.dirty[idx] = false;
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
                l.qd.x += dqd;
                dv_prime.plus(s.scale(dqd))
            }
            JointKind::Spherical => {
                let u_t_dv =
                    l.u3_ang.transpose() * dv_prime.ang + l.u3_lin.transpose() * dv_prime.lin;
                let dqd = l.d_inv_3 * (-u_t_dv);
                l.qd += Vec3::from(dqd);
                dv_prime.plus(SpatialVec::new(dqd, Vec3A::ZERO))
            }
        };
        l.v_local = l.v_local.plus(dv);
        let w_mat = Mat3A::from_quat(l.world_rot);
        l.world_vel = SpatialVec::new(w_mat * l.v_local.ang, w_mat * l.v_local.lin);
    }

    /// `O(depth)` lazy impulse propagation: applies world linear impulse `impulse` at
    /// `world_point` on `link`, propagating exact Featherstone velocity & `qd` changes along
    /// the ancestor chain while deferring untouched sibling/child subtrees via `synced_parent_v`.
    pub fn apply_world_impulse(&mut self, link: usize, impulse: Vec3, world_point: Vec3) {
        if link >= self.links.len() || !impulse.is_finite() {
            return;
        }
        self.ensure_velocity_fresh(link);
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
        // External impulse J enters ABA as delta_pA = -J_spatial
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
                        let u_tau = -s.dot(dp);
                        dp.plus(l.u1.scale(u_tau * l.d_inv_1))
                    }
                    JointKind::Spherical => {
                        let u_tau = -dp.ang;
                        let du = l.d_inv_3 * u_tau;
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
            self.root_vel = self.root_vel.plus(dv0);
            self.links[root_idx].v_local = self.links[root_idx].v_local.plus(dv0);
            let w_mat = Mat3A::from_quat(self.links[root_idx].world_rot);
            self.links[root_idx].world_vel = SpatialVec::new(
                w_mat * self.links[root_idx].v_local.ang,
                w_mat * self.links[root_idx].v_local.lin,
            );
            dv0
        };

        for k in (0..self.chain_scratch.len().saturating_sub(1)).rev() {
            let idx = self.chain_scratch[k];
            let p_vel = self.links[idx]
                .parent
                .map_or(SpatialVec::ZERO, |p| self.links[p].v_local);
            let l = &mut self.links[idx];
            let dp_i = self.delta_pa_scratch[idx];
            let dv_prime = l.x_parent.parent_to_child_motion(dv_parent);
            let dv = match l.joint {
                JointKind::Fixed => dv_prime,
                JointKind::Revolute { axis } => {
                    let s = SpatialVec::new(Vec3A::from(axis.normalize_or(Vec3::X)), Vec3A::ZERO);
                    let dqd = (-s.dot(dp_i) - l.u1.dot(dv_prime)) * l.d_inv_1;
                    l.qd.x += dqd;
                    dv_prime.plus(s.scale(dqd))
                }
                JointKind::Spherical => {
                    let u_t_dv =
                        l.u3_ang.transpose() * dv_prime.ang + l.u3_lin.transpose() * dv_prime.lin;
                    let dqd = l.d_inv_3 * (-dp_i.ang - u_t_dv);
                    l.qd += Vec3::from(dqd);
                    dv_prime.plus(SpatialVec::new(dqd, Vec3A::ZERO))
                }
            };
            l.v_local = l.v_local.plus(dv);
            let w_mat = Mat3A::from_quat(l.world_rot);
            l.world_vel = SpatialVec::new(w_mat * l.v_local.ang, w_mat * l.v_local.lin);
            self.synced_parent_v[idx] = p_vel;
            dv_parent = dv;
        }
        self.dirty.fill(true);
        for &idx in &self.chain_scratch {
            self.dirty[idx] = false;
        }
    }

    /// Refresh velocity & `qd` of `link` lazily if an ancestor received impulses (`O(depth)`).
    #[inline]
    pub fn ensure_velocity_fresh(&mut self, link: usize) {
        if !self.dirty[link] {
            return;
        }
        self.chain_scratch.clear();
        let mut cur = Some(link);
        while let Some(idx) = cur {
            if !self.dirty[idx] {
                break;
            }
            self.chain_scratch.push(idx);
            cur = self.links[idx].parent;
        }
        for k in (0..self.chain_scratch.len()).rev() {
            let idx = self.chain_scratch[k];
            self.propagate_child_dv(idx);
        }
    }

    /// Flush all deferred cross-branch Featherstone impulse deltas across the entire tree (`O(n)`).
    pub fn flush_velocities(&mut self) {
        let n = self.links.len();
        for idx in 1..n {
            if self.dirty[idx] {
                self.propagate_child_dv(idx);
            }
        }
        if !self.dirty.is_empty() {
            self.dirty[0] = false;
        }
    }
}
