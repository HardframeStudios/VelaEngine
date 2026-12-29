//! 6D Spatial Vector Algebra (Featherstone) with SIMD-aligned `Vec3A`/`Mat3A` kernels.
use super::safe_inv_mat3a;
use glam::{Mat3, Mat3A, Vec3, Vec3A};

/// 6D spatial motion or force vector `[angular; linear]` in 16-byte SIMD alignment.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
pub struct SpatialVec {
    pub ang: Vec3A,
    pub lin: Vec3A,
}

impl SpatialVec {
    pub const ZERO: Self = Self {
        ang: Vec3A::ZERO,
        lin: Vec3A::ZERO,
    };

    #[inline(always)]
    pub const fn new(ang: Vec3A, lin: Vec3A) -> Self {
        Self { ang, lin }
    }

    #[inline(always)]
    pub fn from_vec3(ang: Vec3, lin: Vec3) -> Self {
        Self {
            ang: Vec3A::from(ang),
            lin: Vec3A::from(lin),
        }
    }

    #[inline(always)]
    pub fn plus(self, o: Self) -> Self {
        Self {
            ang: self.ang + o.ang,
            lin: self.lin + o.lin,
        }
    }

    #[inline(always)]
    pub fn minus(self, o: Self) -> Self {
        Self {
            ang: self.ang - o.ang,
            lin: self.lin - o.lin,
        }
    }

    #[inline(always)]
    pub fn scale(self, s: f32) -> Self {
        Self {
            ang: self.ang * s,
            lin: self.lin * s,
        }
    }

    /// 6D inner product `self · other` (SIMD-accelerated on NEON/SSE2 without reading `Vec3A` padding).
    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON is enabled; `vld1_f32` loads only the two initialized `[x, y]` floats
            // from each `Vec3A` (`x` and `y` are contiguous f32 fields, never touching lane-3 padding).
            unsafe {
                let a_xy = vcombine_f32(
                    vld1_f32(core::ptr::addr_of!(self.ang.x)),
                    vld1_f32(core::ptr::addr_of!(self.lin.x)),
                );
                let b_xy = vcombine_f32(
                    vld1_f32(core::ptr::addr_of!(o.ang.x)),
                    vld1_f32(core::ptr::addr_of!(o.lin.x)),
                );
                let z_sum = self.ang.z.mul_add(o.ang.z, self.lin.z * o.lin.z);
                vaddvq_f32(vmulq_f32(a_xy, b_xy)) + z_sum
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; `_mm_set_ps` initializes all 4 lanes from valid f32 fields.
            unsafe {
                let a_xy = _mm_set_ps(self.lin.y, self.lin.x, self.ang.y, self.ang.x);
                let b_xy = _mm_set_ps(o.lin.y, o.lin.x, o.ang.y, o.ang.x);
                let prod = _mm_mul_ps(a_xy, b_xy);
                let shuf = _mm_shuffle_ps::<0x4E>(prod, prod);
                let sum2 = _mm_add_ps(prod, shuf);
                let shuf2 = _mm_shuffle_ps::<0xB1>(sum2, sum2);
                let xy = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
                xy + self.ang.z * o.ang.z + self.lin.z * o.lin.z
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            self.ang.dot(o.ang) + self.lin.dot(o.lin)
        }
    }

    /// Spatial motion cross product `self × m = [w × w', w × v' + v × w']`.
    #[inline(always)]
    pub fn cross_motion(self, m: Self) -> Self {
        Self {
            ang: self.ang.cross(m.ang),
            lin: self.ang.cross(m.lin) + self.lin.cross(m.ang),
        }
    }

    /// Spatial force cross product `self ×* f = [w × n + v × f, w × f]`.
    #[inline(always)]
    pub fn cross_force(self, f: Self) -> Self {
        Self {
            ang: self.ang.cross(f.ang) + self.lin.cross(f.lin),
            lin: self.ang.cross(f.lin),
        }
    }
}

/// Rigid spatial transform mapping vectors from a child frame into a parent/world frame.
/// `rot` rotates child vectors into parent; `pos` is the child origin expressed in parent.
#[derive(Clone, Copy, Debug)]
pub struct SpatialTransform {
    pub rot: Mat3A,
    pub pos: Vec3A,
}

impl Default for SpatialTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl SpatialTransform {
    pub const IDENTITY: Self = Self {
        rot: Mat3A::IDENTITY,
        pos: Vec3A::ZERO,
    };

    /// Transform a motion vector from parent frame to child frame (`X * v`).
    /// Velocity at child origin `pos` is `v_parent + w_parent × pos`.
    #[inline(always)]
    pub fn parent_to_child_motion(&self, v: SpatialVec) -> SpatialVec {
        let rt = self.rot.transpose();
        let w = rt * v.ang;
        let lin = rt * (v.lin + v.ang.cross(self.pos));
        SpatialVec::new(w, lin)
    }

    /// Transform a force vector from child frame to parent frame (`X^T * f`).
    /// Exact adjoint of [`Self::parent_to_child_motion`]: `<X v, f> == <v, X^T f>`.
    #[inline(always)]
    pub fn child_to_parent_force(&self, f: SpatialVec) -> SpatialVec {
        let fl = self.rot * f.lin;
        let fa = self.rot * f.ang + self.pos.cross(fl);
        SpatialVec::new(fa, fl)
    }

    /// Transform a motion vector from child frame to parent frame (`X^{-1} * v`).
    #[inline(always)]
    pub fn child_to_parent_motion(&self, v: SpatialVec) -> SpatialVec {
        let w = self.rot * v.ang;
        let lin = self.rot * v.lin - w.cross(self.pos);
        SpatialVec::new(w, lin)
    }

    /// Transform a force vector from parent frame to child frame (`X^{-T} * f`).
    #[inline(always)]
    pub fn parent_to_child_force(&self, f: SpatialVec) -> SpatialVec {
        let rt = self.rot.transpose();
        let fl = rt * f.lin;
        let fa = rt * (f.ang - self.pos.cross(f.lin));
        SpatialVec::new(fa, fl)
    }

    /// Transform a 6×6 spatial inertia `I` from child frame to parent frame: `X^T * I * X`.
    #[inline]
    pub fn child_to_parent_inertia(&self, i_child: &SpatialMat) -> SpatialMat {
        let r = self.rot;
        let rt = r.transpose();
        let rx = skew(self.pos);
        let a_rot = r * i_child.a * rt;
        let b_rot = r * i_child.b * rt;
        let d_rot = r * i_child.d * rt;
        // X^T = [[R, rx*R], [0, R]], X = [[R^T, 0], [-R^T*rx, R^T]]
        let rx_d = rx * d_rot;
        let b_new = b_rot + rx_d;
        let a_new = a_rot - b_rot * rx + rx * (b_rot.transpose() - d_rot * rx);
        SpatialMat {
            a: symmetrize(a_new),
            b: b_new,
            d: symmetrize(d_rot),
        }
    }

    /// [`Self::child_to_parent_inertia`] of a matrix with nothing but `d`: what a free ball joint
    /// passes on.
    #[inline]
    pub fn joint_to_parent_mass(&self, d: Mat3A) -> SpatialMat {
        let rx = skew(self.pos);
        let d_rot = self.rot * d * self.rot.transpose();
        SpatialMat {
            a: symmetrize(rx * -(d_rot * rx)),
            b: rx * d_rot,
            d: symmetrize(d_rot),
        }
    }
}

/// 6×6 symmetric spatial inertia / articulated body inertia matrix:
/// `[[a, b], [b^T, d]]` where `a` and `d` are symmetric 3×3 matrices.
#[derive(Clone, Copy, Debug)]
pub struct SpatialMat {
    pub a: Mat3A,
    pub b: Mat3A,
    pub d: Mat3A,
}

impl Default for SpatialMat {
    fn default() -> Self {
        Self::ZERO
    }
}

impl SpatialMat {
    pub const ZERO: Self = Self {
        a: Mat3A::ZERO,
        b: Mat3A::ZERO,
        d: Mat3A::ZERO,
    };

    #[inline(always)]
    pub fn plus(&self, o: &Self) -> Self {
        Self {
            a: self.a + o.a,
            b: self.b + o.b,
            d: self.d + o.d,
        }
    }

    /// 6×6 spatial matrix-vector multiply `I * v`.
    #[inline(always)]
    pub fn mul_vec(&self, v: SpatialVec) -> SpatialVec {
        SpatialVec {
            ang: self.a * v.ang + self.b * v.lin,
            lin: self.b.transpose() * v.ang + self.d * v.lin,
        }
    }

    /// Rank-1 symmetric Schur complement update: `self - inv_d * (u ⊗ u)`.
    #[inline(always)]
    pub fn sub_outer_1(&self, u: SpatialVec, inv_d: f32) -> Self {
        let su_a = u.ang * inv_d;
        let su_l = u.lin * inv_d;
        Self {
            a: symmetrize(self.a - outer3(su_a, u.ang)),
            b: self.b - outer3(su_a, u.lin),
            d: symmetrize(self.d - outer3(su_l, u.lin)),
        }
    }

    /// Rank-3 symmetric Schur complement update for 3-DOF spherical joints:
    /// `self - U * D^{-1} * U^T` where `U = [u_ang; u_lin]` is 6×3 (`Mat3A` upper & lower).
    #[inline(always)]
    pub fn sub_outer_3(&self, u_ang: Mat3A, u_lin: Mat3A, d_inv: Mat3A) -> Self {
        let ua_dinv = u_ang * d_inv;
        let ul_dinv = u_lin * d_inv;
        Self {
            a: symmetrize(self.a - ua_dinv * u_ang.transpose()),
            b: self.b - ua_dinv * u_lin.transpose(),
            d: symmetrize(self.d - ul_dinv * u_lin.transpose()),
        }
    }

    /// Least inertia about any axis that rounding lets us tell from zero. A light link between
    /// heavy ones has less, and the difference of their inertias can even be negative.
    #[inline(always)]
    pub fn least_turn(&self) -> f32 {
        /// Share of the mean eigenvalue, ten times the rounding of an `f32`.
        const TOLD: f32 = 1e-6;
        (self.a.x_axis.x + self.a.y_axis.y + self.a.z_axis.z) / 3.0 * TOLD
    }

    /// What a parent feels past a ball joint, `self - U * D^{-1} * U^T` where `U = [a; b^T]` and
    /// `d_inv` is the inverse of `D = a + hold`. A free joint passes no turning on: with `hold` of
    /// zero `a` and `b` come out as zeros, not as what rounding leaves of a heavy link.
    #[inline(always)]
    pub fn past_ball(&self, d_inv: Mat3A, hold: f32) -> Self {
        let held = d_inv * hold;
        Self {
            a: symmetrize(held * self.a),
            b: held * self.b,
            d: symmetrize(self.d - self.b.transpose() * d_inv * self.b),
        }
    }

    /// Invert this symmetric 6×6 positive-definite spatial inertia matrix via block Schur complement,
    /// returning the 3×3 inverse-mass block at point offset `r` from the link origin.
    #[inline]
    pub fn point_inverse_mass_3x3(&self, r: Vec3A) -> Mat3 {
        // Solve [[a, b], [b^T, d]]^{-1} via Schur complement S = d - b^T a^{-1} b.
        let a_inv = safe_inv_mat3a(self.a);
        let bt = self.b.transpose();
        let inv_d = safe_inv_mat3a(self.d - bt * a_inv * self.b);
        let inv_b = -(a_inv * self.b * inv_d);
        let inv_a = a_inv - inv_b * bt * a_inv;
        // Point velocity v_p = lin + ang × r = lin - r × ang.
        // Force at p -> spatial force [r × f; f] = [rx; I] f.
        // Effective K = [ -rx, I ] * I^{-1} * [ rx; I ]
        //             = inv_d + rx * inv_b^T - inv_b * rx - rx * inv_a * rx
        let rx = skew(r);
        let k = inv_d + inv_b.transpose() * rx - rx * inv_b - rx * inv_a * rx;
        Mat3::from(symmetrize(k))
    }
}

/// Rigid-body mass, center-of-mass offset (in link frame), and 3×3 rotational inertia at CoM.
#[derive(Clone, Copy, Debug)]
pub struct SpatialInertia {
    pub mass: f32,
    pub com: Vec3A,
    pub inertia: Mat3A,
}

impl Default for SpatialInertia {
    fn default() -> Self {
        Self::sphere(1.0, 0.15)
    }
}

impl SpatialInertia {
    /// Solid sphere of `mass` and `radius` centered at origin.
    pub fn sphere(mass: f32, radius: f32) -> Self {
        let m = mass.max(1e-4);
        let r = radius.max(1e-4);
        let i = 0.4 * m * r * r;
        Self {
            mass: m,
            com: Vec3A::ZERO,
            inertia: Mat3A::from_diagonal(Vec3::splat(i)),
        }
    }

    /// Solid box of `mass` and `half` extents centered at origin.
    pub fn box_shape(mass: f32, half: Vec3) -> Self {
        let m = mass.max(1e-4);
        let s = half.max(Vec3::splat(1e-4)) * 2.0;
        let c = m / 12.0;
        Self {
            mass: m,
            com: Vec3A::ZERO,
            inertia: Mat3A::from_diagonal(Vec3::new(
                c * (s.y * s.y + s.z * s.z),
                c * (s.x * s.x + s.z * s.z),
                c * (s.x * s.x + s.y * s.y),
            )),
        }
    }

    /// Solid capsule along local `+Y` of total segment length `2 * half_segment` and `radius`.
    pub fn capsule_y(mass: f32, half_segment: f32, radius: f32) -> Self {
        let m = mass.max(1e-4);
        let r = radius.max(1e-4);
        let h = (half_segment.max(0.0)) * 2.0;
        let vol_cyl = core::f32::consts::PI * r * r * h;
        let vol_sph = (4.0 / 3.0) * core::f32::consts::PI * r * r * r;
        let total = (vol_cyl + vol_sph).max(1e-8);
        let m_cyl = m * (vol_cyl / total);
        let m_sph = m * (vol_sph / total);
        let iy = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r;
        let ix = m_cyl * (h * h / 12.0 + 0.25 * r * r)
            + m_sph * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r);
        Self {
            mass: m,
            com: Vec3A::ZERO,
            inertia: Mat3A::from_diagonal(Vec3::new(ix, iy, ix)),
        }
    }

    /// Convert to 6×6 spatial inertia matrix expressed at the link origin (parallel-axis theorem).
    #[inline]
    pub fn spatial_mat(&self) -> SpatialMat {
        let cx = skew(self.com);
        let m = self.mass.max(1e-4);
        let a = self.inertia - cx * cx * m;
        let b = cx * m;
        let d = Mat3A::from_diagonal(Vec3::splat(m));
        SpatialMat {
            a: symmetrize(a),
            b,
            d,
        }
    }
}

/// Skew-symmetric cross-product matrix `[v]×` such that `[v]× u = v × u`.
#[inline(always)]
pub fn skew(v: Vec3A) -> Mat3A {
    Mat3A::from_cols(
        Vec3A::new(0.0, v.z, -v.y),
        Vec3A::new(-v.z, 0.0, v.x),
        Vec3A::new(v.y, -v.x, 0.0),
    )
}

#[inline(always)]
pub fn outer3(a: Vec3A, b: Vec3A) -> Mat3A {
    Mat3A::from_cols(a * b.x, a * b.y, a * b.z)
}

#[inline(always)]
pub fn symmetrize(m: Mat3A) -> Mat3A {
    (m + m.transpose()) * 0.5
}

impl core::ops::Add for SpatialVec {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.plus(rhs)
    }
}

impl core::ops::Sub for SpatialVec {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.minus(rhs)
    }
}
