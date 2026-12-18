//! Parallel sunlight through transformed spheres. Sample the projected disk in
//! local space; its affine image has constant area density in the sun plane.
use crate::Lens;
use glam::{Mat3, Vec3, Vec4};
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub struct Receiver {
    pub y: f32,
    /// Aperture diameter in samples, rounded up to a multiple of four.
    pub resolution: u32,
    /// Diffuse reflectance of the horizontal receiver.
    pub albedo: f32,
}
impl Default for Receiver {
    fn default() -> Self {
        Self {
            y: 0.,
            resolution: 64,
            albedo: 0.5,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Photon {
    pub center: [f32; 4],
    pub flux: [f32; 4],
}

pub trait Lane:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const WIDTH: usize;
    fn broadcast(x: f32) -> Self;
    fn offsets() -> Self;
    fn sqrt(self) -> Self;
    /// The smaller lane; `rhs` when either is NaN.
    fn least(self, rhs: Self) -> Self;
    fn lane(self, i: usize) -> f32;
}
impl Lane for f32 {
    const WIDTH: usize = 1;
    #[inline(always)]
    fn broadcast(x: f32) -> Self {
        x
    }
    #[inline(always)]
    fn offsets() -> Self {
        0.
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn least(self, rhs: Self) -> Self {
        if self < rhs { self } else { rhs }
    }
    #[inline(always)]
    fn lane(self, _: usize) -> f32 {
        self
    }
}
impl Lane for Vec4 {
    const WIDTH: usize = 4;
    #[inline(always)]
    fn broadcast(x: f32) -> Self {
        Vec4::splat(x)
    }
    #[inline(always)]
    fn offsets() -> Self {
        Vec4::new(0., 1., 2., 3.)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::{vld1q_f32, vsqrtq_f32, vst1q_f32};
            let mut a = self.to_array();
            // SAFETY: NEON is enabled; each unaligned load/store covers exactly
            // four initialized, exclusively owned f32s. No glam layout assumption.
            unsafe {
                let v = vld1q_f32(a.as_ptr());
                vst1q_f32(a.as_mut_ptr(), vsqrtq_f32(v));
            }
            Self::from_array(a)
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
        {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_sqrt_ps, _mm_storeu_ps};
            let mut a = self.to_array();
            // SAFETY: target guarantees SSE. The unaligned operations span the
            // complete local array and no references survive the store.
            unsafe {
                let v = _mm_loadu_ps(a.as_ptr());
                _mm_storeu_ps(a.as_mut_ptr(), _mm_sqrt_ps(v));
            }
            Self::from_array(a)
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse")
        )))]
        {
            self.map(f32::sqrt)
        }
    }
    #[inline(always)]
    fn least(self, rhs: Self) -> Self {
        Vec4::select(self.cmplt(rhs), self, rhs)
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f32 {
        self[i]
    }
}

/// Eight rays as plain floats. Every operation is one lane-wise IEEE operation, so the
/// results equal the scalar and [`Vec4`] lanes bit for bit; on AVX2 each one
/// compiles to a 256-bit instruction.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(32))]
pub struct Octet(pub [f32; 8]);
impl Octet {
    #[inline(always)]
    pub fn zip(self, rhs: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], rhs.0[i])))
    }
}
impl Add for Octet {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a + b)
    }
}
impl Sub for Octet {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a - b)
    }
}
impl Mul for Octet {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a * b)
    }
}
impl Div for Octet {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a / b)
    }
}
impl Neg for Octet {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(|a| -a))
    }
}
impl Lane for Octet {
    const WIDTH: usize = 8;
    #[inline(always)]
    fn broadcast(x: f32) -> Self {
        Self([x; 8])
    }
    #[inline(always)]
    fn offsets() -> Self {
        Self([0., 1., 2., 3., 4., 5., 6., 7.])
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.map(f32::sqrt))
    }
    #[inline(always)]
    fn least(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| if a < b { a } else { b })
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f32 {
        self.0[i]
    }
}

#[derive(Clone, Copy)]
pub struct Bundle<T>(pub [T; 3]);
impl<T: Lane> Bundle<T> {
    #[inline(always)]
    pub fn splat(v: Vec3) -> Self {
        Self(v.to_array().map(T::broadcast))
    }
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> T {
        let [x, y, z] = self.0;
        let [u, v, w] = rhs.0;
        x * u + y * v + z * w
    }
    #[inline(always)]
    pub fn scaled(self, t: T) -> Self {
        Self(self.0.map(|a| a * t))
    }
    #[inline(always)]
    pub fn advance(self, d: Self, t: T) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + d.0[i] * t))
    }
    #[inline(always)]
    pub fn transform(self, m: Mat3) -> Self {
        Self(std::array::from_fn(|i| self.dot(Self::splat(m.row(i)))))
    }
    #[inline(always)]
    pub fn normal(self, m: Mat3) -> Self {
        let n = self.transform(m);
        n.scaled(T::broadcast(1.) / n.dot(n).sqrt())
    }
    #[inline(always)]
    pub fn refract(self, normal: Self, eta: T) -> Self {
        let one = T::broadcast(1.);
        let c = -self.dot(normal);
        // A negative radicand (TIR) yields NaN. Those lanes are rejected at
        // the receiver along with aperture misses; no invalid splat is uploaded.
        self.scaled(eta)
            .advance(normal, eta * c - (one - eta * eta * (one - c * c)).sqrt())
    }
}

impl Receiver {
    pub fn diameter(self) -> usize {
        self.resolution.clamp(4, 256).next_multiple_of(4) as usize
    }
    /// Trace with the widest lanes of this CPU: eight rays per step with AVX2 (detected
    /// at run time), four elsewhere. The photons equal [`Self::trace`] for any lane type.
    pub fn trace_wide(self, lens: Lens, sun: Vec3, out: &mut Vec<Photon>) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { self.trace_avx2(lens, sun, out) };
        }
        self.trace::<Vec4>(lens, sun, out);
    }
    /// [`Self::trace`] with 256-bit AVX2 lanes and packed photon stores.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn trace_avx2(self, lens: Lens, sun: Vec3, out: &mut Vec<Photon>) {
        use avx2::*;
        use std::arch::x86_64::*;
        let mat = lens.material;
        let focus = mat.focus.clamp(0., 1.);
        if focus == 0. || sun.y <= 0. {
            return;
        }
        let m = Mat3::from(lens.world.matrix3);
        let inv = Mat3::from(lens.inverse.matrix3);
        let axis_raw = inv * sun;
        let area = m.determinant().abs() * axis_raw.length();
        let size = self.diameter();
        let step = 2. / size as f32;
        let aperture = area.sqrt();
        let radius = aperture * (step * 1.8 + mat.roughness.clamp(0., 1.).powi(2) * 0.18);
        let weight = mat.direct() * focus * step * step * area * 4. / std::f32::consts::PI.powi(2);
        let flux = self.albedo.clamp(0., 1.) * weight;
        let sigma = mat.extinction();
        let axis = axis_raw.normalize();
        let (u, v) = axis.any_orthonormal_pair();
        out.reserve(size * size);
        let (spare, mut len) = (out.as_mut_ptr(), out.len());
        let n = splat(mat.ior.clamp(1., 4.));
        let one = splat(1.);
        let two_neg = splat(-2.);
        let zero = _mm256_setzero_ps();
        let pu = v3_splat(u);
        let pv = v3_splat(v);
        let paxis = v3_splat(axis);
        let neg_sun = v3_splat(-sun);
        let center = v3_splat(lens.world.translation.into());
        let mr = mat3_rows(m);
        let invr = mat3_rows(inv);
        let invtr = mat3_rows(inv.transpose());
        let s_step = splat(step);
        let s_radius = splat(radius);
        let s_three = splat(3.);
        let s_neg1 = splat(-1.);
        let s_maxw = splat(5. * aperture);
        let s_flux = splat(flux);
        let eta_in = div(one, n);
        let offsets = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
        let sigma_x = splat(sigma.x);
        let sigma_y = splat(sigma.y);
        let sigma_z = splat(sigma.z);
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let inf = _mm256_set1_ps(f32::INFINITY);
        let receiver_y = splat(self.y);
        for row in 0..size {
            let yf = (row as f32 + 0.5) * step - 1.;
            let y = splat(yf);
            let shift = (row as f32 * 0.618_034).fract();
            let half = (1. - yf * yf).max(0.).sqrt();
            let first = (((1. - half) / step - shift).floor().max(1.) as usize - 1) / 8 * 8;
            let last = (((1. + half) / step).ceil() as usize + 1).min(size);
            let shift_v = splat(shift);
            for col in (first..last).step_by(8) {
                let x = sub(
                    mul(add(add(splat(col as f32), offsets), shift_v), s_step),
                    one,
                );
                let height = sqrt(sub(sub(one, mul(x, x)), mul(y, y)));
                let entry = advance(advance(scaled(pu, x), pv, y), paxis, height);
                let dir = refract(neg_sun, normal(entry, invtr), eta_in);
                let local = transform(dir, invr);
                let chord = div(mul(two_neg, dot(entry, local)), dot(local, local));
                let exit = advance(entry, local, chord);
                let ray = refract(dir, scaled(normal(exit, invtr), s_neg1), n);
                let p = advance(center, transform(exit, mr), one);
                let t = div(sub(receiver_y, p.y), ray.y);
                let a = add(p.x, mul(ray.x, t));
                let b = add(p.z, mul(ray.z, t));
                let rim = sub(one, height);
                let width = add(
                    s_radius,
                    mul(s_step, min(mul(mul(mul(s_three, rim), rim), t), s_maxw)),
                );
                let density = div(s_flux, mul(width, width));
                // Same validity predicate as the scalar lanes: ordered greater
                // and less tests reject NaN, and |x| < inf rejects NaN and ±inf.
                let vt = _mm256_cmp_ps(t, zero, _CMP_GT_OQ);
                let vr = _mm256_cmp_ps(ray.y, zero, _CMP_LT_OQ);
                let fa = _mm256_cmp_ps(_mm256_and_ps(a, absmask), inf, _CMP_LT_OQ);
                let fb = _mm256_cmp_ps(_mm256_and_ps(b, absmask), inf, _CMP_LT_OQ);
                let vm = _mm256_and_ps(_mm256_and_ps(vt, vr), _mm256_and_ps(fa, fb));
                let count = (size - col).min(8);
                let full = (1u32 << count) - 1;
                let mask = (_mm256_movemask_ps(vm) as u32) & full;
                if mask == 0 {
                    continue;
                }
                // Transpose the eight field vectors into eight Photon records.
                let t0 = _mm256_unpacklo_ps(a, b);
                let t1 = _mm256_unpackhi_ps(a, b);
                let t2 = _mm256_unpacklo_ps(chord, width);
                let t3 = _mm256_unpackhi_ps(chord, width);
                let t4 = _mm256_unpacklo_ps(sigma_x, sigma_y);
                let t5 = _mm256_unpackhi_ps(sigma_x, sigma_y);
                let t6 = _mm256_unpacklo_ps(sigma_z, density);
                let t7 = _mm256_unpackhi_ps(sigma_z, density);
                let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
                let s1 = _mm256_shuffle_ps(t0, t2, 0xee);
                let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
                let s3 = _mm256_shuffle_ps(t1, t3, 0xee);
                let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
                let s5 = _mm256_shuffle_ps(t4, t6, 0xee);
                let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
                let s7 = _mm256_shuffle_ps(t5, t7, 0xee);
                let p0 = _mm256_permute2f128_ps(s0, s4, 0x20);
                let p4 = _mm256_permute2f128_ps(s0, s4, 0x31);
                let p1 = _mm256_permute2f128_ps(s1, s5, 0x20);
                let p5 = _mm256_permute2f128_ps(s1, s5, 0x31);
                let p2 = _mm256_permute2f128_ps(s2, s6, 0x20);
                let p6 = _mm256_permute2f128_ps(s2, s6, 0x31);
                let p3 = _mm256_permute2f128_ps(s3, s7, 0x20);
                let p7 = _mm256_permute2f128_ps(s3, s7, 0x31);
                if mask == 255 {
                    // SAFETY: all eight lanes are in range and each reserved Photon
                    // comprises exactly eight contiguous f32s. Unaligned stores are valid.
                    unsafe {
                        let dst = spare.add(len) as *mut f32;
                        _mm256_storeu_ps(dst, p0);
                        _mm256_storeu_ps(dst.add(8), p1);
                        _mm256_storeu_ps(dst.add(16), p2);
                        _mm256_storeu_ps(dst.add(24), p3);
                        _mm256_storeu_ps(dst.add(32), p4);
                        _mm256_storeu_ps(dst.add(40), p5);
                        _mm256_storeu_ps(dst.add(48), p6);
                        _mm256_storeu_ps(dst.add(56), p7);
                    }
                    len += 8;
                    continue;
                }
                let packed = [p0, p1, p2, p3, p4, p5, p6, p7];
                // SAFETY: each Photon is a repr(C) pair of contiguous [f32;4] fields.
                let photons: [Photon; 8] = unsafe { std::mem::transmute(packed) };
                let mut hits = mask;
                while hits != 0 {
                    let i = hits.trailing_zeros() as usize;
                    // SAFETY: the mask includes only rays inside the reserved grid.
                    unsafe { spare.add(len).write(photons[i]) };
                    len += 1;
                    hits &= hits - 1;
                }
            }
        }
        // SAFETY: each additional photon below len has been written above.
        unsafe { out.set_len(len) };
    }
    #[inline(always)]
    pub fn trace<T: Lane>(self, lens: Lens, sun: Vec3, out: &mut Vec<Photon>) {
        let mat = lens.material;
        let focus = mat.focus.clamp(0., 1.);
        if focus == 0. || sun.y <= 0. {
            return;
        }
        let m = Mat3::from(lens.world.matrix3);
        let inv = Mat3::from(lens.inverse.matrix3);
        let axis = inv * sun;
        let area = m.determinant().abs() * axis.length();
        let size = self.diameter();
        let step = 2. / size as f32;
        let aperture = area.sqrt();
        let radius = aperture * (step * 1.8 + mat.roughness.clamp(0., 1.).powi(2) * 0.18);
        // Integrated flux per beam. Divide by the splat area only after
        // widening divergent rays, so filtering doesn't add energy.
        let weight = mat.direct() * focus * step * step * area * 4. / std::f32::consts::PI.powi(2);
        let flux = self.albedo.clamp(0., 1.) * weight;
        let sigma = mat.extinction();
        let axis = axis.normalize();
        let (u, v) = axis.any_orthonormal_pair();
        let packet = Bundle::<T>::splat;
        let s = T::broadcast;
        let n = s(mat.ior.clamp(1., 4.));
        let center = packet(lens.world.translation.into());
        out.reserve(size * size);
        let (spare, mut len) = (out.as_mut_ptr(), out.len());
        for row in 0..size {
            let y = s((row as f32 + 0.5) * step - 1.);
            // Shear successive rows by the golden ratio to break up grid caustics.
            let shift = (row as f32 * 0.618_034).fract();
            // Only the chord of the unit disk on this row can refract: outside it the
            // height below is NaN and every lane is rejected. One column of slack on
            // each side covers the rounding of the bounds.
            let y0 = (row as f32 + 0.5) * step - 1.;
            let half = (1. - y0 * y0).max(0.).sqrt();
            let first =
                (((1. - half) / step - shift).floor().max(1.) as usize - 1) / T::WIDTH * T::WIDTH;
            let last = (((1. + half) / step).ceil() as usize + 1).min(size);
            for col in (first..last).step_by(T::WIDTH) {
                let x = (s(col as f32) + T::offsets() + s(shift)) * s(step) - s(1.);
                let height = (s(1.) - x * x - y * y).sqrt();
                let entry = packet(u)
                    .scaled(x)
                    .advance(packet(v), y)
                    .advance(packet(axis), height);
                let dir = packet(-sun).refract(entry.normal(inv.transpose()), s(1.) / n);
                let local = dir.transform(inv);
                let chord = s(-2.) * entry.dot(local) / local.dot(local);
                let exit = entry.advance(local, chord);
                let ray = dir.refract(exit.normal(inv.transpose()).scaled(s(-1.)), n);
                let p = center.advance(exit.transform(m), s(1.));
                let t = (s(self.y) - p.0[1]) / ray.0[1];
                let [a, _, b] = p.advance(ray, t).0;
                // Beams at the rim fan out faster and meet the plate obliquely.
                // Estimate their footprint from the aperture angle and propagation
                // distance, bounding overdraw.
                let rim = s(1.) - height;
                let width = s(radius) + s(step) * (s(3.) * rim * rim * t).least(s(5. * aperture));
                let density = s(flux) / (width * width);
                for lane in 0..T::WIDTH.min(size - col) {
                    let (x, z) = (a.lane(lane), b.lane(lane));
                    let valid = t.lane(lane) > 0.
                        && ray.0[1].lane(lane) < 0.
                        && x.is_finite()
                        && z.is_finite();
                    if valid {
                        // SAFETY: `reserve(size * size)` above left room for one photon
                        // per ray; `len` grows by at most one per accepted ray, so the
                        // slot is inside the allocation.
                        unsafe {
                            spare.add(len).write(Photon {
                                center: [x, z, chord.lane(lane), width.lane(lane)],
                                flux: [sigma.x, sigma.y, sigma.z, density.lane(lane)],
                            });
                        }
                        len += 1;
                    }
                }
            }
        }
        // SAFETY: every element below `len` was written above or was already initialized.
        unsafe { out.set_len(len) };
    }
}

/// AVX2 transport primitives. Keep matrix rows in registers across packets.
///
/// # Safety
/// Every function here uses AVX2 instructions and may only run on a CPU with
/// AVX2. [`super::Receiver::trace_avx2`] carries the matching `target_feature` and
/// [`super::Receiver::trace_wide`] checks the feature at run time before dispatching.
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use glam::{Mat3, Vec3};

    pub type V = __m256;
    pub use std::arch::x86_64::{
        __m256, _mm256_add_ps as add, _mm256_div_ps as div, _mm256_min_ps as min,
        _mm256_mul_ps as mul, _mm256_set1_ps as splat, _mm256_sqrt_ps as sqrt,
        _mm256_sub_ps as sub,
    };

    #[derive(Clone, Copy)]
    pub struct V3 {
        pub x: V,
        pub y: V,
        pub z: V,
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn v3_splat(v: Vec3) -> V3 {
        V3 {
            x: splat(v.x),
            y: splat(v.y),
            z: splat(v.z),
        }
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn scaled(v: V3, t: V) -> V3 {
        V3 {
            x: mul(v.x, t),
            y: mul(v.y, t),
            z: mul(v.z, t),
        }
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn advance(v: V3, d: V3, t: V) -> V3 {
        V3 {
            x: add(v.x, mul(d.x, t)),
            y: add(v.y, mul(d.y, t)),
            z: add(v.z, mul(d.z, t)),
        }
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn dot(a: V3, b: V3) -> V {
        add(add(mul(a.x, b.x), mul(a.y, b.y)), mul(a.z, b.z))
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn transform(v: V3, m: [V3; 3]) -> V3 {
        V3 {
            x: dot(m[0], v),
            y: dot(m[1], v),
            z: dot(m[2], v),
        }
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn normal(v: V3, m: [V3; 3]) -> V3 {
        let n = transform(v, m);
        scaled(n, div(splat(1.), sqrt(dot(n, n))))
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn refract(v: V3, normal: V3, eta: V) -> V3 {
        let one = splat(1.);
        let c = mul(dot(v, normal), splat(-1.));
        let rad = sub(one, mul(mul(eta, eta), sub(one, mul(c, c))));
        let t = sub(mul(eta, c), sqrt(rad));
        advance(scaled(v, eta), normal, t)
    }
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn mat3_rows(m: Mat3) -> [V3; 3] {
        [v3_splat(m.row(0)), v3_splat(m.row(1)), v3_splat(m.row(2))]
    }
}
