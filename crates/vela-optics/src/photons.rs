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
    fn lane(self, i: usize) -> f32;
}
impl Lane for f32 {
    const WIDTH: usize = 1;
    fn broadcast(x: f32) -> Self {
        x
    }
    fn offsets() -> Self {
        0.
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn lane(self, _: usize) -> f32 {
        self
    }
}
impl Lane for Vec4 {
    const WIDTH: usize = 4;
    fn broadcast(x: f32) -> Self {
        Vec4::splat(x)
    }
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
    fn lane(self, i: usize) -> f32 {
        self[i]
    }
}

#[derive(Clone, Copy)]
pub struct Bundle<T>(pub [T; 3]);
impl<T: Lane> Bundle<T> {
    pub fn splat(v: Vec3) -> Self {
        Self(v.to_array().map(T::broadcast))
    }
    pub fn dot(self, rhs: Self) -> T {
        let [x, y, z] = self.0;
        let [u, v, w] = rhs.0;
        x * u + y * v + z * w
    }
    pub fn scaled(self, t: T) -> Self {
        Self(self.0.map(|a| a * t))
    }
    pub fn advance(self, d: Self, t: T) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + d.0[i] * t))
    }
    pub fn transform(self, m: Mat3) -> Self {
        Self(std::array::from_fn(|i| self.dot(Self::splat(m.row(i)))))
    }
    pub fn normal(self, m: Mat3) -> Self {
        let n = self.transform(m);
        n.scaled(T::broadcast(1.) / n.dot(n).sqrt())
    }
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
        for row in 0..size {
            let y = s((row as f32 + 0.5) * step - 1.);
            // Shear successive rows by the golden ratio to break up grid caustics.
            let shift = (row as f32 * 0.618_034).fract();
            for col in (0..size).step_by(T::WIDTH) {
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
                for lane in 0..T::WIDTH {
                    let x = a.lane(lane);
                    let z = b.lane(lane);
                    if t.lane(lane) > 0.
                        && ray.0[1].lane(lane) < 0.
                        && x.is_finite()
                        && z.is_finite()
                    {
                        let distance = chord.lane(lane);
                        // Beams at the rim fan out faster and meet the plate
                        // obliquely. Estimate their footprint from the aperture
                        // angle and propagation distance, bounding overdraw.
                        let rim = 1. - height.lane(lane);
                        let width =
                            radius + step * (3. * rim * rim * t.lane(lane)).min(5. * aperture);
                        out.push(Photon {
                            center: [x, z, distance, width],
                            flux: [sigma.x, sigma.y, sigma.z, flux / (width * width)],
                        });
                    }
                }
            }
        }
    }
}
