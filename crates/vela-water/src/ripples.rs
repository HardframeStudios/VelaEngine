//! Linear shallow-water perturbations with reflecting walls. A one-cell
//! Neumann halo lets the entire interior run as one stencil, including tails.
use crate::Surface;
use glam::{Vec2, Vec3};

#[derive(Clone)]
pub struct Ripples {
    pub width: usize,
    pub height: usize,
    pub spacing: f32,
    pub origin: Vec2,
    pub speed: f32,
    pub damping: f32,
    pub elevation: Vec<f32>,
    pub velocity: Vec<f32>,
    pub next: Vec<f32>,
}
impl Ripples {
    pub fn new(width: usize, height: usize, spacing: f32, depth: f32) -> Option<Self> {
        if width.min(height) < 2
            || !spacing.is_finite()
            || spacing <= 0.
            || !(9.81 * depth).is_finite()
            || depth <= 0.
        {
            return None;
        }
        let n = width.checked_add(2)?.checked_mul(height.checked_add(2)?)?;
        if n > isize::MAX as usize / size_of::<f32>() {
            return None;
        }
        Some(Self {
            width,
            height,
            spacing,
            origin: Vec2::ZERO,
            speed: (9.81 * depth).sqrt(),
            damping: 0.8,
            elevation: vec![0.; n],
            velocity: vec![0.; n],
            next: vec![0.; n],
        })
    }
    pub fn index(&self, x: usize, y: usize) -> usize {
        (y + 1) * (self.width + 2) + x + 1
    }
    pub fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.elevation
            .chunks_exact(self.width + 2)
            .skip(1)
            .take(self.height)
            .map(|r| &r[1..=self.width])
    }
    /// Maximum over physical cells only. Bilinear probes are convex
    /// combinations of these heights, so this also bounds every probe.
    pub fn max_elevation(&self) -> f32 {
        let mut peak = glam::Vec4::splat(f32::NEG_INFINITY);
        let mut edge = f32::NEG_INFINITY;
        for row in self.rows() {
            let (blocks, tail) = row.as_chunks::<4>();
            for &v in blocks {
                peak = peak.max(glam::Vec4::from_array(v));
            }
            edge = tail.iter().copied().fold(edge, f32::max);
        }
        peak.max_element().max(edge)
    }
    /// A central impulse with an equal, opposite annulus. Even corner hits
    /// don't add water. Strength is vertical speed, not displacement per tick.
    pub fn splash(&mut self, point: Vec2, radius: f32, speed: f32) -> bool {
        let p = (point - self.origin) / self.spacing;
        if !p.is_finite()
            || p.min_element() < 0.
            || p.x > (self.width - 1) as f32
            || p.y > (self.height - 1) as f32
            || !radius.is_finite()
            || radius <= 0.
            || !speed.is_finite()
        {
            return false;
        }
        let r = (radius / self.spacing).max(2.);
        let lo = p - Vec2::splat(r);
        let hi = p + Vec2::splat(r);
        let xs = lo.x as usize..=(hi.x as usize).min(self.width - 1);
        let ys = lo.y as usize..=(hi.y as usize).min(self.height - 1);
        let weight = |x: usize, y: usize| {
            (1. - (Vec2::new(x as f32, y as f32) - p).length_squared() / (r * r)).max(0.)
        };
        let (mut sum, mut square) = (0., 0.);
        for y in ys.clone() {
            for x in xs.clone() {
                let w = weight(x, y);
                sum += w;
                square += w * w;
            }
        }
        let mean = square / sum;
        for y in ys {
            for x in xs.clone() {
                let w = weight(x, y);
                let i = self.index(x, y);
                self.velocity[i] += 3. * speed * w * (w - mean);
            }
        }
        true
    }
    /// Add the local height, slope and vertical velocity at a world-space
    /// probe. Outside the patch the underlying surface remains unchanged.
    pub fn overlay(&self, surface: &mut Surface) -> bool {
        let p = (Vec2::new(surface.position.x, surface.position.z) - self.origin) / self.spacing;
        if !p.is_finite()
            || p.min_element() < 0.
            || p.x > (self.width - 1) as f32
            || p.y > (self.height - 1) as f32
        {
            return false;
        }
        let x = (p.x as usize).min(self.width - 2);
        let y = (p.y as usize).min(self.height - 2);
        let i = self.index(x, y);
        let j = i + self.width + 2;
        let t = p - Vec2::new(x as f32, y as f32);
        let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
        let sample = |v: &[f32]| mix(mix(v[i], v[i + 1], t.x), mix(v[j], v[j + 1], t.x), t.y);
        let h = &self.elevation;
        let dx = mix(h[i + 1] - h[i], h[j + 1] - h[j], t.y);
        let dz = mix(h[j] - h[i], h[j + 1] - h[i + 1], t.x);
        let lift = sample(h);
        surface.position.y += lift;
        surface.depth = (surface.depth + lift).max(0.);
        surface.velocity.y += sample(&self.velocity);
        surface.normal = (surface.normal
            - Vec3::new(dx, 0., dz) * (surface.normal.y / self.spacing))
            .normalize_or_zero();
        true
    }
    /// Symplectic Euler; keep c*dt/dx below 1/sqrt(2). Reject unreasonable
    /// catch-up instead of silently violating stability or hanging a frame.
    pub fn step(&mut self, dt: f32) -> usize {
        let count = (dt * self.speed / self.spacing / 0.68).ceil() as usize;
        if !(1..=256).contains(&count) || !dt.is_finite() || dt <= 0. {
            return 0;
        }
        let dt = dt / count as f32;
        let k = (self.speed / self.spacing).powi(2) * dt;
        let damping = (-self.damping.max(0.) * dt).exp();
        let stride = self.width + 2;
        for _ in 0..count {
            let h = &mut self.elevation;
            for row in h.chunks_exact_mut(stride).skip(1).take(self.height) {
                row[0] = row[1];
                row[stride - 1] = row[stride - 2];
            }
            h.copy_within(stride..stride * 2, 0);
            h.copy_within(
                self.height * stride..(self.height + 1) * stride,
                (self.height + 1) * stride,
            );
            let interior = stride + 1..(self.height + 1) * stride - 1;
            // The two halo columns between successive rows are overwritten
            // before reads; their computed values never feed a physical cell.
            stencil(
                h,
                &mut self.velocity[interior.clone()],
                &mut self.next[interior],
                stride,
                k,
                damping,
                dt,
            );
            std::mem::swap(&mut self.next, &mut self.elevation);
        }
        count
    }
}

/// Advance a contiguous run starting at `stride + 1` in a halo-padded field.
/// The velocity and destination slices are the run itself, without end halos.
pub fn stencil(
    h: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    stride: usize,
    k: f32,
    damping: f32,
    dt: f32,
) {
    assert_eq!(velocity.len(), out.len());
    let n = velocity.len();
    assert!(stride > 0 && h.len() > n && stride <= (h.len() - n - 1) / 2);

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    let done = {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        // SAFETY: NEON enabled; for `i + 8 <= n`, `p = h + i + stride + 1`, the reads span
        // `[i + 1 .. i + 8 + 2*stride]` which fits inside `h` by the assertion above.
        unsafe {
            let vk = vdupq_n_f32(k);
            let vdamp = vdupq_n_f32(damping);
            let vdt = vdupq_n_f32(dt);
            let v4 = vdupq_n_f32(4.);
            let hp = h.as_ptr().add(stride + 1);
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            while i + 8 <= n {
                let p0 = hp.add(i);
                let p1 = hp.add(i + 4);
                let c0 = vld1q_f32(p0);
                let c1 = vld1q_f32(p1);
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let s1 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p1.sub(1)), vld1q_f32(p1.add(1))),
                    vaddq_f32(vld1q_f32(p1.sub(stride)), vld1q_f32(p1.add(stride))),
                );
                let lap0 = vsubq_f32(s0, vmulq_f32(v4, c0));
                let lap1 = vsubq_f32(s1, vmulq_f32(v4, c1));
                let sp0 = vmulq_f32(vaddq_f32(vld1q_f32(vp.add(i)), vmulq_f32(lap0, vk)), vdamp);
                let sp1 = vmulq_f32(
                    vaddq_f32(vld1q_f32(vp.add(i + 4)), vmulq_f32(lap1, vk)),
                    vdamp,
                );
                vst1q_f32(vp.add(i), sp0);
                vst1q_f32(vp.add(i + 4), sp1);
                vst1q_f32(op.add(i), vaddq_f32(c0, vmulq_f32(sp0, vdt)));
                vst1q_f32(op.add(i + 4), vaddq_f32(c1, vmulq_f32(sp1, vdt)));
                i += 8;
            }
            while i + 4 <= n {
                let p0 = hp.add(i);
                let c0 = vld1q_f32(p0);
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let lap0 = vsubq_f32(s0, vmulq_f32(v4, c0));
                let sp0 = vmulq_f32(vaddq_f32(vld1q_f32(vp.add(i)), vmulq_f32(lap0, vk)), vdamp);
                vst1q_f32(vp.add(i), sp0);
                vst1q_f32(op.add(i), vaddq_f32(c0, vmulq_f32(sp0, vdt)));
                i += 4;
            }
        }
        i
    };

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    let done = {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        // SAFETY: AVX2 enabled; reads/writes fit inside `h`, `velocity`, `out` by the assertion above.
        unsafe {
            let vk = _mm256_set1_ps(k);
            let vdamp = _mm256_set1_ps(damping);
            let vdt = _mm256_set1_ps(dt);
            let v4 = _mm256_set1_ps(4.);
            let hp = h.as_ptr().add(stride + 1);
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            while i + 8 <= n {
                let p0 = hp.add(i);
                let c0 = _mm256_loadu_ps(p0);
                let x = _mm256_add_ps(_mm256_loadu_ps(p0.sub(1)), _mm256_loadu_ps(p0.add(1)));
                let z = _mm256_add_ps(
                    _mm256_loadu_ps(p0.sub(stride)),
                    _mm256_loadu_ps(p0.add(stride)),
                );
                let lap = _mm256_sub_ps(_mm256_add_ps(x, z), _mm256_mul_ps(v4, c0));
                let sp = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_mul_ps(lap, vk)),
                    vdamp,
                );
                _mm256_storeu_ps(vp.add(i), sp);
                _mm256_storeu_ps(op.add(i), _mm256_add_ps(c0, _mm256_mul_ps(sp, vdt)));
                i += 8;
            }
        }
        i
    };

    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    let done = {
        use std::arch::x86_64::*;
        let (speeds, _) = velocity.as_chunks_mut::<4>();
        let (heights, _) = out.as_chunks_mut::<4>();
        // SAFETY: SSE2 enabled; reads/writes fit inside `h`, `velocity`, `out` by the assertion above.
        unsafe {
            let (vk, vdamp, vdt, v4) = (
                _mm_set1_ps(k),
                _mm_set1_ps(damping),
                _mm_set1_ps(dt),
                _mm_set1_ps(4.),
            );
            for (i, (v, next)) in speeds.iter_mut().zip(heights).enumerate() {
                let p = h.as_ptr().add(4 * i + stride + 1);
                let center = _mm_loadu_ps(p);
                let x = _mm_add_ps(_mm_loadu_ps(p.sub(1)), _mm_loadu_ps(p.add(1)));
                let z = _mm_add_ps(_mm_loadu_ps(p.sub(stride)), _mm_loadu_ps(p.add(stride)));
                let lap = _mm_sub_ps(_mm_add_ps(x, z), _mm_mul_ps(v4, center));
                let speed = _mm_mul_ps(
                    _mm_add_ps(_mm_loadu_ps(v.as_ptr()), _mm_mul_ps(lap, vk)),
                    vdamp,
                );
                _mm_storeu_ps(v.as_mut_ptr(), speed);
                _mm_storeu_ps(
                    next.as_mut_ptr(),
                    _mm_add_ps(center, _mm_mul_ps(speed, vdt)),
                );
            }
        }
        speeds.len() * 4
    };

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    let done = 0;

    scalar(
        &h[done..],
        &mut velocity[done..],
        &mut out[done..],
        stride,
        k,
        damping,
        dt,
    );
}
pub fn scalar(
    h: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    stride: usize,
    k: f32,
    damping: f32,
    dt: f32,
) {
    for (i, (v, next)) in velocity.iter_mut().zip(out).enumerate() {
        let j = i + stride + 1;
        let lap = (h[j - 1] + h[j + 1]) + (h[j - stride] + h[j + stride]) - 4. * h[j];
        *v = (*v + lap * k) * damping;
        *next = h[j] + *v * dt;
    }
}
