//! One-time bake from linear equirectangular RGB to a split-sum lighting probe.
//! Y up, -Z at the center of the panorama, +X at u=.75. No image codec required.
use glam::{DVec3, Vec3};
use std::{
    f32::consts::{PI, TAU},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Most threads one [`Probe::bake`] spawns.
pub const MAX_BAKE_THREADS: usize = 16;

/// Whether a bake is long enough to pay for spawning threads: about a millisecond
/// of filtered lookups on one core.
pub fn texels_worth_threads(size: u32, samples: u32) -> bool {
    u64::from(size) * u64::from(size) * u64::from(samples) >= 32_768
}

/// Mip-major, then WebGPU cube face order (+X,-X,+Y,-Y,+Z,-Z), RGBA16F.
/// SH polynomial coefficients include cosine convolution and Lambert's 1/pi.
#[derive(Clone, Debug)]
pub struct Probe {
    pub size: u32,
    pub texels: Vec<[u16; 4]>,
    pub diffuse: [[f32; 4]; 9],
}

pub fn basis(n: Vec3) -> [f32; 9] {
    let [x, y, z] = n.to_array();
    [
        1.,
        x,
        y,
        z,
        x * y,
        y * z,
        z * x,
        x * x - y * y,
        3. * z * z - 1.,
    ]
}

pub fn face_direction(face: usize, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1., -v, -u),
        1 => Vec3::new(-1., -v, u),
        2 => Vec3::new(u, 1., v),
        3 => Vec3::new(u, -1., -v),
        4 => Vec3::new(u, -v, 1.),
        _ => Vec3::new(-u, -v, -1.),
    }
    .normalize()
}

/// Weighted RGB and normalization in one register. Inputs are four contiguous
/// floats; unaligned loads/stores require neither padding nor special alignment.
#[inline]
pub fn accumulate(sum: &mut [f32; 4], rgb: Vec3, weight: f32) {
    let sample = rgb.extend(1.).to_array();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled at compile time. Both arrays contain exactly four
    // initialized f32s, and sum is exclusively borrowed for the entire store.
    unsafe {
        use std::arch::aarch64::*;
        let a = vld1q_f32(sum.as_ptr());
        let b = vld1q_f32(sample.as_ptr());
        vst1q_f32(sum.as_mut_ptr(), vfmaq_n_f32(a, b, weight));
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for (a, b) in sum.iter_mut().zip(sample) {
        *a = b.mul_add(weight, *a);
    }
}

/// Integrate the nine polynomial basis functions over each lat-long texel,
/// treating radiance as constant inside its footprint. Separate longitude
/// and latitude moments so trig and the second band cost O(width + height).
/// This keeps sub-cubemap lights and preserves even a one-texel furnace.
pub fn panorama_diffuse(rows: std::slice::ChunksExact<'_, [f32; 3]>) -> [[f32; 4]; 9] {
    use std::f64::consts::{PI, TAU};
    let mut sh = [DVec3::ZERO; 9];
    let Some(first) = rows.clone().next() else {
        return [[0.; 4]; 9];
    };
    let da = TAU / first.len() as f64;
    let dt = PI / rows.len() as f64;
    let longitude: Vec<_> = (0..first.len())
        .map(|x| {
            let a = (x as f64 + 0.5) * da - PI;
            let (s, c) = a.sin_cos();
            let first = 2. * (0.5 * da).sin();
            let second = 0.5 * da.sin();
            [
                da,
                first * s,
                -first * c,
                da * 0.5 - second * (c * c - s * s),
                -2. * second * s * c,
            ]
        })
        .collect();
    for (row, pixels) in rows.enumerate() {
        // Moments of 1, sin(a), -cos(a), sin²(a), -sin(a)cos(a).
        let mut m = [DVec3::ZERO; 5];
        for (&rgb, weights) in pixels.iter().zip(&longitude) {
            let l = Vec3::from(rgb)
                .clamp(Vec3::ZERO, Vec3::splat(65504.))
                .as_dvec3();
            for (sum, &w) in m.iter_mut().zip(weights) {
                *sum += l * w;
            }
        }
        let (s0, y0) = (row as f64 * dt).sin_cos();
        let (s1, y1) = ((row + 1) as f64 * dt).sin_cos();
        let area = y0 - y1;
        let yy = (y0.powi(3) - y1.powi(3)) / 3.;
        let radial = 0.5 * (dt + s0 * y0 - s1 * y1);
        let cross = (s1.powi(3) - s0.powi(3)) / 3.;
        sh[0] += m[0] * area;
        sh[1] += m[1] * radial;
        sh[2] += m[0] * (0.5 * (y0 * y0 - y1 * y1));
        sh[3] += m[2] * radial;
        sh[4] += m[1] * cross;
        sh[5] += m[2] * cross;
        sh[6] += m[4] * (area - yy);
        sh[7] += m[3] * (area - yy) - m[0] * yy;
        sh[8] += (m[0] - m[3]) * (3. * (area - yy)) - m[0] * area;
    }
    // Reciprocal mean square of each basis times cosine factors 1, 2/3, 1/4.
    let scale = [1., 2., 2., 2., 3.75, 3.75, 3.75, 0.9375, 0.3125];
    std::array::from_fn(|i| {
        (sh[i] * (scale[i] / (4. * PI)))
            .as_vec3()
            .extend(0.)
            .to_array()
    })
}

/// A row-major equirectangular image of linear radiance.
#[derive(Clone, Copy)]
pub struct Panorama<'a> {
    pub pixels: &'a [[f32; 3]],
    pub extent: [usize; 2],
}

impl Panorama<'_> {
    pub fn sample(self, n: Vec3) -> Vec3 {
        let Self {
            pixels,
            extent: [w, h],
        } = self;
        let u = (n.x.atan2(-n.z) / TAU + 0.5) * w as f32 - 0.5;
        let v = (n.y.clamp(-1., 1.).acos() / PI * h as f32 - 0.5).clamp(0., (h - 1) as f32);
        let x = (u.floor() as i64).rem_euclid(w as i64) as usize;
        let row = |y: usize| {
            let p = &pixels[y * w..][..w];
            Vec3::from(p[x]).lerp(Vec3::from(p[(x + 1) % w]), u - u.floor())
        };
        row(v as usize)
            .lerp(row((v as usize + 1).min(h - 1)), v.fract())
            .clamp(Vec3::ZERO, Vec3::splat(65504.))
    }
    #[inline(always)]
    pub fn filter(self, n: Vec3, kernel: &[Vec3]) -> Vec3 {
        let (a, b) = n.any_orthonormal_pair();
        let mut sum = [0.; 4];
        for l in kernel {
            let dir = a * l.x + b * l.y + n * l.z;
            accumulate(&mut sum, self.sample(dir), l.z);
        }
        Vec3::from_slice(&sum) / sum[3]
    }

    /// Keep the fused accumulations in hardware throughout the sample loop.
    ///
    /// # Safety
    /// The CPU must support FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    pub fn filter_fma(self, n: Vec3, kernel: &[Vec3]) -> Vec3 {
        self.filter(n, kernel)
    }
}

impl Probe {
    pub fn irradiance_over_pi(&self, normal: Vec3) -> Vec3 {
        self.diffuse
            .iter()
            .zip(basis(normal.normalize_or(Vec3::Y)))
            .map(|(c, b)| Vec3::from_slice(c) * b)
            .sum::<Vec3>()
            .max(Vec3::ZERO)
    }

    /// `size` is a power-of-two face width. `samples` controls the cost of each
    /// filtered texel. Mip zero is sharp; mip r * log2(size) uses GGX alpha=r².
    pub fn bake(pixels: &[[f32; 3]], extent: [u32; 2], size: u32, samples: u32) -> Option<Self> {
        let [w, h] = extent.map(|n| n as usize);
        if w == 0
            || h == 0
            || w.checked_mul(h)? != pixels.len()
            || !size.is_power_of_two()
            || size > 2048
            || !(1..=65536).contains(&samples)
            || pixels.iter().flatten().any(|x| !x.is_finite())
        {
            return None;
        }
        let image = Panorama {
            pixels,
            extent: [w, h],
        };

        let diffuse = panorama_diffuse(pixels.chunks_exact(w));
        let last = size.ilog2();
        // Hammersley GGX half vectors for V=N. Reflect once per mip, retaining just
        // the directions above the tangent plane. Mip zero is sharp: no kernel.
        let kernels: Vec<Vec<Vec3>> = (0..=last)
            .map(|mip| {
                let mut kernel = Vec::with_capacity(if mip == 0 { 0 } else { samples as usize });
                if mip != 0 {
                    let alpha2 = (mip as f32 / last as f32).powi(4);
                    for i in 0..samples {
                        let t = i.reverse_bits() as f32 * (1. / 4294967296.);
                        let z = 2. * (1. - t) / (1. - t + alpha2 * t) - 1.;
                        if z > 0. {
                            let (s, c) = (TAU * i as f32 / samples as f32).sin_cos();
                            let r = (1. - z * z).max(0.).sqrt();
                            kernel.push(Vec3::new(c * r, s * r, z));
                        }
                    }
                }
                kernel
            })
            .collect();
        let mut texels = vec![[0u16; 4]; 8 * size as usize * size as usize - 2];
        // Every texel is its own integral, so rows of texels are independent jobs.
        // Mip-major, face, then row: the order of `texels`.
        let mut rows = Vec::with_capacity(6 * (2 * size as usize - 1));
        let mut rest = texels.as_mut_slice();
        for mip in 0..=last {
            let side = (size >> mip) as usize;
            for face in 0..6 {
                for y in 0..side {
                    let (row, tail) = rest.split_at_mut(side);
                    rest = tail;
                    rows.push(Mutex::new((mip as usize, face, y, row)));
                }
            }
        }
        let next = AtomicUsize::new(0);
        #[cfg(target_arch = "x86_64")]
        let has_fma = std::arch::is_x86_feature_detected!("fma");
        let work = || {
            while let Some(job) = rows.get(next.fetch_add(1, Ordering::Relaxed)) {
                let mut job = job.lock().unwrap_or_else(PoisonError::into_inner);
                let (mip, face, y, ref mut row) = *job;
                let (side, kernel) = (row.len(), &kernels[mip]);
                let coord = |i: usize| (2. * i as f32 + 1.) / side as f32 - 1.;
                for (x, texel) in row.iter_mut().enumerate() {
                    let n = face_direction(face, coord(x), coord(y));
                    let rgb = if mip == 0 {
                        image.sample(n)
                    } else {
                        #[cfg(target_arch = "x86_64")]
                        if has_fma {
                            // SAFETY: FMA was detected before spawning workers.
                            unsafe { image.filter_fma(n, kernel) }
                        } else {
                            image.filter(n, kernel)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        image.filter(n, kernel)
                    };
                    *texel = rgb
                        .extend(1.)
                        .to_array()
                        .map(|x| half::f16::from_f32(x.min(65504.)).to_bits());
                }
            }
        };
        // A 64-pixel probe at 128 samples is 0.8 million panorama lookups, each an
        // atan2 and an acos: 33 ms on one thread. Small probes are not worth a spawn.
        let threads = if texels_worth_threads(size, samples) {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            1
        };
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            for _ in 1..threads.min(MAX_BAKE_THREADS) {
                scope.spawn(work);
            }
            work();
        });
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            work();
        }
        drop(rows);
        Some(Self {
            size,
            texels,
            diffuse,
        })
    }
}
