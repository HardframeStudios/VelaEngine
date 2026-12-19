//! Software counterpart of the directional cloud deck in `sunset.glsl`.
use super::frame::smoothstep;
use crate::lighting::{SunLight, software::sun_disk_radiance};
use glam::{Vec2, Vec3, Vec3Swizzles};

#[inline]
pub fn hash_scalar(seeds: [u32; 4]) -> [f32; 4] {
    seeds.map(|h| {
        let h = (h ^ (h >> 16)).wrapping_mul(2246822519);
        let h = (h ^ (h >> 13)).wrapping_mul(3266489917);
        (h >> 8) as f32 * (1. / 16777216.)
    })
}

#[inline]
pub fn hash_x4(seeds: [u32; 4]) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let mut result = [0.; 4];
        // SAFETY: NEON is enabled at compile time. Both arrays contain exactly
        // four contiguous lanes; the load and store do not require SIMD alignment.
        unsafe {
            let h = vld1q_u32(seeds.as_ptr());
            let h = vmulq_n_u32(veorq_u32(h, vshrq_n_u32::<16>(h)), 2246822519);
            let h = vmulq_n_u32(veorq_u32(h, vshrq_n_u32::<13>(h)), 3266489917);
            vst1q_f32(
                result.as_mut_ptr(),
                vcvtq_n_f32_u32::<24>(vshrq_n_u32::<8>(h)),
            );
        }
        result
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    hash_scalar(seeds)
}

/// Four corners at once. Wrapping is part of the hash, including for negative cells.
#[inline]
pub fn noise(p: Vec2) -> f32 {
    let cell = p.floor();
    const X: u32 = 1597334677;
    const Y: u32 = 3812015801;
    let h = (cell.x as i32 as u32)
        .wrapping_mul(X)
        .wrapping_add((cell.y as i32 as u32).wrapping_mul(Y));
    let [v00, v10, v01, v11] = hash_x4([
        h,
        h.wrapping_add(X),
        h.wrapping_add(Y),
        h.wrapping_add(X.wrapping_add(Y)),
    ]);
    let f = p - cell;
    let f = f * f * (Vec2::splat(3.) - 2. * f);
    let a = v00 + (v10 - v00) * f.x;
    let b = v01 + (v11 - v01) * f.x;
    a + (b - a) * f.y
}

#[inline]
pub fn bank(mut p: Vec2, octaves: u32) -> f32 {
    let mut density = 0.5;
    let mut amplitude = 0.49;
    for _ in 0..octaves {
        density += amplitude * (noise(p) - 0.5);
        p = Vec2::new(1.64 * p.x - 1.23 * p.y, 1.23 * p.x + 1.64 * p.y);
        amplitude *= 0.57;
    }
    density
}

/// Scene-linear sky before fog transport. `ray` is a unit world direction;
/// `deck` comes from [`crate::lighting::SunsetClouds::parameters`].
pub fn sky(sun: SunLight, ray: Vec3, radius: f32, deck: [f32; 4]) -> Vec3 {
    let solar = sun_disk_radiance(&sun, ray, radius);
    let y = ray.y.max(0.);
    let separation = ray.distance(sun.direction);
    let glow = (-5. * separation).exp();
    let mut sky = Vec3::new(3.4, 0.29, 0.009)
        .lerp(Vec3::new(1.25, 0.104, 0.064), smoothstep(0., 0.16, y))
        .lerp(Vec3::new(0.126, 0.15, 0.49), smoothstep(0.1, 0.49, y))
        .lerp(Vec3::new(0.044, 0.066, 0.24), smoothstep(0.55, 1., y));
    sky +=
        glow * Vec3::new(2.6, 0.38, 0.018) + (-29. * separation).exp() * Vec3::new(14., 5., 0.055);
    if y <= 0.008 || deck[2] <= 0. {
        return sky + solar;
    }
    let p = ray.xz() * (2.05 / (y + 0.14)) + Vec2::new(deck[0], deck[1]);
    let bias = 0.75 * (deck[2] - 0.5);
    let density = bank(p, 7) + bias;
    let alpha = smoothstep(0.43, 0.565, density) * smoothstep(0.008, 0.139, y);
    if alpha <= 0. {
        return sky + solar;
    }
    let shadow = bank(p + sun.direction.xz() * 0.18, 5) + bias;
    let light = smoothstep(-0.1, 0.24, density - shadow + 0.33 * (0.54 - density));
    let heat = 1. - smoothstep(0.1, 0.51, y);
    let shade = Vec3::new(0.064, 0.056, 0.155).lerp(Vec3::new(0.33, 0.04, 0.057), heat);
    let ember = Vec3::new(0.58, 0.16, 0.27).lerp(Vec3::new(2.3, 0.22, 0.036), heat);
    let mut cloud = shade.lerp(ember, light * (0.55 + glow));
    let rim = (1. - smoothstep(0.46, 0.585, density)) * smoothstep(0., 0.7, light);
    cloud += Vec3::new(3.6, 0.94, 0.18) * rim * (0.1 + heat + glow);
    sky.lerp(cloud, alpha) + solar * (-15. * alpha).exp()
}
