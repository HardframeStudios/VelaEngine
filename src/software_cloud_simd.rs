//! 4-wide SIMD cancellation-free ray-sphere tile intersections and WGSL-matched cloud PBR shading.

use crate::{cloud::Sphere, software::env_brdf_approx, view::Light};
use glam::Vec3;

/// Cloud PBR shading matching `src/shaders/cloud_common.glsl::shade_pbr` (GGX + Hammon Smith +
/// Karis split-sum env BRDF + ambient occlusion + rim glow + ACES filmic tonemapping),
/// multiplied by optional software shadow visibility on the direct term.
#[inline]
pub fn shade_cloud(
    s: &Sphere,
    n_world: Vec3,
    v_world: Vec3,
    light: Light,
    visibility: f32,
) -> Vec3 {
    crate::software::tonemap(shade_cloud_hdr(s, n_world, v_world, light, visibility))
}

/// Linear sphere radiance for rendering before fog and exposure.
#[inline]
pub fn shade_cloud_hdr(
    s: &Sphere,
    n_world: Vec3,
    v_world: Vec3,
    light: Light,
    visibility: f32,
) -> Vec3 {
    let mat = s.material();
    let base = mat.color;
    let rough = mat.roughness.clamp(0.08, 1.0);
    let emission = mat.emissive;
    let metal = mat.metalness.clamp(0.0, 1.0);

    let l = light.direction;
    let h = (v_world + l).normalize_or_zero();
    let nl = n_world.dot(l).max(0.0);
    let nv = n_world.dot(v_world).max(0.001);
    let nh = n_world.dot(h).max(0.0);
    let a = rough * rough;
    let cr = n_world.cross(h);
    let nh_a = nh * a;
    let k = (a / (cr.dot(cr) + nh_a * nh_a).max(1e-6)).min(453.5);
    let d_ggx = (k * k) * std::f32::consts::FRAC_1_PI;
    let smith = 0.5 / (2.0 * nl * nv * (1.0 - a) + (nl + nv) * a).max(1e-5);
    let f0 = Vec3::splat(0.04).lerp(base, metal);
    let vh = 1.0 - v_world.dot(h).clamp(0.0, 1.0);
    let vh2 = vh * vh;
    let f = f0 + (Vec3::ONE - f0) * (vh2 * vh2 * vh);
    let albedo = base * (1.0 - metal);
    let direct = (albedo * (Vec3::ONE - f) * std::f32::consts::FRAC_1_PI + f * (d_ggx * smith))
        * light.radiance
        * (nl * visibility);

    let refl = (-v_world).reflect(n_world);
    let hemi = light.ground.lerp(light.sky, n_world.y * 0.5 + 0.5);
    let env_spec = light.ground.lerp(light.sky, refl.y * 0.5 + 0.5);
    let env_brdf = env_brdf_approx(nv, rough);
    let rim_t = 1.0 - nv;
    let rim = rim_t * rim_t * rim_t;
    let ao = 0.55 + 0.45 * nv;
    let ambient = (hemi * albedo * (Vec3::ONE - f0)
        + env_spec * (f0 * env_brdf.x + Vec3::splat(env_brdf.y)))
        * ao;
    (emission + ambient + direct + (base * 0.20 + emission * 0.45) * rim).max(Vec3::ZERO)
}

/// 4-wide SIMD cancellation-free Hearn–Baker perspective ray-sphere discriminant test:
/// `b = dot(c, d)`, `o_perp = c - b * d`, `disc = r2 - dot(o_perp, o_perp)`.
/// Returns `(b4, disc4, hit_mask)` where bit `lane` is set iff `disc4[lane] >= 0.0`.
#[inline]
pub fn ray_sphere_perspective_x4(
    rx: &[f32; 4],
    ry: &[f32; 4],
    rz: &[f32; 4],
    c_view: Vec3,
    r2: f32,
) -> ([f32; 4], [f32; 4], u8) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; inputs/outputs are 4-element `f32` arrays.
        unsafe {
            let dx = vld1q_f32(rx.as_ptr());
            let dy = vld1q_f32(ry.as_ptr());
            let dz = vld1q_f32(rz.as_ptr());
            let cx = vdupq_n_f32(c_view.x);
            let cy = vdupq_n_f32(c_view.y);
            let cz = vdupq_n_f32(c_view.z);
            let b = vfmaq_f32(vfmaq_f32(vmulq_f32(cx, dx), cy, dy), cz, dz);
            let ox = vfmsq_f32(cx, b, dx);
            let oy = vfmsq_f32(cy, b, dy);
            let oz = vfmsq_f32(cz, b, dz);
            let o2 = vfmaq_f32(vfmaq_f32(vmulq_f32(ox, ox), oy, oy), oz, oz);
            let disc = vsubq_f32(vdupq_n_f32(r2), o2);
            let cmp = vcgeq_f32(disc, vdupq_n_f32(0.0));
            let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let mask = vaddvq_u32(vandq_u32(cmp, bits)) as u8;
            let (mut b4, mut d4) = ([0.0f32; 4], [0.0f32; 4]);
            vst1q_f32(b4.as_mut_ptr(), b);
            vst1q_f32(d4.as_mut_ptr(), disc);
            (b4, d4, mask)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; unaligned load/store on 4-element `f32` arrays.
        unsafe {
            let dx = _mm_loadu_ps(rx.as_ptr());
            let dy = _mm_loadu_ps(ry.as_ptr());
            let dz = _mm_loadu_ps(rz.as_ptr());
            let cx = _mm_set1_ps(c_view.x);
            let cy = _mm_set1_ps(c_view.y);
            let cz = _mm_set1_ps(c_view.z);
            let b = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(cx, dx), _mm_mul_ps(cy, dy)),
                _mm_mul_ps(cz, dz),
            );
            let ox = _mm_sub_ps(cx, _mm_mul_ps(b, dx));
            let oy = _mm_sub_ps(cy, _mm_mul_ps(b, dy));
            let oz = _mm_sub_ps(cz, _mm_mul_ps(b, dz));
            let o2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(ox, ox), _mm_mul_ps(oy, oy)),
                _mm_mul_ps(oz, oz),
            );
            let disc = _mm_sub_ps(_mm_set1_ps(r2), o2);
            let mask = _mm_movemask_ps(_mm_cmpge_ps(disc, _mm_setzero_ps())) as u8;
            let (mut b4, mut d4) = ([0.0f32; 4], [0.0f32; 4]);
            _mm_storeu_ps(b4.as_mut_ptr(), b);
            _mm_storeu_ps(d4.as_mut_ptr(), disc);
            (b4, d4, mask)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        // SAFETY: `simd128` target feature is enabled; 4-element arrays are 16 bytes.
        unsafe {
            let dx = v128_load(rx.as_ptr().cast());
            let dy = v128_load(ry.as_ptr().cast());
            let dz = v128_load(rz.as_ptr().cast());
            let cx = f32x4_splat(c_view.x);
            let cy = f32x4_splat(c_view.y);
            let cz = f32x4_splat(c_view.z);
            let b = f32x4_add(
                f32x4_add(f32x4_mul(cx, dx), f32x4_mul(cy, dy)),
                f32x4_mul(cz, dz),
            );
            let ox = f32x4_sub(cx, f32x4_mul(b, dx));
            let oy = f32x4_sub(cy, f32x4_mul(b, dy));
            let oz = f32x4_sub(cz, f32x4_mul(b, dz));
            let o2 = f32x4_add(
                f32x4_add(f32x4_mul(ox, ox), f32x4_mul(oy, oy)),
                f32x4_mul(oz, oz),
            );
            let disc = f32x4_sub(f32x4_splat(r2), o2);
            let mask = i32x4_bitmask(f32x4_ge(disc, f32x4_splat(0.0))) as u8;
            let (mut b4, mut d4) = ([0.0f32; 4], [0.0f32; 4]);
            v128_store(b4.as_mut_ptr().cast(), b);
            v128_store(d4.as_mut_ptr().cast(), disc);
            (b4, d4, mask)
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let (mut b4, mut d4) = ([0.0f32; 4], [0.0f32; 4]);
        let mut mask = 0u8;
        for i in 0..4 {
            let b = c_view.x * rx[i] + c_view.y * ry[i] + c_view.z * rz[i];
            let ox = c_view.x - b * rx[i];
            let oy = c_view.y - b * ry[i];
            let oz = c_view.z - b * rz[i];
            let disc = r2 - (ox * ox + oy * oy + oz * oz);
            b4[i] = b;
            d4[i] = disc;
            if disc >= 0.0 {
                mask |= 1u8 << i;
            }
        }
        (b4, d4, mask)
    }
}

/// 4-wide SIMD orthographic ray-sphere discriminant test: `disc = r2 - ((ox - cx)^2 + (oy - cy)^2)`.
#[inline]
pub fn ray_sphere_ortho_x4(rx: &[f32; 4], ry: &[f32; 4], c_view: Vec3, r2: f32) -> ([f32; 4], u8) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; inputs/outputs are 4-element `f32` arrays.
        unsafe {
            let dx = vsubq_f32(vld1q_f32(rx.as_ptr()), vdupq_n_f32(c_view.x));
            let dy = vsubq_f32(vld1q_f32(ry.as_ptr()), vdupq_n_f32(c_view.y));
            let d2 = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
            let disc = vsubq_f32(vdupq_n_f32(r2), d2);
            let cmp = vcgeq_f32(disc, vdupq_n_f32(0.0));
            let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let mask = vaddvq_u32(vandq_u32(cmp, bits)) as u8;
            let mut d4 = [0.0f32; 4];
            vst1q_f32(d4.as_mut_ptr(), disc);
            (d4, mask)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; unaligned load/store on 4-element `f32` arrays.
        unsafe {
            let dx = _mm_sub_ps(_mm_loadu_ps(rx.as_ptr()), _mm_set1_ps(c_view.x));
            let dy = _mm_sub_ps(_mm_loadu_ps(ry.as_ptr()), _mm_set1_ps(c_view.y));
            let d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
            let disc = _mm_sub_ps(_mm_set1_ps(r2), d2);
            let mask = _mm_movemask_ps(_mm_cmpge_ps(disc, _mm_setzero_ps())) as u8;
            let mut d4 = [0.0f32; 4];
            _mm_storeu_ps(d4.as_mut_ptr(), disc);
            (d4, mask)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        // SAFETY: `simd128` target feature is enabled; 4-element arrays are 16 bytes.
        unsafe {
            let dx = f32x4_sub(v128_load(rx.as_ptr().cast()), f32x4_splat(c_view.x));
            let dy = f32x4_sub(v128_load(ry.as_ptr().cast()), f32x4_splat(c_view.y));
            let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
            let disc = f32x4_sub(f32x4_splat(r2), d2);
            let mask = i32x4_bitmask(f32x4_ge(disc, f32x4_splat(0.0))) as u8;
            let mut d4 = [0.0f32; 4];
            v128_store(d4.as_mut_ptr().cast(), disc);
            (d4, mask)
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut d4 = [0.0f32; 4];
        let mut mask = 0u8;
        for i in 0..4 {
            let dx = rx[i] - c_view.x;
            let dy = ry[i] - c_view.y;
            let disc = r2 - (dx * dx + dy * dy);
            d4[i] = disc;
            if disc >= 0.0 {
                mask |= 1u8 << i;
            }
        }
        (d4, mask)
    }
}
