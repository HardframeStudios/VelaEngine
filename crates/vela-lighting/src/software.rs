//! CPU reference evaluator for split direct/indirect shading, local lights,
//! and multi-cascade visibility. Used for deterministic tests and `--software` runs.

#[cfg(feature = "hdr")]
use crate::SunLight;
use glam::{Vec2, Vec3, Vec4};

#[cfg(feature = "clustered-lights")]
use crate::cluster::{LocalLight, evaluate_local_attenuation};
#[cfg(feature = "hdr")]
use crate::split::{RadiantSplit, aces_tonemap, ao_multibounce, compute_specular_occlusion};

/// Surface shading inputs at one sample point.
#[derive(Clone, Copy, Debug)]
pub struct SurfacePoint {
    pub position: Vec3,
    pub normal: Vec3,
    pub view_dir: Vec3,
    pub base_color: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: Vec3,
}

/// GGX microfacet BRDF diffuse & specular split for one incoming direction `l`.
#[inline]
pub fn eval_brdf_split(surface: &SurfacePoint, l: Vec3) -> (Vec3, Vec3) {
    let n = surface.normal;
    let v = surface.view_dir;
    let nl = n.dot(l).max(0.0);
    if nl <= 0.0 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let h = (v + l).normalize_or_zero();
    let nv = n.dot(v).max(0.001);
    let nh = n.dot(h).max(0.0);
    let rough = surface.roughness.clamp(0.08, 1.0);
    let a2 = rough * rough * rough * rough;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (std::f32::consts::PI * denom * denom).max(1e-7);
    let smith = 0.5
        / (nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt())
            .max(1e-5);
    let f0 = Vec3::splat(0.04).lerp(surface.base_color, surface.metallic.clamp(0.0, 1.0));
    let vh = (1.0 - v.dot(h).clamp(0.0, 1.0)).powi(5);
    let f = f0.lerp(Vec3::ONE, vh);
    let albedo = surface.base_color * (1.0 - surface.metallic.clamp(0.0, 1.0));
    let diffuse = albedo * (Vec3::ONE - f) * std::f32::consts::FRAC_1_PI * nl;
    let specular = f * (d * smith * nl);
    (diffuse, specular)
}

/// Karis analytical GGX split-sum directional albedo fit (`F0 * ab.x + ab.y`).
#[inline]
pub fn env_brdf_approx(nv: f32, rough: f32) -> Vec2 {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = (r.x * r.x).min((-9.28 * nv).exp2()) * r.x + r.y;
    (Vec2::new(-1.04, 1.04) * a004 + Vec2::new(r.z, r.w)).clamp(Vec2::ZERO, Vec2::ONE)
}

/// Evaluate orthogonal direct/indirect split on CPU (matching `forward_lit.glsl`).
#[cfg(feature = "hdr")]
pub fn shade_surface_split(
    surface: &SurfacePoint,
    sun: &SunLight,
    bent_normal: Vec3,
    #[cfg(feature = "clustered-lights")] local_lights: &[(Vec3, Vec3, LocalLight)],
) -> RadiantSplit {
    let l_sun = sun.direction.normalize_or_zero();
    let (sun_d, sun_s) = eval_brdf_split(surface, l_sun);
    let mut split = RadiantSplit {
        sun_diffuse: sun_d * sun.radiance,
        sun_specular: sun_s * sun.radiance,
        emission: surface.emission,
        ..Default::default()
    };

    #[cfg(feature = "clustered-lights")]
    for &(pos, dir, ref light) in local_lights {
        let (l, atten) = evaluate_local_attenuation(light, pos, dir, surface.position);
        if atten > 0.0 {
            let (ld, ls) = eval_brdf_split(surface, l);
            let rad = light.color * atten;
            split.local_diffuse += ld * rad;
            split.local_specular += ls * rad;
        }
    }

    let bn = bent_normal.try_normalize().unwrap_or(surface.normal);
    let rough = surface.roughness.clamp(0.08, 1.0);
    let nv = surface.normal.dot(surface.view_dir).max(0.001);
    let ab = env_brdf_approx(nv, rough);
    let f0 = Vec3::splat(0.04).lerp(surface.base_color, surface.metallic.clamp(0.0, 1.0));
    let f_env = (f0 * ab.x + Vec3::splat(ab.y)).clamp(Vec3::ZERO, Vec3::ONE);
    let albedo = surface.base_color * (1.0 - surface.metallic.clamp(0.0, 1.0));
    let r_dir = (-surface.view_dir).reflect(bn);
    let hemi_diff = sun.ground.lerp(sun.sky, bn.y * 0.5 + 0.5);
    let hemi_spec = sun.ground.lerp(sun.sky, r_dir.y * 0.5 + 0.5);
    split.indirect_diffuse = hemi_diff * albedo * (Vec3::ONE - f_env);
    split.indirect_specular = hemi_spec * f_env;
    split
}

/// Compose split radiance with sun shadow/contact occlusion, GTAO, and exposure tonemap.
#[cfg(feature = "hdr")]
pub fn compose_surface_ldr(
    surface: &SurfacePoint,
    split: &RadiantSplit,
    sun_visibility: f32,
    gtao: f32,
    exposure: f32,
) -> Vec3 {
    let albedo = surface.base_color * (1.0 - surface.metallic.clamp(0.0, 1.0));
    let nv = surface.normal.dot(surface.view_dir).max(0.001);
    let diff_ao = ao_multibounce(gtao, albedo);
    let spec_ao = compute_specular_occlusion(nv, gtao, surface.roughness);
    let hdr = split.compose(sun_visibility, diff_ao, spec_ao);
    aces_tonemap(hdr, exposure)
}

/// Evaluate analytic dual-layer height fog + Mie phase + sky dissolve along a single ray on CPU,
/// returning `(inscatter_rgb, transmittance)`.
#[cfg(feature = "hdr")]
pub fn evaluate_volumetric_ray(
    fog: &crate::volumetric::FogSettings,
    sun: &SunLight,
    eye: Vec3,
    ray_dir: Vec3,
    ray_dist: f32,
    exclude_distance: f32,
) -> (Vec3, f32) {
    let ctx = crate::simd_fog::SimdHeightFogCtx::new(
        *fog,
        eye.y,
        sun.direction,
        sun.radiance,
        sun.sky,
        exclude_distance,
    );
    let dx = [ray_dir.x];
    let dy = [ray_dir.y];
    let dz = [ray_dir.z];
    let dist = [ray_dist];
    let pkt = crate::simd_fog::SimdRayPacket {
        dir_x: &dx,
        dir_y: &dy,
        dir_z: &dz,
        dist: &dist,
    };
    let mut out_l = [[0.0f32; 3]; 1];
    let mut out_t = [1.0f32; 1];
    crate::simd_fog::eval_height_fog_batch_scalar(&ctx, &pkt, &mut out_l, &mut out_t);
    (Vec3::from(out_l[0]), out_t[0])
}

/// Compose split radiance with sun shadow/contact occlusion, GTAO, analytic volumetric fog, and ACES tonemap.
#[cfg(feature = "hdr")]
pub fn compose_surface_volumetric_ldr(
    surface: &SurfacePoint,
    split: &RadiantSplit,
    sun_visibility: f32,
    gtao: f32,
    exposure: f32,
    fog_inscatter: Vec3,
    fog_transmittance: f32,
) -> Vec3 {
    let albedo = surface.base_color * (1.0 - surface.metallic.clamp(0.0, 1.0));
    let nv = surface.normal.dot(surface.view_dir).max(0.001);
    let diff_ao = ao_multibounce(gtao, albedo);
    let spec_ao = compute_specular_occlusion(nv, gtao, surface.roughness);
    let hdr = split.compose(sun_visibility, diff_ao, spec_ao) * fog_transmittance + fog_inscatter;
    aces_tonemap(hdr, exposure)
}
