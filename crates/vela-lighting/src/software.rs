//! CPU reference evaluator for split direct/indirect shading, local lights,
//! and multi-cascade visibility. Used for deterministic tests and `--software` runs.

use crate::SunLight;
use glam::{Vec2, Vec3};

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

pub use vela_shader::ggx::{ggx_cdf, ggx_interval, specular_sky_weight};

/// Correlated Smith GGX directional albedo: `F0 * A + B`.
#[inline]
pub fn env_brdf_approx(nv: f32, rough: f32) -> Vec2 {
    Vec2::from(vela_shader::ggx::env_brdf_approx(nv, rough))
}

/// Solar radiance along a unit sky ray, before atmospheric attenuation.
/// `radius` is the visible angular radius in radians. A uniform disk of radiance
/// L delivers normal irradiance E = pi L sin²(radius). A symmetric smooth
/// edge in projected area preserves the same integral.
pub fn sun_disk_radiance(sun: &SunLight, ray: Vec3, radius: f32) -> Vec3 {
    if radius <= 0.0 {
        return Vec3::ZERO;
    }
    let sin2 = radius
        .clamp(1e-6, std::f32::consts::FRAC_PI_2)
        .sin()
        .powi(2);
    let c2 = (ray - sun.direction).length_squared();
    if c2 >= 2.0 {
        return Vec3::ZERO;
    }
    let projected = c2 * (1.0 - 0.25 * c2);
    let edge = (0.1 * sin2).min(1.0 - sin2).max(1e-15);
    let t = (0.5 + 0.5 * (sin2 - projected) / edge).clamp(0.0, 1.0);
    sun.radiance * (t * t * (3.0 - 2.0 * t) / (std::f32::consts::PI * sin2))
}

/// View-dependent GGX parameters shared across all lights at a surface.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceBrdf {
    pub n: Vec3,
    pub v: Vec3,
    pub nv: f32,
    pub rough: f32,
    pub f0: Vec3,
    pub diffuse: Vec3,
    pub specular: Vec3,
    pub gain: Vec3,
}

impl SurfaceBrdf {
    pub fn new(surface: &SurfacePoint) -> Self {
        let n = surface.normal;
        let v = surface.view_dir;
        let nv = n.dot(v).clamp(0.001, 1.0);
        let rough = surface.roughness.clamp(0.08, 1.0);
        let metal = surface.metallic.clamp(0.0, 1.0);
        let base = surface.base_color.clamp(Vec3::ZERO, Vec3::ONE);
        let f0 = Vec3::splat(0.04).lerp(base, metal);
        let ab = env_brdf_approx(nv, rough);
        // Turquin compensation: recover the missing energy for a perfect
        // conductor, then allocate only the remainder to Lambert diffuse.
        let gain = Vec3::ONE + f0 * ((ab.x + ab.y).recip() - 1.0);
        let specular = ((f0 * ab.x + Vec3::splat(ab.y)) * gain).min(Vec3::ONE);
        let diffuse = base * (1.0 - metal) * (Vec3::ONE - specular);
        Self {
            n,
            v,
            nv,
            rough,
            f0,
            diffuse,
            specular,
            gain,
        }
    }

    /// Direct BRDF times incident cosine, split as (diffuse, specular).
    #[inline]
    pub fn evaluate(&self, l: Vec3) -> (Vec3, Vec3) {
        let nl = self.n.dot(l).max(0.0);
        if nl <= 0.0 {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let h = (self.v + l).normalize_or_zero();
        let nv = self.nv;
        let nh = self.n.dot(h).clamp(0.0, 1.0);
        let a2 = self.rough.powi(4);
        // The denominator is >= rough^4. A floor on its square clips glossy lobes.
        let denom = (1.0 - nh * nh) + nh * nh * a2;
        let d = a2 / (std::f32::consts::PI * denom * denom);
        let smith = 0.5
            / (nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt());
        let vh = (1.0 - self.v.dot(h).clamp(0.0, 1.0)).powi(5);
        let f = self.f0.lerp(Vec3::ONE, vh);
        let diffuse = self.diffuse * (std::f32::consts::FRAC_1_PI * nl);
        let specular = f * self.gain * (d * smith * nl);
        (diffuse, specular)
    }
}

/// GGX microfacet BRDF diffuse & specular split for one incoming direction `l`.
#[inline]
pub fn eval_brdf_split(surface: &SurfacePoint, l: Vec3) -> (Vec3, Vec3) {
    SurfaceBrdf::new(surface).evaluate(l)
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
    let brdf = SurfaceBrdf::new(surface);
    let (sun_d, sun_s) = brdf.evaluate(l_sun);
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
            let (ld, ls) = brdf.evaluate(l);
            let rad = light.color * atten;
            split.local_diffuse += ld * rad;
            split.local_specular += ls * rad;
        }
    }

    let bn = bent_normal.try_normalize().unwrap_or(surface.normal);
    let r_dir = (-brdf.v).reflect(brdf.n);
    let sky_weight = specular_sky_weight(brdf.n.y, r_dir.y, brdf.rough);
    let hemi_diff = sun.ground.lerp(sun.sky, bn.y * 0.5 + 0.5);
    let hemi_spec = sun.ground.lerp(sun.sky, sky_weight);
    split.indirect_diffuse = hemi_diff * brdf.diffuse;
    split.indirect_specular = hemi_spec * brdf.specular;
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
