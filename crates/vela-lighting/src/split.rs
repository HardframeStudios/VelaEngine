//! Stage 3 — Orthogonal direct/indirect radiance split and HDR ACES tonemapping.

use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct HdrConfig {
    pub enabled: bool,
    pub exposure: f32,
    /// Filter high-contrast subpixel silhouettes after ACES. Lit view only.
    pub edge_aa: bool,
    /// Opt into exposing untonemapped scene-linear HDR in `screen.hdr_view`
    /// for an external post-processing chain. Overrides `edge_aa`.
    pub linear_output: bool,
}

impl Default for HdrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            exposure: 1.0,
            edge_aa: false,
            linear_output: false,
        }
    }
}

/// Orthogonal lighting accumulation keeping direct sun, direct local lights,
/// and indirect ambient cleanly separable.
#[derive(Clone, Copy, Debug, Default)]
pub struct RadiantSplit {
    pub sun_diffuse: Vec3,
    pub sun_specular: Vec3,
    pub local_diffuse: Vec3,
    pub local_specular: Vec3,
    pub indirect_diffuse: Vec3,
    pub indirect_specular: Vec3,
    pub emission: Vec3,
}

impl RadiantSplit {
    /// Total direct radiance with sun shadow/contact occlusion applied only to sun terms.
    #[inline]
    pub fn direct(&self, sun_visibility: f32) -> Vec3 {
        let vis = sun_visibility.clamp(0.0, 1.0);
        (self.sun_diffuse + self.sun_specular) * vis + self.local_diffuse + self.local_specular
    }

    /// Total indirect radiance with GTAO diffuse and roughness-aware specular occlusion.
    #[inline]
    pub fn indirect(&self, diffuse_ao: Vec3, specular_ao: f32) -> Vec3 {
        self.indirect_diffuse * diffuse_ao + self.indirect_specular * specular_ao.clamp(0.0, 1.0)
    }

    /// Final linear HDR radiance combining emission, occluded indirect, and shadowed direct.
    #[inline]
    pub fn compose(&self, sun_visibility: f32, diffuse_ao: Vec3, specular_ao: f32) -> Vec3 {
        self.emission + self.indirect(diffuse_ao, specular_ao) + self.direct(sun_visibility)
    }
}

/// Roughness-aware specular occlusion preserving grazing-angle reflections on smooth metals.
#[inline]
pub fn compute_specular_occlusion(nv: f32, ao: f32, roughness: f32) -> f32 {
    let nv = nv.clamp(0.0, 1.0);
    let ao = ao.clamp(0.0, 1.0);
    let r = roughness.clamp(0.04, 1.0);
    ((nv + ao).powf((-16.0 * r - 1.0).exp2()) - 1.0 + ao).clamp(0.0, 1.0)
}

/// Multi-bounce ambient occlusion approximation retaining surface albedo bounce in crevices.
#[inline]
pub fn ao_multibounce(visibility: f32, albedo: Vec3) -> Vec3 {
    let v = visibility.clamp(0.0, 1.0);
    let a = albedo * 2.0404 - Vec3::splat(0.3324);
    let b = albedo * -4.7951 + Vec3::splat(0.6417);
    let c = albedo * 2.7552 + Vec3::splat(0.6903);
    let poly = Vec3::splat(v) * ((Vec3::splat(v) * a + b) * Vec3::splat(v) + c);
    poly.max(Vec3::splat(v)).clamp(Vec3::ZERO, Vec3::ONE)
}

/// ACES filmic tonemap curve matching Vela's core renderer.
#[inline]
pub fn aces_tonemap(linear_hdr: Vec3, exposure: f32) -> Vec3 {
    let c = (linear_hdr * exposure.max(0.0)).max(Vec3::ZERO);
    (c * (c * 2.51 + Vec3::splat(0.03))) / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14))
}
