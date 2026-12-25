//! Stage 3 — Orthogonal direct/indirect radiance split and HDR ACES tonemapping.

use glam::Vec3;

/// Distance-controlled scene-color filtering. Distances are axial, in world units.
/// Level 0 is sharp, 1 is half resolution and 2 is quarter resolution.
#[cfg(feature = "mip-blur")]
#[derive(Clone, Copy, Debug)]
pub struct MipBlur {
    pub start: f32,
    pub end: f32,
    pub max_lod: f32,
}

#[cfg(feature = "mip-blur")]
impl MipBlur {
    /// Zero slope selects the unfiltered path, including degenerate ranges.
    pub fn parameters(self) -> [f32; 4] {
        let start = self.start.max(0.);
        let span = self.end - start;
        let lod = self.max_lod.clamp(0., 2.);
        if self.start.is_finite()
            && self.max_lod.is_finite()
            && span > 0.0001
            && span.is_finite()
            && lod > 0.
        {
            [start, span.recip(), lod, 0.]
        } else {
            [0.; 4]
        }
    }
}

/// Scheduling policy for HDR blur-mip pyramid generation (`mip-blur` feature).
#[cfg(feature = "mip-blur")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HdrBlurMips {
    /// Disable blur-mip pyramid allocation.
    Off,
    /// Automatically build blur mips immediately after the opaque visibility resolve.
    #[default]
    AfterOpaque,
    /// Defer blur-mip generation until after custom `effects` passes (skipped if
    /// `encode_hdr_blur_mips` was already called manually inside `effects`).
    AfterEffects,
    /// Allocate the 5-level HDR pyramid, but build mips only when the caller explicitly
    /// invokes `encode_hdr_blur_mips`.
    Manual,
}

#[derive(Clone, Copy, Debug)]
pub struct HdrConfig {
    pub enabled: bool,
    pub exposure: f32,
    /// Filter high-contrast subpixel silhouettes after ACES. Lit view only.
    pub edge_aa: bool,
    /// Distance-controlled blur in built-in resolve, or triggers shared HDR mip-blur
    /// pyramid generation in `linear_output` mode (`ScreenViews::hdr_pyramid_view`).
    #[cfg(feature = "mip-blur")]
    pub mip_blur: Option<MipBlur>,
    /// Generate a reusable multi-level HDR blur-mip pyramid (`1/2, 1/4[, 1/8, 1/16]`)
    /// directly on `screen.hdr_texture` in `linear_output` mode for rough transmission,
    /// SSR, defocus/bokeh effects, and post-processing.
    #[cfg(feature = "mip-blur")]
    pub hdr_blur_mips: bool,
    /// When `true`, defer HDR blur-mip generation until after custom `effects` passes
    /// (unless `mip_blur` distance fog or active optics requires opaque mips beforehand),
    /// so custom linear-HDR effects appear in `ScreenViews::hdr_pyramid_view`.
    #[cfg(feature = "mip-blur")]
    pub hdr_blur_mips_after_effects: bool,
    /// Explicit blur-mip scheduling override (`None` respects `hdr_blur_mips` /
    /// `hdr_blur_mips_after_effects` for backward compatibility).
    #[cfg(feature = "mip-blur")]
    pub blur_mips: Option<HdrBlurMips>,
    /// Opt into exposing untonemapped scene-linear HDR in `screen.hdr_view`
    /// for an external post-processing chain. Overrides `edge_aa`.
    pub linear_output: bool,
    /// Draw the prepass of solid surfaces with a shader that cannot discard. It makes the same
    /// picture, sooner on a tile-based GPU; `false` draws everything with the one for cutouts.
    pub split_prepass: bool,
}

impl Default for HdrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            exposure: 1.0,
            edge_aa: false,
            #[cfg(feature = "mip-blur")]
            mip_blur: None,
            #[cfg(feature = "mip-blur")]
            hdr_blur_mips: false,
            #[cfg(feature = "mip-blur")]
            hdr_blur_mips_after_effects: false,
            #[cfg(feature = "mip-blur")]
            blur_mips: None,
            linear_output: false,
            split_prepass: true,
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
