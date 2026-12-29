//! Physically based volumetric & fog configuration, analytical integrals,
//! Jendersie & d'Eon (SIGGRAPH 2023) Mie (`HG + Draine`) phase parameterization,
//! spatial weather modifiers, and Local Fog Volume definitions.

use crate::fog_bounds::{MAX_FOG_LIGHT, up_to};
use glam::{Affine3A, Vec3, Vec4};
use std::f32::consts::{FRAC_1_PI, PI};

/// `-ln(0.02)` — Koschmieder's classical meteorological contrast threshold constant.
pub const KOSCHMIEDER_CONST: f32 = 3.912_023;
/// `1 / (4 * pi)` — isotropic sphere normalization factor.
pub const INV_FOUR_PI: f32 = 0.25 * FRAC_1_PI;
/// `3 / (16 * pi)` — Rayleigh phase normalization factor.
pub const THREE_OVER_SIXTEEN_PI: f32 = 3.0 / (16.0 * PI);
/// `sqrt(pi) / 2` — Gaussian analytical optical-depth prefactor.
pub const SQRT_PI_OVER_2: f32 = 0.886_226_9;

/// Phase mode discriminant shared between CPU precomputation, SIMD kernels, and GLSL shaders.
pub const PHASE_ISOTROPIC: u32 = 0;
pub const PHASE_RAYLEIGH: u32 = 1;
pub const PHASE_SCHLICK: u32 = 2;
pub const PHASE_HG: u32 = 3;
pub const PHASE_CORNETTE_SHANKS: u32 = 4;
pub const PHASE_DUAL_LOBE_HG: u32 = 5;
pub const PHASE_JENDERSIE_DEON_MIE: u32 = 6;

/// Distance attenuation profile for analytic global fog.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FogFalloffCurve {
    /// Physical Beer-Lambert exponential transmittance `exp(-tau)`.
    #[default]
    Exponential = 0,
    /// Vela classic squared-optical-depth Gaussian transmittance `exp(-tau^2)`.
    Gaussian = 1,
    /// Linear transmittance ramp between `start_distance` and `cutoff_distance`.
    Linear = 2,
    /// Keep a residual silhouette at infinity without a hard opacity plateau.
    /// Surface chroma recedes faster than luminance, before the sky crossfade.
    #[cfg(feature = "aerial-perspective")]
    Aerial = 3,
}

/// Physically normalized participating-media scattering phase functions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhaseModel {
    /// Uniform `1 / (4 * pi)` scattering.
    Isotropic,
    /// Molecular Rayleigh scattering `(3 / (16 * pi)) * (1 + mu^2)`.
    Rayleigh,
    /// Blasi, Le Saec & Schlick fast rational approximation (`k = 1.55 g - 0.55 g^3`).
    Schlick { g: f32 },
    /// Henyey-Greenstein single-parameter forward/back anisotropy (`g in (-1, 1)`).
    HenyeyGreenstein { g: f32 },
    /// Cornette-Shanks physically motivated aerosol phase function.
    CornetteShanks { g: f32 },
    /// Dual-lobe HG combining forward silver-lining peak and backward haze lobe.
    DualLobeHg {
        g_forward: f32,
        g_backward: f32,
        weight_back: f32,
    },
    /// Jendersie & d'Eon (SIGGRAPH 2023) approximate Mie (`HG + Draine`) phase
    /// parameterized directly by liquid water droplet diameter `d in [1.5, 50.0]` micrometers.
    JendersieDeonMie { droplet_diameter_um: f32 },
}

impl Default for PhaseModel {
    fn default() -> Self {
        Self::JendersieDeonMie {
            droplet_diameter_um: 12.0,
        }
    }
}

/// CPU-precomputed phase parameters eliminating per-pixel `exp`/`ln`/`cos` calls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrecomputedPhase {
    pub mode: u32,
    /// Primary anisotropy parameter (`g_hg`, `k` for Schlick, or `g_forward`).
    pub g1: f32,
    /// Secondary anisotropy parameter (`g_d` for Draine, or `-g_backward` for Dual-Lobe).
    pub g2: f32,
    /// Draine shape parameter `alpha`.
    pub alpha: f32,
    /// Secondary lobe blend weight (`w_d` for HG+Draine, `weight_back` for Dual-Lobe).
    pub weight: f32,
    /// Exact sphere normalization inverse `1 / (1 + alpha * (1 + 2 * g_d^2) / 3)`.
    pub norm_draine: f32,
}

impl PrecomputedPhase {
    /// Precompute shader- and SIMD-ready phase constants once per frame on CPU.
    pub fn from_model(model: PhaseModel) -> Self {
        match model {
            PhaseModel::Isotropic => Self {
                mode: PHASE_ISOTROPIC,
                ..Self::default()
            },
            PhaseModel::Rayleigh => Self {
                mode: PHASE_RAYLEIGH,
                ..Self::default()
            },
            PhaseModel::Schlick { g } => {
                let gc = g.clamp(-0.98, 0.98);
                let k = (1.55 * gc - 0.55 * gc * gc * gc).clamp(-0.995, 0.995);
                Self {
                    mode: PHASE_SCHLICK,
                    g1: k,
                    ..Self::default()
                }
            }
            PhaseModel::HenyeyGreenstein { g } => Self {
                mode: PHASE_HG,
                g1: g.clamp(-0.98, 0.98),
                ..Self::default()
            },
            PhaseModel::CornetteShanks { g } => {
                let gc = g.clamp(-0.98, 0.98);
                let norm = 3.0 * (1.0 - gc * gc) / (8.0 * PI * (2.0 + gc * gc));
                Self {
                    mode: PHASE_CORNETTE_SHANKS,
                    g1: gc,
                    norm_draine: norm,
                    ..Self::default()
                }
            }
            PhaseModel::DualLobeHg {
                g_forward,
                g_backward,
                weight_back,
            } => Self {
                mode: PHASE_DUAL_LOBE_HG,
                g1: g_forward.clamp(-0.98, 0.98),
                g2: (-g_backward.abs()).clamp(-0.98, 0.0),
                weight: weight_back.clamp(0.0, 1.0),
                ..Self::default()
            },
            PhaseModel::JendersieDeonMie {
                droplet_diameter_um,
            } => Self::jendersie_deon_mie(droplet_diameter_um),
        }
    }

    /// Jendersie & d'Eon (SIGGRAPH 2023) `HG + Draine` parameterization for droplet diameter `d` (um).
    pub fn jendersie_deon_mie(droplet_diameter_um: f32) -> Self {
        let d = droplet_diameter_um.clamp(1.5, 50.0);
        let (g_hg, g_d, alpha, w_d) = if d >= 5.0 {
            let g_hg = (-0.099_056_7 / (d - 1.671_54)).exp();
            let g_d = (-2.206_79 / (d + 3.910_29) - 0.428_934).exp();
            let alpha = (3.624_89 - 8.292_88 / (d + 5.528_25)).exp();
            let w_d = (-0.599_085 / (d - 0.641_583) - 0.665_888).exp();
            (g_hg, g_d, alpha, w_d)
        } else {
            let ln_d = d.ln();
            let ln_ln_d = ln_d.max(1e-4).ln();
            let g_hg = 0.060_493_1 * ln_ln_d + 0.940_256;
            let raw_denom = -2.0 * ln_d + ln_d.tan() + 1.275_51;
            let safe_denom = if raw_denom.abs() < 1e-4 {
                if raw_denom < 0.0 { -1e-4 } else { 1e-4 }
            } else {
                raw_denom
            };
            let g_d = 0.500_411 - 0.081_287 / safe_denom;
            let alpha = (7.303_54 * ln_d + 6.316_75).max(0.0);
            let w_d = 0.026_914 * (ln_d - (5.689_47 * (ln_ln_d - 0.029_214_9)).cos()) + 0.376_475;
            (g_hg, g_d, alpha, w_d)
        };
        let g1 = g_hg.clamp(-0.99, 0.99);
        let g2 = g_d.clamp(-0.99, 0.99);
        let alpha = alpha.max(0.0);
        let weight = w_d.clamp(0.0, 1.0);
        let norm_draine = 1.0 / (1.0 + alpha * (1.0 + 2.0 * g2 * g2) / 3.0);
        Self {
            mode: PHASE_JENDERSIE_DEON_MIE,
            g1,
            g2,
            alpha,
            weight,
            norm_draine,
        }
    }

    /// Recompute the g-dependent normalizations after narrowing the anisotropy for an octave.
    pub fn scaled_eccentricity(mut self, scale: f32) -> Self {
        self.g1 *= scale;
        self.g2 *= scale;
        if self.mode == PHASE_CORNETTE_SHANKS {
            let g2 = self.g1 * self.g1;
            self.norm_draine = 3.0 * (1.0 - g2) / (8.0 * PI * (2.0 + g2));
        } else if self.mode == PHASE_JENDERSIE_DEON_MIE {
            self.norm_draine = (1.0 + self.alpha * (1.0 + 2.0 * self.g2 * self.g2) / 3.0).recip();
        }
        self
    }

    /// Scalar evaluation of the normalized phase function for `cos_theta = dot(view_dir, sun_dir)`.
    #[inline]
    pub fn evaluate_scalar(&self, cos_theta: f32) -> f32 {
        let mu = cos_theta.clamp(-1.0, 1.0);
        match self.mode {
            PHASE_ISOTROPIC => INV_FOUR_PI,
            PHASE_RAYLEIGH => THREE_OVER_SIXTEEN_PI * (1.0 + mu * mu),
            PHASE_SCHLICK => {
                let d = (1.0 - self.g1 * mu).max(1e-4);
                INV_FOUR_PI * (1.0 - self.g1 * self.g1) / (d * d)
            }
            PHASE_HG => hg_phase_scalar(mu, self.g1),
            PHASE_CORNETTE_SHANKS => {
                let d = (1.0 + self.g1 * self.g1 - 2.0 * self.g1 * mu).max(1e-4);
                let inv_sqrt = 1.0 / d.sqrt();
                self.norm_draine * (1.0 + mu * mu) * (inv_sqrt * inv_sqrt * inv_sqrt)
            }
            PHASE_DUAL_LOBE_HG => {
                let p_f = hg_phase_scalar(mu, self.g1);
                let p_b = hg_phase_scalar(mu, self.g2);
                p_f * (1.0 - self.weight) + p_b * self.weight
            }
            _ => {
                let p_hg = hg_phase_scalar(mu, self.g1);
                let p_d =
                    hg_phase_scalar(mu, self.g2) * (1.0 + self.alpha * mu * mu) * self.norm_draine;
                p_hg * (1.0 - self.weight) + p_d * self.weight
            }
        }
    }
}

/// Scalar Henyey-Greenstein phase function (`mu = +1` forward scatter for `g > 0`).
#[inline]
pub fn hg_phase_scalar(mu: f32, g: f32) -> f32 {
    let d = (1.0 + g * g - 2.0 * g * mu).max(1e-4);
    let r = 1.0 / d.sqrt();
    INV_FOUR_PI * (1.0 - g * g) * (r * r * r)
}

/// Entire function `phi1(-u) = (1 - exp(-u)) / u` with removable-singularity degree-3
/// Maclaurin Horner polynomial for `|u| < 1e-2` (error < 8.4e-11, zero `0/0` NaNs).
#[inline]
pub fn phi1_neg_scalar(u: f32) -> f32 {
    if u.abs() < 1e-2 {
        1.0 + u * (-0.5 + u * (1.0 / 6.0 - u * (1.0 / 24.0)))
    } else {
        (1.0 - (-u).clamp(-85.0, 40.0).exp()) / u
    }
}

/// Abramowitz & Stegun 7.1.26 error function `erf(x)` (max abs error <= 1.5e-7).
#[inline]
pub fn erf_scalar(x: f32) -> f32 {
    let ax = x.abs().min(4.0);
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let y = 1.0 - poly * (-ax * ax).exp();
    if x < 0.0 { -y } else { y }
}

/// One stratified exponential height fog layer: `sigma(y) = density * exp(-falloff * (y - height))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightFogLayer {
    /// Base extinction coefficient at `height` (in inverse world units). Zero disables the layer.
    pub density: f32,
    /// Reference altitude `y_0` where `sigma(y_0) == density`. In `LightingPipeline` an altitude
    /// of the world: the fog stays in place when `Scene::rebase_origin` shifts the scene.
    pub height: f32,
    /// Exponential decay rate `b >= 0` (`1 / scale_height`). Zero yields homogeneous fog.
    pub falloff: f32,
    /// Single-scattering albedo tint of this layer.
    pub albedo: Vec3,
}

impl Default for HeightFogLayer {
    fn default() -> Self {
        Self {
            density: 0.0,
            height: 0.0,
            falloff: 0.08,
            albedo: Vec3::ONE,
        }
    }
}

/// Directional sunset sky. Offset is in cloud cells, independent of the camera.
/// Advance it with simulation time, not frame number, to freeze or replay wind.
#[cfg(feature = "sunset-clouds")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunsetClouds {
    pub offset: glam::Vec2,
    /// Fractional cover, 0 for a cloudless sunset.
    pub coverage: f32,
}

#[cfg(feature = "sunset-clouds")]
impl SunsetClouds {
    /// The last lane selects this sky model without changing the solar radius.
    pub fn parameters(self) -> [f32; 4] {
        // Bound the highest octave before conversion to signed lattice cells.
        if self.offset.abs().max_element() <= 65536.0
            && self.offset.is_finite()
            && self.coverage.is_finite()
        {
            [
                self.offset.x,
                self.offset.y,
                self.coverage.clamp(0., 1.),
                1.,
            ]
        } else {
            [0.; 4]
        }
    }
}

/// Composable analytic global fog configuration (Impl 1 & Impl 2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogSettings {
    pub curve: FogFalloffCurve,
    pub layers: [HeightFogLayer; 2],
    /// Ambient in-scattering fog color (linear RGB).
    pub inscatter_color: Vec3,
    pub start_distance: f32,
    /// Distance beyond which surface fog is disabled (`0.0` or `+inf` means unlimited).
    pub cutoff_distance: f32,
    /// Upper clamp on fog opacity `1 - T` in `[0, 1]`.
    /// For aerial perspective this scales `1 - exp(-tau)` instead of clipping it.
    pub max_opacity: f32,
    /// iX-Ray quadratic horizon sky-dissolve factor `0..=1`.
    pub sky_dissolve: f32,
    /// How far a sky ray runs through the fog; `f32::INFINITY` for no limit.
    pub sky_max_distance: f32,
    /// Fade distant geometry into the same atmosphere as sky rays by `sky_max_distance`.
    /// Zero disables the fade. Distances are measured along the camera ray.
    pub sky_fade_start: f32,
    /// Apparent solar radius in radians for the HDR sky and shaft penumbra.
    /// Zero keeps the plain background and point-sampled shadow rays.
    pub sun_angular_radius: f32,
    #[cfg(feature = "sunset-clouds")]
    pub sunset: Option<SunsetClouds>,
    /// Directional sun in-scattering multiplier using `phase`.
    pub sun_inscatter_intensity: f32,
    /// Start distance for directional sun in-scattering cone.
    pub sun_inscatter_start: f32,
    pub phase: PhaseModel,
}

impl Default for FogSettings {
    fn default() -> Self {
        Self {
            curve: FogFalloffCurve::Exponential,
            layers: [HeightFogLayer::default(), HeightFogLayer::default()],
            inscatter_color: Vec3::new(0.42, 0.54, 0.72),
            start_distance: 0.0,
            cutoff_distance: 0.0,
            max_opacity: 1.0,
            sky_dissolve: 0.0,
            sky_max_distance: 600.0,
            sky_fade_start: 0.0,
            sun_angular_radius: 0.0,
            #[cfg(feature = "sunset-clouds")]
            sunset: None,
            sun_inscatter_intensity: 0.85,
            sun_inscatter_start: 4.0,
            phase: PhaseModel::default(),
        }
    }
}

impl FogSettings {
    /// Implementation 1 preset: Homogeneous Beer-Lambert fog calibrated by Koschmieder visibility `V` (m).
    pub fn from_koschmieder_visibility(visibility_meters: f32, color: Vec3) -> Self {
        let sigma = KOSCHMIEDER_CONST / visibility_meters.max(1.0);
        Self {
            curve: FogFalloffCurve::Exponential,
            layers: [
                HeightFogLayer {
                    density: sigma,
                    height: 0.0,
                    falloff: 0.0,
                    albedo: Vec3::ONE,
                },
                HeightFogLayer::default(),
            ],
            inscatter_color: color,
            sky_dissolve: 0.35,
            sun_inscatter_intensity: 0.5,
            phase: PhaseModel::Schlick { g: 0.65 },
            ..Self::default()
        }
    }

    /// Implementation 1b preset: iX-Ray 1.6 STCoP aerial haze with quadratic `Fog^2` sky dissolve.
    pub fn stalker_aerial_haze(near: f32, far: f32, color: Vec3) -> Self {
        let span = (far - near).max(1.0);
        Self {
            curve: FogFalloffCurve::Linear,
            layers: [
                HeightFogLayer {
                    density: 1.0 / span,
                    height: 0.0,
                    falloff: 0.0,
                    albedo: Vec3::ONE,
                },
                HeightFogLayer::default(),
            ],
            inscatter_color: color,
            start_distance: near.max(0.0),
            cutoff_distance: far.max(near + 1.0),
            max_opacity: 1.0,
            sky_dissolve: 1.0,
            sky_max_distance: far.max(near + 1.0),
            sun_inscatter_intensity: 0.6,
            sun_inscatter_start: near.max(0.0),
            phase: PhaseModel::Schlick { g: 0.55 },
            ..Self::default()
        }
    }

    /// Implementation 2 preset: Dual-layer valley mist + upper haze with SIGGRAPH 2023 Mie droplets.
    pub fn dual_layer_valley(
        valley_density: f32,
        valley_height: f32,
        valley_falloff: f32,
        droplet_diameter_um: f32,
    ) -> Self {
        Self {
            curve: FogFalloffCurve::Exponential,
            layers: [
                HeightFogLayer {
                    density: valley_density,
                    height: valley_height,
                    falloff: valley_falloff,
                    albedo: Vec3::new(0.88, 0.93, 1.0),
                },
                HeightFogLayer {
                    density: valley_density * 0.18,
                    height: valley_height + 24.0,
                    falloff: valley_falloff * 0.25,
                    albedo: Vec3::new(0.68, 0.78, 0.94),
                },
            ],
            inscatter_color: Vec3::new(0.36, 0.48, 0.66),
            start_distance: 1.0,
            max_opacity: 0.98,
            sky_dissolve: 0.25,
            sky_max_distance: 450.0,
            sun_inscatter_intensity: 1.35,
            sun_inscatter_start: 3.0,
            phase: PhaseModel::JendersieDeonMie {
                droplet_diameter_um,
            },
            ..Self::default()
        }
    }

    /// Precompute observer-height-clamped origin extinction `sigma_0 * exp(-b * (y_obs - h_0))`
    /// in `f64` for both layers.
    pub fn collapsed_origin_densities(&self, eye_y: f32) -> ([f32; 2], f32) {
        let mut max_obs_y = f32::INFINITY;
        for layer in &self.layers {
            if layer.density > 0.0 && layer.falloff > 0.0 {
                max_obs_y = max_obs_y.min(layer.height + 2048.0);
            }
        }
        let obs_y = if max_obs_y.is_finite() {
            eye_y.min(max_obs_y)
        } else {
            eye_y
        };
        let mut collapsed = [0.0f32; 2];
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.density > 0.0 {
                let exponent = (-f64::from(layer.falloff)
                    * (f64::from(obs_y) - f64::from(layer.height)))
                .clamp(-85.0, 40.0);
                collapsed[i] = (f64::from(layer.density) * exponent.exp()) as f32;
            }
        }
        (
            collapsed,
            if max_obs_y.is_finite() {
                max_obs_y
            } else {
                1e9
            },
        )
    }
}

/// Closed-form analytical shape for [`LocalFogVolume`] (zero raymarching).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LocalFogShape {
    /// Quadratic radial falloff inside a unit sphere with exponential height attenuation.
    #[default]
    SphereQuadratic = 0,
    /// Analytical 3D Gaussian sphere integrated via closed-form error function `erf`.
    SphereGaussian = 1,
    /// Oriented bounding box (`[-1, 1]^3` in local space) with exact slab exponential height.
    OrientedBox = 2,
}

/// Scene component representing a localized, zero-raymarch analytical fog volume (Impl 3).
/// Attach to any `vela::scene::Scene` object; node scale defines the volume radius / half-extents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFogVolume {
    pub shape: LocalFogShape,
    /// Peak radial extinction in inverse world units.
    pub radial_density: f32,
    /// Exponential axial height extinction at `height_offset`.
    pub height_density: f32,
    /// Axial exponential height falloff rate (`>= 0`).
    pub height_falloff: f32,
    /// Local-space Y offset for the axial height layer (`[-1, 1]`).
    pub height_offset: f32,
    pub albedo: Vec3,
    pub emissive: Vec3,
    pub phase_g: f32,
    pub start_distance: f32,
    pub priority: i16,
    /// When `true` and `STAGE_FROXEL_FOG` is active, density is also injected into 3D froxels.
    pub voxelize_into_froxels: bool,
}

impl Default for LocalFogVolume {
    fn default() -> Self {
        Self {
            shape: LocalFogShape::SphereQuadratic,
            radial_density: 0.08,
            height_density: 0.0,
            height_falloff: 1.5,
            height_offset: -0.25,
            albedo: Vec3::new(0.82, 0.88, 0.96),
            emissive: Vec3::ZERO,
            phase_g: 0.45,
            start_distance: 0.0,
            priority: 0,
            voxelize_into_froxels: true,
        }
    }
}

impl LocalFogVolume {
    pub fn sphere_quadratic(radial_density: f32, albedo: Vec3) -> Self {
        Self {
            shape: LocalFogShape::SphereQuadratic,
            radial_density,
            albedo,
            ..Self::default()
        }
    }

    pub fn sphere_gaussian(radial_density: f32, albedo: Vec3) -> Self {
        Self {
            shape: LocalFogShape::SphereGaussian,
            radial_density,
            albedo,
            ..Self::default()
        }
    }

    pub fn box_height(height_density: f32, height_falloff: f32, albedo: Vec3) -> Self {
        Self {
            shape: LocalFogShape::OrientedBox,
            radial_density: 0.0,
            height_density,
            height_falloff,
            height_offset: -1.0,
            albedo,
            ..Self::default()
        }
    }
}

/// 64-bit back-to-front sort key `[Priority:16 | InvDistBits:32 | Index:16]` (UE5 LFV style).
/// Ascending sort places lower priority and farther volumes first for back-to-front compositing.
#[inline]
pub fn lfv_sort_key(priority: i16, distance: f32, index: u16) -> u64 {
    let prio = (i32::from(priority) + 32_768) as u64;
    let inv_dist = u64::from(!distance.max(0.0).to_bits());
    (prio << 48) | (inv_dist << 16) | u64::from(index)
}

/// Spatial region shape for [`WeatherZone`] (iX-Ray `CEnvModifier`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeatherZoneShape {
    Sphere {
        radius: f32,
    },
    Box {
        half_extents: Vec3,
        blend_margin: f32,
    },
}

/// Spatial environment weather modifier that smoothly morphs local fog & god-ray parameters
/// based on camera proximity (inspired by iX-Ray `CEnvModifier`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherZone {
    pub shape: WeatherZoneShape,
    pub weight: f32,
    pub density_override: Option<f32>,
    pub color_override: Option<Vec3>,
    pub droplet_um_override: Option<f32>,
    pub god_ray_intensity_override: Option<f32>,
}

impl Default for WeatherZone {
    fn default() -> Self {
        Self {
            shape: WeatherZoneShape::Sphere { radius: 30.0 },
            weight: 1.0,
            density_override: None,
            color_override: None,
            droplet_um_override: None,
            god_ray_intensity_override: None,
        }
    }
}

impl WeatherZone {
    /// Evaluate smooth proximity influence `in [0, weight]` at `eye`.
    pub fn influence_at(&self, world: &Affine3A, eye: Vec3) -> f32 {
        let Some(inv) = volume_inverse(*world) else {
            return 0.0;
        };
        let local = inv.transform_point3(eye);
        let att = match self.shape {
            WeatherZoneShape::Sphere { radius } => {
                let r = radius.max(1e-4);
                (1.0 - local.length() / r).clamp(0.0, 1.0)
            }
            WeatherZoneShape::Box {
                half_extents,
                blend_margin,
            } => {
                let q = local.abs() - half_extents.max(Vec3::ZERO);
                let outside = q.max(Vec3::ZERO).length();
                let m = blend_margin.max(1e-4);
                (1.0 - outside / m).clamp(0.0, 1.0)
            }
        };
        att * up_to(self.weight, MAX_FOG_LIGHT)
    }

    /// Blend all active weather zones at `eye` into effective [`FogSettings`] and god-ray intensity.
    pub fn blend_zones(
        eye: Vec3,
        base: &FogSettings,
        base_god_rays: f32,
        zones: &[(Affine3A, WeatherZone)],
    ) -> (FogSettings, f32) {
        let mut out = *base;
        let mut w_density = 0.0f32;
        let mut acc_density = 0.0f32;
        let mut w_color = 0.0f32;
        let mut acc_color = Vec3::ZERO;
        let mut w_drop = 0.0f32;
        let mut acc_drop = 0.0f32;
        let mut w_god = 0.0f32;
        let mut acc_god = 0.0f32;

        for (xf, zone) in zones {
            let p = zone.influence_at(xf, eye);
            if p <= 1e-5 {
                continue;
            }
            if let Some(d) = zone.density_override {
                acc_density += d * p;
                w_density += p;
            }
            if let Some(c) = zone.color_override {
                acc_color += c * p;
                w_color += p;
            }
            if let Some(um) = zone.droplet_um_override {
                acc_drop += um * p;
                w_drop += p;
            }
            if let Some(g) = zone.god_ray_intensity_override {
                acc_god += g * p;
                w_god += p;
            }
        }
        if w_density > 0.0 {
            out.layers[0].density = (base.layers[0].density + acc_density) / (1.0 + w_density);
        }
        if w_color > 0.0 {
            out.inscatter_color = (base.inscatter_color + acc_color) / (1.0 + w_color);
        }
        if w_drop > 0.0 {
            let base_um = match base.phase {
                PhaseModel::JendersieDeonMie {
                    droplet_diameter_um,
                } => droplet_diameter_um,
                _ => 12.0,
            };
            out.phase = PhaseModel::JendersieDeonMie {
                droplet_diameter_um: ((base_um + acc_drop) / (1.0 + w_drop)).clamp(1.5, 50.0),
            };
        }
        let god = if w_god > 0.0 {
            (base_god_rays + acc_god) / (1.0 + w_god)
        } else {
            base_god_rays
        };
        (out, god)
    }
}

/// Configuration for Implementation 4: half-res pre-split CSM shadow-space god-rays + JBU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GodRayConfig {
    pub intensity: f32,
    pub max_distance: f32,
    /// Raymarch steps for directional CSM shafts (`4..=64`).
    pub steps: u32,
    /// Homogeneous extinction along god-ray beams. Without height fog it also dims the sun over
    /// `max_distance`: the picture goes black where their product is large.
    pub extinction: f32,
    /// Raymarch steps inside analytically bounded local spot/point cones (`0..=16`).
    pub local_light_steps: u32,
    /// Scale-invariant relative depth weight threshold for 2x2 Joint Bilateral Upsampling.
    pub depth_sigma: f32,
}

impl Default for GodRayConfig {
    fn default() -> Self {
        Self {
            intensity: 0.85,
            max_distance: 150.0,
            steps: 24,
            extinction: 0.012,
            local_light_steps: 8,
            depth_sigma: 0.025,
        }
    }
}

/// Configuration for Implementation 5: unified 3D froxel volumetric scattering grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FroxelFogConfig {
    /// Log2 tile pixel size (`3` = 8px, `4` = 16px, `5` = 32px). Default `4` (`16x16` px).
    pub tile_pixel_shift: u32,
    /// Number of exponential Z slices (`16..=128`). Default `64`.
    pub z_slices: u32,
    /// Exponential depth-doubling scale (`S` in `slice = log2(z * B + O) * S`).
    pub log_z_scale: f32,
    /// Far range covered by 3D froxels; analytic height fog seamlessly takes over beyond this!
    /// The slices spread over all of it: past some 10 km they are too thick for what is near.
    pub max_distance: f32,
    /// Temporal EMA history blend weight (`0.0` disables temporal accumulation, typical `0.90`).
    pub history_weight: f32,
    /// Wrenninge (*Oz*) multi-scattering octave count (`1..=4`).
    pub multi_scatter_octaves: u32,
    pub multi_scatter_attenuation: f32,
    pub multi_scatter_contribution: f32,
    pub multi_scatter_eccentricity: f32,
    /// `false` = single hardware trilinear tap; `true` = 4-tap tent/tricubic smoothing.
    pub tricubic_upsample: bool,
}

impl Default for FroxelFogConfig {
    fn default() -> Self {
        Self {
            tile_pixel_shift: 4,
            z_slices: 64,
            log_z_scale: 16.0,
            max_distance: 160.0,
            history_weight: 0.90,
            multi_scatter_octaves: 2,
            multi_scatter_attenuation: 0.5,
            multi_scatter_contribution: 0.5,
            multi_scatter_eccentricity: 0.65,
            tricubic_upsample: false,
        }
    }
}

impl FroxelFogConfig {
    /// Clamped froxel grid dimensions `[nx, ny, nz, shift]` for viewport `width x height`.
    pub fn grid_dims(&self, width: u32, height: u32) -> [u32; 4] {
        let shift = self.tile_pixel_shift.clamp(3, 5);
        let tile = 1u32 << shift;
        let nx = width.max(1).div_ceil(tile).max(1);
        let ny = height.max(1).div_ceil(tile).max(1);
        let nz = self.z_slices.clamp(16, 128);
        [nx, ny, nz, shift]
    }

    /// Compute exponential slice parameters `Vec4(B, O, S, 1 / N)` matching `LightGrid` math.
    pub fn z_params(&self) -> Vec4 {
        compute_froxel_z_params(
            self.z_slices.clamp(16, 128),
            self.log_z_scale,
            self.max_distance,
        )
    }
}

/// Compute exponential froxel Z parameters `(B, O, S, 1 / N)` mapping `[0, max_distance]` to `[0, N]`.
#[inline]
pub fn compute_froxel_z_params(slices: u32, log_z_scale: f32, max_distance: f32) -> Vec4 {
    let n = slices.max(1) as f32;
    let s = log_z_scale.max(0.25).max(n / 80.0);
    let o = 1.0f32;
    let far = max_distance.max(1.0);
    let b = (2.0f32.powf(n / s) - o) / far;
    Vec4::new(b, o, s, 1.0 / n)
}

/// Map linear view depth `d >= 0` to continuous froxel slice coordinate `in [0, N]`.
#[inline]
pub fn froxel_slice_from_depth(z_params: Vec4, depth: f32) -> f32 {
    (depth.max(0.0) * z_params.x + z_params.y).max(1.0).log2() * z_params.z
}

/// Map continuous froxel slice coordinate `slice` back to linear view depth `d >= 0`.
#[inline]
pub fn froxel_depth_from_slice(z_params: Vec4, slice: f32) -> f32 {
    if z_params.x <= 1e-12 || z_params.z <= 1e-12 {
        return 0.0;
    }
    ((slice / z_params.z).exp2() - z_params.y).max(0.0) / z_params.x
}

/// A collapsed local volume has no medium. Reject it before calling glam's inverse.
pub fn volume_inverse(world: Affine3A) -> Option<Affine3A> {
    let det = world.matrix3.determinant();
    if !det.is_finite() || !det.recip().is_finite() {
        return None;
    }
    let inv = world.inverse();
    inv.is_finite().then_some(inv)
}

/// Point extinction in the same medium as the analytic integral, in inverse world units.
#[inline]
pub fn local_fog_density(vol: &LocalFogVolume, u: Vec3) -> f32 {
    if !u.is_finite() || u.abs().max_element() > 1.0 {
        return 0.0;
    }
    let height = || {
        (-vol.height_falloff.max(0.0) * (u.y - vol.height_offset))
            .clamp(-80.0, 35.0)
            .exp()
    };
    let radial = vol.radial_density.max(0.0);
    let r2 = u.length_squared();
    match vol.shape {
        LocalFogShape::OrientedBox => {
            let base = if vol.height_density > 0.0 {
                vol.height_density
            } else {
                radial
            };
            base * height()
        }
        _ if r2 >= 1.0 => 0.0,
        LocalFogShape::SphereGaussian => radial * (-9.0 * r2).exp(),
        LocalFogShape::SphereQuadratic => {
            0.75 * radial * (1.0 - r2) + vol.height_density.max(0.0) * height()
        }
    }
}

/// Exact integral of `h - (b + t)^2` about the interval midpoint. Avoid subtracting
/// two large cubic terms for small or distant spheres.
#[inline]
pub fn quadratic_integral(h: f32, b: f32, t0: f32, t1: f32) -> f32 {
    let mid = 0.5 * (t0 + t1) + b;
    let dt = t1 - t0;
    dt * (h - mid * mid - dt * dt / 12.0).max(0.0)
}

/// Scalar closed-form analytical optical depth of a [`LocalFogVolume`] along unit ray `o + t * d`
/// clipped to `[0, max_t]`, given world-to-unit-volume affine transform `inv_world`.
/// The legacy uniform-scale argument is ignored; the Jacobian depends on ray direction.
pub fn eval_local_fog_optical_depth_scalar(
    vol: &LocalFogVolume,
    inv_world: &Affine3A,
    _uniform_scale: f32,
    ray_origin: Vec3,
    ray_dir: Vec3,
    max_t: f32,
) -> f32 {
    let o_u = inv_world.transform_point3(ray_origin);
    let d_raw = inv_world.transform_vector3(ray_dir);
    let d_len = d_raw.length();
    if !o_u.is_finite()
        || !d_len.is_finite()
        || d_len <= 1e-7
        || max_t.is_nan()
        || max_t <= vol.start_distance.max(0.0)
    {
        return 0.0;
    }
    let d_u = d_raw / d_len;
    let t_start_u = vol.start_distance.max(0.0) * d_len;
    let t_end_u = max_t * d_len;
    let unit_to_world = d_len.recip();

    match vol.shape {
        LocalFogShape::SphereQuadratic => {
            let b = d_u.dot(o_u);
            let d_perp_sq = (o_u - b * d_u).length_squared();
            let h = 1.0 - d_perp_sq;
            if h <= 0.0 {
                return 0.0;
            }
            let sh = h.sqrt();
            let t0 = (-b - sh).clamp(t_start_u, t_end_u);
            let t1 = (-b + sh).clamp(t_start_u, t_end_u);
            if t1 <= t0 {
                return 0.0;
            }
            let tau_r = 0.75 * vol.radial_density.max(0.0) * quadratic_integral(h, b, t0, t1);
            let tau_h = if vol.height_density > 0.0 {
                let dt = t1 - t0;
                let y0 = o_u.y + t0 * d_u.y;
                let sigma_a = vol.height_density
                    * (-vol.height_falloff.max(0.0) * (y0 - vol.height_offset))
                        .clamp(-80.0, 35.0)
                        .exp();
                let u = vol.height_falloff.max(0.0) * d_u.y * dt;
                (sigma_a * dt * phi1_neg_scalar(u)).max(0.0)
            } else {
                0.0
            };
            (tau_r + tau_h) * unit_to_world
        }
        LocalFogShape::SphereGaussian => {
            let b = d_u.dot(o_u);
            let d_perp_sq = (o_u - b * d_u).length_squared();
            let h = 1.0 - d_perp_sq;
            if h <= 0.0 {
                return 0.0;
            }
            let sh = h.sqrt();
            let t0 = (-b - sh).clamp(t_start_u, t_end_u);
            let t1 = (-b + sh).clamp(t_start_u, t_end_u);
            if t1 <= t0 {
                return 0.0;
            }
            // Bounding sphere radius = 1 corresponds to 3*sigma_g => sigma_g = 1/3.
            let inv_sigma = 3.0f32;
            let sigma_g = 1.0 / 3.0;
            let t_closest = -b;
            let pref = vol.radial_density.max(0.0)
                * SQRT_PI_OVER_2
                * sigma_g
                * (-d_perp_sq * inv_sigma * inv_sigma).exp();
            let erf_diff = (erf_scalar((t1 - t_closest) * inv_sigma)
                - erf_scalar((t0 - t_closest) * inv_sigma))
            .max(0.0);
            pref * erf_diff * unit_to_world
        }
        LocalFogShape::OrientedBox => {
            let mut t0 = t_start_u;
            let mut t1 = t_end_u;
            let o_arr = o_u.to_array();
            let d_arr = d_u.to_array();
            for axis in 0..3 {
                let d_a = d_arr[axis];
                let o_a = o_arr[axis];
                if d_a.abs() < 1e-7 {
                    if !(-1.0..=1.0).contains(&o_a) {
                        return 0.0;
                    }
                } else {
                    let inv_d = 1.0 / d_a;
                    let s0 = (-1.0 - o_a) * inv_d;
                    let s1 = (1.0 - o_a) * inv_d;
                    t0 = t0.max(s0.min(s1));
                    t1 = t1.min(s0.max(s1));
                }
            }
            if t1 <= t0 {
                return 0.0;
            }
            let dt = t1 - t0;
            let base_d = if vol.height_density > 0.0 {
                vol.height_density
            } else {
                vol.radial_density
            };
            let y0 = o_u.y + t0 * d_u.y;
            let sigma_a = base_d.max(0.0)
                * (-vol.height_falloff.max(0.0) * (y0 - vol.height_offset))
                    .clamp(-80.0, 35.0)
                    .exp();
            let u = vol.height_falloff.max(0.0) * d_u.y * dt;
            (sigma_a * dt * phi1_neg_scalar(u)).max(0.0) * unit_to_world
        }
    }
}
