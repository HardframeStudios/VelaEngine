//! GPU-resident photographic post-processing. Use one [`PostSettings`] per view.
//! The `gpu` feature adds a reusable wgpu graph. Inputs are scene-linear HDR,
//! reverse-Z depth and an optional unjittered motion field, all single-sampled.

use glam::{Mat3, Mat4, Vec2, Vec3};

pub mod color;

#[cfg(feature = "dynamic-resolution")]
pub mod resolution;
#[cfg(feature = "dynamic-resolution")]
pub use resolution::*;

#[cfg(feature = "temporal-upscaling")]
pub fn scaled_extent(display: [u32; 2], scale: f32) -> [u32; 2] {
    let scale = if scale.is_finite() {
        scale.clamp(0.5, 1.)
    } else {
        1.
    };
    display.map(|axis| ((axis as f32 * scale).round() as u32).max(1))
}

#[cfg(any(feature = "contracts", feature = "gpu"))]
pub mod contracts;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod graph;
#[cfg(feature = "gpu")]
pub use gpu::*;
#[cfg(feature = "gpu")]
pub mod motion;
#[cfg(feature = "gpu")]
pub use motion::*;

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Temporal {
    /// Materialize an RGBA16F velocity field for downstream passes. Off by
    /// default: TAA and shutter can evaluate the same motion inline instead.
    #[cfg(feature = "motion-vectors")]
    pub motion_vectors: bool,
    /// Requires `taa`. Zero disables jitter, history allocation and the resolve pass.
    pub feedback: f32,
    pub clip_sigma: f32,
    /// Lets TAA know what is transparent. That has no depth and no motion of its own, so in
    /// motion it would drag a trail. In frames without anything transparent this costs nothing.
    /// With it, an Apple M1 takes 0.3 to 0.4 ms more at 2560x1440. See
    /// [`crate::PostProcessor::transparent`].
    pub transparency: bool,
    /// 180 degrees integrates half a frame. Zero omits the blur pass.
    pub shutter_degrees: f32,
    pub max_radius_px: f32,
    pub max_taps: u32,
    /// Lets the shutter blur reach past the outline of a moving surface, over what is behind
    /// it. Off, the blur ends at the outline, which shows from some 4 pixels a frame on. Every
    /// pixel looks for a nearer surface up to 10 pixels away, which makes the post chain of an
    /// Apple M1 take 8.0 ms in place of 5.9 at 2560x1440, and 2.1 in place of 1.6 at
    /// 1280x720.
    pub shutter_edges: bool,
}

impl Temporal {
    pub fn taa_enabled(self) -> bool {
        cfg!(feature = "taa") && self.feedback > 0.
    }

    pub fn blur_enabled(self) -> bool {
        self.shutter_degrees > 0. && self.max_radius_px >= 0.4 && self.max_taps >= 3
    }

    /// Whether some pass needs to know how each pixel moved.
    pub fn tracks_motion(self) -> bool {
        self.taa_enabled() || self.blur_enabled() || self.export_motion()
    }

    pub fn export_motion(self) -> bool {
        #[cfg(feature = "motion-vectors")]
        {
            self.motion_vectors
        }
        #[cfg(not(feature = "motion-vectors"))]
        {
            false
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Exposure {
    /// Desired metered linear luminance. Zero for manual exposure.
    pub middle_grey: f32,
    /// Central portion of the center-weighted log luminance distribution to
    /// meter. `[0., 1.]` retains every sample, including black bars and sparks.
    /// The meter reads 32x32 points of the picture, so a light of a few pixels falls on one of
    /// them or between two: with `1.` exposure trembles while such lights move, by hundredths of
    /// an EV before adaptation smooths it. Keep the high end below `1.` to leave them out.
    pub percentiles: [f32; 2],
    pub min_gain: f32,
    pub max_gain: f32,
    pub compensation_ev: f32,
    /// Exponential adaptation rates, in inverse seconds.
    pub brighten: f32,
    pub darken: f32,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Bloom {
    /// Threshold and soft knee in exposed linear light.
    pub threshold: f32,
    pub knee: f32,
    pub strength: f32,
    /// Contribution of the next wider lobe, 0..1.
    pub scatter: f32,
    /// Horizontal diffusion in the upsample filter, 0 (round) to 1 (wide).
    pub anamorphic: f32,
    /// Up to eight reduced resolutions. Zero omits the pyramid.
    pub levels: u32,
}

/// Sensor grain response model used by the post composite pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GrainModel {
    /// Traditional midtone bell (`sqrt(tone * (1 - tone))`), vanishing at pure black unless
    /// [`Lens::shadow_grain`] is non-zero.
    #[default]
    FilmicMidtone,
    /// Physical CMOS ISO noise combining shadow-dominant read noise and photon shot noise.
    CmosShadowToe,
}

#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Lens {
    pub distortion: f32,
    pub aberration_px: f32,
    pub sharpening: f32,
    pub vignette: f32,
    pub grain: f32,
    /// Additional CMOS ISO read noise concentrated in the dark shadow toe `(1 - tone)^2`.
    pub shadow_grain: f32,
    /// Uncorrelated RGB chroma noise amplitude weighted toward dark shadows.
    pub chroma_grain: f32,
    pub grain_model: GrainModel,
    pub sun_flare: f32,
    pub ghosts: f32,
}

/// Built-in pure-ALU AgX display transform looks (Rec.2020 inset/outset and
/// 16.5-stop log2 sigmoid, zero LUTs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AgxLook {
    #[default]
    Base,
    Punchy,
    VeryLowContrast,
    LowContrast,
    MediumLowContrast,
    MediumHighContrast,
    HighContrast,
    VeryHighContrast,
    /// Custom AgX look parameters (default equivalents: `1.0, 1.0, 1.0`).
    Custom {
        contrast: f32,
        saturation: f32,
        power: f32,
    },
}

impl AgxLook {
    /// `[enabled, contrast, saturation, power]` uniform parameters.
    /// `contrast != 1.0` scales log-space dynamic range around middle grey;
    /// `power != 1.0` applies post-sigmoid CDL power; `saturation` scales
    /// Rec.2020 luma chroma before the outset matrix.
    pub const fn params(self) -> [f32; 4] {
        match self {
            Self::Base => [1., 1., 1., 1.],
            Self::VeryLowContrast => [1., 0.70, 1.15, 1.],
            Self::LowContrast => [1., 0.80, 1.10, 1.],
            Self::MediumLowContrast => [1., 0.90, 1.05, 1.],
            Self::MediumHighContrast => [1., 1.20, 1., 1.],
            Self::HighContrast => [1., 1.40, 0.95, 1.],
            Self::VeryHighContrast => [1., 1.57, 0.90, 1.],
            Self::Punchy => [1., 1., 1.40, 1.35],
            Self::Custom {
                contrast,
                saturation,
                power,
            } => [1., contrast, saturation, power],
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ColorGrade {
    /// Linear RGB channel mixer or chromatic adaptation from `with_daylight`.
    pub mixer: Mat3,
    pub white_balance: Vec3,
    pub lift: Vec3,
    pub saturation: f32,
    pub contrast: f32,
    /// Creative gamma; use 1 on an sRGB attachment for standard sRGB encoding.
    pub gamma: f32,
    /// False preserves linear light (e.g. after a custom tone mapper).
    pub filmic: bool,
    /// Preserve RGB ratios in bright filmic highlights. Zero uses independent
    /// channel shoulders; one maps the brightest channel and scales the others.
    pub highlight_chroma: f32,
    /// Display headroom relative to SDR white. Values >1 need a float target.
    pub peak_white: f32,
    /// Built-in AgX display transform look. When `Some`, replaces `filmic` inside
    /// the final composite pass while keeping TAA, metering, and bloom linear HDR.
    pub agx: Option<AgxLook>,
    /// Khronos PBR Neutral display transform (exact hue preservation, branchless ALU).
    /// When `true` and `agx` is `None`, replaces ACES `filmic` in the composite pass.
    pub pbr_neutral: bool,
}

impl Default for Temporal {
    fn default() -> Self {
        Self {
            #[cfg(feature = "motion-vectors")]
            motion_vectors: false,
            feedback: if cfg!(feature = "taa") { 0.9 } else { 0. },
            clip_sigma: 1.35,
            transparency: true,
            shutter_degrees: 0.,
            max_radius_px: 24.,
            max_taps: 13,
            shutter_edges: false,
        }
    }
}

impl Default for Exposure {
    fn default() -> Self {
        Self {
            middle_grey: 0.18,
            percentiles: [0.05, 0.95],
            min_gain: 0.125,
            max_gain: 8.,
            compensation_ev: 0.,
            brighten: 1.6,
            darken: 4.,
        }
    }
}

impl Default for Bloom {
    fn default() -> Self {
        Self {
            threshold: 0.95,
            knee: 0.5,
            strength: 0.12,
            scatter: 0.8,
            anamorphic: 0.,
            levels: 6,
        }
    }
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            mixer: Mat3::IDENTITY,
            white_balance: Vec3::ONE,
            lift: Vec3::ZERO,
            saturation: 1.,
            contrast: 1.,
            gamma: 1.,
            filmic: true,
            highlight_chroma: 0.,
            peak_white: 1.,
            agx: None,
            pbr_neutral: false,
        }
    }
}

impl Default for Glass {
    fn default() -> Self {
        Self {
            condensation: 0.,
            droplets: 0.,
            refraction_px: 9.,
            speed: 1.,
            fog_tint: Vec3::new(0.41, 0.49, 0.57),
            ambient_glint: 0.27,
        }
    }
}

impl Default for Underwater {
    fn default() -> Self {
        Self {
            amount: 0.,
            tint: Vec3::new(0.016, 0.165, 0.214),
            refraction_px: 2.8,
            caustics: 0.42,
            absorption: Vec3::new(0.083, 0.032, 0.019),
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Glass {
    pub condensation: f32,
    pub droplets: f32,
    pub refraction_px: f32,
    pub speed: f32,
    /// Condensation fog-film RGB tint (`Vec3::ZERO` keeps pitch-black indoor rooms dark).
    pub fog_tint: Vec3,
    /// Unconditional ambient specular glint strength on droplets (`0.0` disables in dark interiors).
    pub ambient_glint: f32,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Underwater {
    pub amount: f32,
    pub tint: Vec3,
    pub refraction_px: f32,
    /// Intensity of animated, world-anchored light bands on nearby surfaces.
    pub caustics: f32,
    /// Beer-Lambert extinction coefficients `(r, g, b)` per world unit (default clear ocean `(0.083, 0.032, 0.019)`).
    pub absorption: Vec3,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PostSettings {
    /// Linear scene resolution relative to display, 0.5..=1. Ignored without TAA.
    #[cfg(feature = "temporal-upscaling")]
    pub render_scale: f32,
    /// When set, use GPU frame-time feedback instead of a fixed scale.
    /// Without GPU timestamps, the lighting pipeline stays at the upper bound.
    #[cfg(feature = "dynamic-resolution")]
    pub dynamic_resolution: Option<DynamicResolution>,
    pub temporal: Temporal,
    pub exposure: Exposure,
    pub bloom: Bloom,
    pub lens: Lens,
    pub color: ColorGrade,
    pub glass: Glass,
    pub underwater: Underwater,
    /// Caller-defined per-frame scratch parameters exposed as `f.user_params[0..4]` in custom
    /// pre-tonemap and display-transform shaders.
    pub user_params: [[f32; 4]; 4],
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            #[cfg(feature = "temporal-upscaling")]
            render_scale: 1.,
            #[cfg(feature = "dynamic-resolution")]
            dynamic_resolution: None,
            temporal: Temporal::default(),
            exposure: Exposure::default(),
            bloom: Bloom::default(),
            lens: Lens {
                sharpening: 0.15,
                sun_flare: 0.24,
                ghosts: 0.35,
                ..Default::default()
            },
            color: ColorGrade::default(),
            glass: Glass::default(),
            underwater: Underwater::default(),
            user_params: [[0.; 4]; 4],
        }
    }
}

impl PostSettings {
    /// A neutral passthrough, useful for custom tone mapping or enabling effects one by one.
    ///
    /// Note: inherits [`Glass::default()`] (droplets/condensation disabled at `0.0`, with outdoor
    /// `fog_tint` and `ambient_glint` defaults if later enabled). Zero `glass.fog_tint` and
    /// `glass.ambient_glint` if activating condensation/droplets in pitch-black interiors.
    pub fn linear() -> Self {
        let mut s = Self::default();
        s.temporal.feedback = 0.;
        s.exposure.middle_grey = 0.;
        s.bloom.strength = 0.;
        s.lens = Lens::default();
        s.color.filmic = false;
        s.color.agx = None;
        s.color.pbr_neutral = false;
        s
    }
    /// Bodycam/action-cam optical preset with subtle cool shadow lift (`color.lift = (0.012,
    /// 0.014, 0.018)`), producing an intentional positive dark floor for daytime/outdoor scenes.
    /// For pitch-black indoor corridors where unlit darkness must stay exact `[0, 0, 0]`, use
    /// [`Self::bodycam_dark_interior`].
    pub fn bodycam() -> Self {
        let mut s = Self::default();
        s.temporal.shutter_degrees = 180.;
        s.lens = Lens {
            distortion: 0.155,
            aberration_px: 1.35,
            sharpening: 0.28,
            vignette: 0.42,
            grain: 0.032,
            shadow_grain: 0.,
            chroma_grain: 0.,
            grain_model: GrainModel::FilmicMidtone,
            sun_flare: 0.52,
            ghosts: 0.7,
        };
        s.color.white_balance = Vec3::new(1.045, 1., 0.953);
        // Compensate 0.18 * (1 - contrast) = -0.0108 so the black floor stays strictly positive.
        s.color.lift = Vec3::new(0.012, 0.014, 0.018);
        s.color.saturation = 0.9;
        s.color.contrast = 1.06;
        s
    }
    /// Bodycam preset tuned for pitch-black indoor corridors and underground rooms: keeps the
    /// lens, shutter, saturation, and contrast response of [`Self::bodycam`] while zeroing
    /// `color.lift`, `glass.fog_tint`, and `glass.ambient_glint` so zero radiance stays exact
    /// `[0, 0, 0]`.
    pub fn bodycam_dark_interior() -> Self {
        let mut s = Self::bodycam();
        s.color.lift = Vec3::ZERO;
        s.glass.fog_tint = Vec3::ZERO;
        s.glass.ambient_glint = 0.;
        s
    }
    pub fn rain() -> Self {
        let mut s = Self::bodycam();
        s.glass.droplets = 0.82;
        s.glass.condensation = 0.48;
        s.color.white_balance = Vec3::new(0.935, 1., 1.09);
        s
    }
    pub fn underwater() -> Self {
        let mut s = Self::bodycam();
        s.underwater.amount = 0.9;
        s.lens.sun_flare = 0.1;
        s.lens.ghosts = 0.;
        s
    }
}

/// Unjittered camera and timing, in Vela's right-handed reverse-Z convention.
#[derive(Clone, Copy, Debug)]
pub struct PostFrame {
    pub projection: Mat4,
    pub view: Mat4,
    pub sun_direction: Vec3,
    pub sun_radiance: Vec3,
    pub sun_radius: f32,
    pub delta_seconds: f32,
    pub exposure: f32,
    /// Actual subpixel displacement applied at rasterization, in top-left UV units.
    pub jitter_uv: Vec2,
}

impl Default for PostFrame {
    fn default() -> Self {
        Self {
            projection: Mat4::IDENTITY,
            view: Mat4::IDENTITY,
            sun_direction: Vec3::Y,
            sun_radiance: Vec3::ZERO,
            sun_radius: 0.005,
            delta_seconds: 1. / 60.,
            exposure: 1.,
            jitter_uv: Vec2::ZERO,
        }
    }
}

/// Eight centered Halton(2,3) samples in pixel units, zero mean over a cycle.
pub const JITTER: [Vec2; 8] = [
    Vec2::new(7. / 128., -1. / 6.),
    Vec2::new(-25. / 128., 1. / 6.),
    Vec2::new(39. / 128., -7. / 18.),
    Vec2::new(-41. / 128., -1. / 18.),
    Vec2::new(23. / 128., 5. / 18.),
    Vec2::new(-9. / 128., -5. / 18.),
    Vec2::new(55. / 128., 1. / 18.),
    Vec2::new(-49. / 128., 7. / 18.),
];

pub fn jitter_projection(projection: Mat4, uv: Vec2) -> Mat4 {
    Mat4::from_translation(Vec3::new(2. * uv.x, -2. * uv.y, 0.)) * projection
}
