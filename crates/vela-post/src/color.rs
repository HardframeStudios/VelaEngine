//! Scene-linear Rec.709 grading. Compute chromatic adaptation only when the
//! illuminant is selected, not for every fragment or every frame.
use crate::{AgxLook, ColorGrade};
use glam::{Mat3, Vec3};

impl ColorGrade {
    /// Neutralize CIE daylight (4000–25000 K) to D65 via Bradford adaptation.
    /// `tint` offsets the illuminant's xy green coordinate (typically ±0.01).
    /// The creative RGB gains in `white_balance` remain independent.
    pub fn with_daylight(mut self, kelvin: f32, tint: f32) -> Self {
        let t = 1000. / kelvin.clamp(4000., 25000.);
        let x = if kelvin < 7000. {
            0.244_063 + t * (0.09911 + t * (2.9678 - t * 4.607))
        } else {
            0.23704 + t * (0.24748 + t * (1.9018 - t * 2.0064))
        };
        let y = x * (2.87 - 3. * x) - 0.275 + tint.clamp(-0.05, 0.05);
        let rgb_xyz = Mat3::from_cols(
            Vec3::new(0.4124564, 0.2126729, 0.0193339),
            Vec3::new(0.3575761, 0.7151522, 0.119192),
            Vec3::new(0.1804375, 0.072175, 0.9503041),
        );
        let bradford = Mat3::from_cols(
            Vec3::new(0.8951, -0.7502, 0.0389),
            Vec3::new(0.2664, 1.7135, -0.0685),
            Vec3::new(-0.1614, 0.0367, 1.0296),
        );
        let rgb_lms = bradford * rgb_xyz;
        let illuminant = bradford * (Vec3::new(x, y, 1. - x - y) / y);
        let gains = (rgb_lms * Vec3::ONE) / illuminant;
        self.mixer = rgb_lms.inverse() * Mat3::from_diagonal(gains) * rgb_lms;
        self
    }

    /// Precompose channel mixing, RGB gain, saturation, contrast about 18%
    /// gray and lift. Three dot products per pixel, no grading texture needed.
    pub fn rows(self) -> [[f32; 4]; 3] {
        let mono = Vec3::new(0.2126, 0.7152, 0.0722) * (1. - self.saturation);
        let saturation =
            Mat3::from_cols(mono, mono, mono).transpose() + Mat3::IDENTITY * self.saturation;
        let linear =
            saturation * Mat3::from_diagonal(self.white_balance) * self.mixer * self.contrast;
        let offset = self.lift + Vec3::splat(0.18 * (1. - self.contrast));
        std::array::from_fn(|i| linear.row(i).extend(offset[i]).to_array())
    }

    /// Select the built-in AgX display transform and look.
    pub fn with_agx(mut self, look: AgxLook) -> Self {
        self.agx = Some(look);
        self.pbr_neutral = false;
        self
    }

    /// Select the built-in Khronos PBR Neutral display transform.
    pub fn with_pbr_neutral(mut self) -> Self {
        self.agx = None;
        self.filmic = false;
        self.pbr_neutral = true;
        self
    }
}
