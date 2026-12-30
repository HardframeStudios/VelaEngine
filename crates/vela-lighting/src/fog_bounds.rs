//! Bounds within which the numbers of the fog and the shafts give a finite picture.
//! A number past its bound counts as the bound, and NaN as "off" or the default.

use crate::volumetric::{FogSettings, FroxelFogConfig, GodRayConfig, LocalFogVolume, PhaseModel};
use glam::Vec3;

/// The largest density, height, falloff and length of a shaft: their products stay finite.
pub const MAX_FOG_MEDIUM: f32 = 1e9;
/// The largest brightness, range of the froxels and scale of their slices.
pub const MAX_FOG_LIGHT: f32 = 1e6;

/// `x` between `low` and `high`, `nan` for NaN.
#[inline]
pub fn bounded(x: f32, low: f32, high: f32, nan: f32) -> f32 {
    if x.is_nan() { nan } else { x.clamp(low, high) }
}

/// `x` from zero to `high`, zero for NaN.
#[inline]
pub fn up_to(x: f32, high: f32) -> f32 {
    x.max(0.).min(high)
}

#[inline]
pub fn bounded_color(c: Vec3) -> Vec3 {
    Vec3::from_array(c.to_array().map(|x| up_to(x, MAX_FOG_LIGHT)))
}

impl FogSettings {
    pub fn bounded(mut self) -> Self {
        for layer in &mut self.layers {
            layer.density = up_to(layer.density, MAX_FOG_MEDIUM);
            layer.height = bounded(layer.height, -MAX_FOG_MEDIUM, MAX_FOG_MEDIUM, 0.);
            layer.falloff = up_to(layer.falloff, MAX_FOG_MEDIUM);
        }
        self.inscatter_color = bounded_color(self.inscatter_color);
        self.cutoff_distance = bounded(self.cutoff_distance, 0., f32::INFINITY, 0.);
        self.max_opacity = bounded(self.max_opacity, 0., 1., 1.);
        self.sky_dissolve = bounded(self.sky_dissolve, 0., 1., 0.);
        self.sun_angular_radius = up_to(self.sun_angular_radius, MAX_FOG_LIGHT);
        self.sun_inscatter_intensity = up_to(self.sun_inscatter_intensity, MAX_FOG_LIGHT);
        // NaN makes the phase differ from its own copy.
        let copy = self.phase;
        if copy != self.phase {
            self.phase = PhaseModel::default();
        }
        self
    }
}

impl GodRayConfig {
    pub fn bounded(mut self) -> Self {
        self.intensity = up_to(self.intensity, MAX_FOG_LIGHT);
        self.max_distance = up_to(self.max_distance, MAX_FOG_MEDIUM);
        self.extinction = up_to(self.extinction, MAX_FOG_MEDIUM);
        self.depth_sigma = up_to(self.depth_sigma, MAX_FOG_MEDIUM);
        self
    }
}

impl FroxelFogConfig {
    pub fn bounded(mut self) -> Self {
        self.log_z_scale = up_to(self.log_z_scale, MAX_FOG_LIGHT);
        self.max_distance = up_to(self.max_distance, MAX_FOG_LIGHT);
        self.multi_scatter_attenuation = bounded(self.multi_scatter_attenuation, 0., 1., 0.5);
        self.multi_scatter_contribution = bounded(self.multi_scatter_contribution, 0., 1., 0.5);
        self.multi_scatter_eccentricity = bounded(self.multi_scatter_eccentricity, 0., 1., 0.65);
        self
    }
}

impl LocalFogVolume {
    #[inline]
    pub fn bounded(mut self) -> Self {
        self.radial_density = up_to(self.radial_density, MAX_FOG_MEDIUM);
        self.height_density = up_to(self.height_density, MAX_FOG_MEDIUM);
        self.height_falloff = up_to(self.height_falloff, MAX_FOG_MEDIUM);
        self.height_offset = bounded(self.height_offset, -MAX_FOG_MEDIUM, MAX_FOG_MEDIUM, 0.);
        self.albedo = bounded_color(self.albedo);
        self.emissive = bounded_color(self.emissive);
        self.phase_g = bounded(self.phase_g, -1., 1., 0.);
        self
    }
}
