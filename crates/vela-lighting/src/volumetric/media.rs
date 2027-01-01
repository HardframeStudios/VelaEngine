//! Local participating media. Scale and animate the scene node, not the light.
use super::LocalFogShape;
use super::LocalFogVolume;
use glam::Vec3;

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

    /// Dark, absorbing plume. `density` is peak extinction per world unit.
    pub fn smoke(density: f32) -> Self {
        Self {
            phase_g: 0.18,
            ..Self::sphere_gaussian(density, Vec3::new(0.18, 0.16, 0.15))
        }
    }

    /// Bright, forward-scattering water droplets. `density` is peak extinction per world unit.
    pub fn steam(density: f32) -> Self {
        Self {
            phase_g: 0.76,
            ..Self::sphere_gaussian(density, Vec3::new(0.96, 0.98, 1.0))
        }
    }
}
