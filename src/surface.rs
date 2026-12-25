//! What an object tells the shading beyond its material, and where the instance row keeps it.
use crate::view::Instance;

/// Environments an object can name. `LitRenderer::environment` holds as many.
pub const MAX_ENVIRONMENTS: u8 = 16;

/// Optional dielectric surface response for the lighting pipeline. A metallic
/// material keeps its regular PBR response. Other renderers use the base material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceDetail {
    #[default]
    Standard,
    Foliage,
    Bark,
    WeatheredStone,
    Soil,
    /// Shaded by the application, which is given the number: see
    /// `LitRenderer::set_surface_shader`. Without such a shader it looks like `Standard`.
    App(u8),
}
impl SurfaceDetail {
    /// What the shaders read, negated, in place of the metalness.
    pub fn code(self) -> f32 {
        match self {
            Self::Standard => 0.,
            Self::Foliage => 1.,
            Self::Bark => 2.,
            Self::WeatheredStone => 3.,
            Self::Soil => 4.,
            Self::App(id) => 16. + f32::from(id),
        }
    }
}

/// The last number of the row is `roughness + 2 * environment`, negative for an object that
/// casts no contact shadows. A row written by hand names environment 0.
impl Instance {
    pub fn set_environment(&mut self, environment: u8) {
        let stored = self.roughness() + 2. * f32::from(environment.min(MAX_ENVIRONMENTS - 1));
        self.emission_roughness[3] = stored.copysign(self.emission_roughness[3]);
    }

    pub fn environment(&self) -> u8 {
        (self.emission_roughness[3].abs() * 0.5) as u8
    }

    pub fn roughness(&self) -> f32 {
        self.emission_roughness[3].abs() % 2.
    }
}
