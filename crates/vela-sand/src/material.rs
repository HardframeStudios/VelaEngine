//! The exposed material shares one byte with its local shade. No material
//! buffer per cell, and no buried stratigraphy: the last deposit coats a column.
use glam::Vec3;

pub const MATERIALS: usize = 8;
pub const SHADE_BITS: u32 = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    #[default]
    Sand,
    Fine,
    Coarse,
    Gravel,
    Silt,
    Loam,
    Clay,
    Basalt,
}
impl Kind {
    pub const ALL: [Self; MATERIALS] = [
        Self::Sand,
        Self::Fine,
        Self::Coarse,
        Self::Gravel,
        Self::Silt,
        Self::Loam,
        Self::Clay,
        Self::Basalt,
    ];
    /// Pack a local shade (0..255, quantized to five bits) and material slot.
    pub const fn grain(self, shade: u8) -> u8 {
        ((self as u8) << SHADE_BITS) | (shade >> (u8::BITS - SHADE_BITS))
    }
    /// Change the mineral without changing the elevation or local shade.
    pub const fn coat(self, packed: i32) -> i32 {
        (packed & !((u8::MAX << SHADE_BITS) as i32)) | ((self as i32) << SHADE_BITS)
    }
    pub const fn of(grain: u8) -> Self {
        Self::ALL[(grain >> SHADE_BITS) as usize]
    }
}

/// Artist-tunable bulk approximations, not geotechnical measurements. The sand
/// sizes use USDA separates. For soil use the size of *aggregates* that break
/// away, not the much smaller constituent clay or silt particles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GranularMaterial {
    /// Inclusive diameter range in metres.
    pub diameter: [f32; 2],
    /// Static and flowing angles in degrees, before cohesion.
    pub repose: f32,
    pub sliding: f32,
    /// Extra stable step in aggregate diameters, limited to one grid pitch.
    /// Bonding also damps the spray at impact.
    pub cohesion: f32,
    /// Diffuse reflectance in linear RGB and relative crystal glint strength.
    pub albedo: Vec3,
    pub glint: f32,
}
impl GranularMaterial {
    pub const fn from_mm(
        mm: [f32; 2],
        angles: [f32; 2],
        cohesion: f32,
        albedo: [f32; 3],
        glint: f32,
    ) -> Self {
        Self {
            diameter: [mm[0] * 0.001, mm[1] * 0.001],
            repose: angles[0],
            sliding: angles[1],
            cohesion,
            albedo: Vec3::from_array(albedo),
            glint,
        }
    }
    pub fn valid(self) -> bool {
        let [min, max] = self.diameter;
        min.is_normal()
            && min > 0.
            && max >= min
            && max.is_finite()
            && self.sliding > 0.
            && self.sliding <= self.repose
            && self.repose < 90.
            && (0.0..=1.).contains(&self.cohesion)
            && self.albedo.is_finite()
            && self.glint.is_finite()
            && self.glint >= 0.
    }
    pub fn mean_diameter(self) -> f32 {
        (self.diameter[0] * 0.5) + (self.diameter[1] * 0.5)
    }
}
impl Default for GranularMaterial {
    fn default() -> Self {
        Self::from_mm([0.25, 0.5], [34., 29.], 0., [0.83, 0.355, 0.087], 1.)
    }
}

/// Each slot can be replaced independently, including while authoring a static patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mixture {
    pub materials: [GranularMaterial; MATERIALS],
}
impl Default for Mixture {
    fn default() -> Self {
        use GranularMaterial as M;
        Self {
            materials: [
                M::default(),
                M::from_mm([0.10, 0.25], [31., 26.], 0., [0.95, 0.69, 0.36], 0.58),
                M::from_mm([0.5, 1.0], [37., 32.], 0., [0.98, 0.56, 0.18], 1.18),
                M::from_mm([2., 5.], [41., 35.], 0., [0.39, 0.405, 0.42], 0.48),
                M::from_mm([0.06, 0.38], [36., 30.], 0.2, [0.46, 0.334, 0.207], 0.12),
                M::from_mm([0.4, 3.2], [39., 34.], 0.33, [0.155, 0.067, 0.031], 0.08),
                M::from_mm([1.2, 4.6], [42., 36.], 0.56, [0.65, 0.122, 0.039], 0.04),
                M::from_mm([0.5, 1.8], [38., 32.], 0., [0.065, 0.080, 0.098], 0.65),
            ],
        }
    }
}
impl std::ops::Index<Kind> for Mixture {
    type Output = GranularMaterial;
    fn index(&self, kind: Kind) -> &Self::Output {
        &self.materials[kind as usize]
    }
}
impl std::ops::IndexMut<Kind> for Mixture {
    fn index_mut(&mut self, kind: Kind) -> &mut Self::Output {
        &mut self.materials[kind as usize]
    }
}
