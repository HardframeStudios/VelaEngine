//! Which format a texture has on which device. The baker writes one file per profile and
//! the application picks a profile by the features of the device, before any download.
use crate::formats;
use wgpu_types::{AstcBlock, AstcChannel, Features, TextureFormat as T};

/// What the texels of a texture mean.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureRole {
    /// sRGB colour with linear alpha.
    #[default]
    Color,
    /// Linear channels that do not depend on each other, such as ORM.
    Data,
    /// Tangent space normals. Two channels in BC5, XYZ elsewhere.
    Normal,
    /// Linear light, never negative and not limited to one.
    Light,
}

/// Files made for one family of devices, the preferred one first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureProfile {
    /// Desktops: BC7, BC5 and BC6H.
    #[default]
    Bc,
    /// Apple and newer phones: ASTC 4×4 LDR.
    Astc,
    /// Older phones: ETC2.
    Etc2,
    /// Every device: RGBA8 and RGB9E5, four times the memory.
    Plain,
}

impl TextureProfile {
    pub const ALL: [Self; 4] = [Self::Bc, Self::Astc, Self::Etc2, Self::Plain];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Bc => "bc",
            Self::Astc => "astc",
            Self::Etc2 => "etc2",
            Self::Plain => "plain",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// `hall.ktx2` becomes `hall.bc.ktx2`.
    pub fn file_name(self, file: &str) -> String {
        match file.rsplit_once('.') {
            Some((stem, extension)) if !stem.is_empty() && !extension.contains('/') => {
                format!("{stem}.{}.{extension}", self.name())
            }
            _ => format!("{file}.{}", self.name()),
        }
    }

    pub const fn format(self, role: TextureRole) -> T {
        use TextureRole::{Color, Data, Light, Normal};
        const fn astc(channel: AstcChannel) -> T {
            T::Astc {
                block: AstcBlock::B4x4,
                channel,
            }
        }
        match (self, role) {
            (Self::Bc, Color) => T::Bc7RgbaUnormSrgb,
            (Self::Bc, Data) => T::Bc7RgbaUnorm,
            (Self::Bc, Normal) => T::Bc5RgUnorm,
            (Self::Bc, Light) => T::Bc6hRgbUfloat,
            (Self::Astc, Color) => astc(AstcChannel::UnormSrgb),
            // No browser offers ASTC HDR.
            (Self::Astc, Data | Normal | Light) => astc(AstcChannel::Unorm),
            (Self::Etc2, Color) => T::Etc2Rgba8UnormSrgb,
            (Self::Etc2, Data | Normal) => T::Etc2Rgba8Unorm,
            (Self::Etc2 | Self::Plain, Light) => T::Rgb9e5Ufloat,
            (Self::Plain, Color) => T::Rgba8UnormSrgb,
            (Self::Plain, Data | Normal) => T::Rgba8Unorm,
        }
    }

    /// Light in this profile is stored as `texel = sqrt(light / range)`, see
    /// [`crate::container::Ktx2::light_range`].
    pub const fn is_square_root(self, role: TextureRole) -> bool {
        matches!((self, role), (Self::Astc, TextureRole::Light))
    }

    /// Whether a device with `features` samples every role, and this build knows the formats.
    pub fn supports(self, features: Features, roles: &[TextureRole]) -> bool {
        roles
            .iter()
            .map(|&role| self.format(role))
            .all(|format| formats::enabled(format) && features.contains(format.required_features()))
    }

    /// The first profile of `baked` that works, in the order of [`Self::ALL`]. Ask with the
    /// features the device was created with: an adapter may offer more.
    pub fn choose(features: Features, roles: &[TextureRole], baked: &[Self]) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|p| baked.contains(p) && p.supports(features, roles))
    }
}
