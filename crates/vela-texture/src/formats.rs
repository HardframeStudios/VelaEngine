//! One list drives raw upload validation, KTX2 import and device negotiation.
//! Linear and sRGB views belong to the same storage-format feature.
#[cfg(any(feature = "astc", feature = "astc-hdr"))]
use wgpu_types::{AstcBlock::B4x4, AstcChannel};
use wgpu_types::{Features, TextureFormat as T};

macro_rules! formats {
    ($($feature:literal, $capability:expr => { $($vk:ident: $gpu:expr),+ $(,)? }),+ $(,)?) => {
        pub const DEVICE_FEATURES: Features = {
            let caps = Features::empty();
            $(#[cfg(feature = $feature)] let caps = caps.union($capability);)+
            caps
        };

        pub const FORMATS: &[T] = &[
            $($(#[cfg(feature = $feature)] $gpu,)+)+
        ];

        #[cfg(feature = "ktx2")]
        pub fn native_format(format: Option<ktx2::Format>) -> Result<T, crate::TextureError> {
            match format {
                $($(#[cfg(feature = $feature)] Some(ktx2::Format::$vk) => Ok($gpu),)+)+
                _ => Err(crate::TextureError::UnsupportedVkFormat(format)),
            }
        }

        #[cfg(feature = "ktx2")]
        pub const VK_FORMATS: &[(T, ktx2::Format)] = &[
            $($(#[cfg(feature = $feature)] ($gpu, ktx2::Format::$vk),)+)+
        ];
    };
}

formats! {
    "rgba8", Features::empty() => {
        R8G8B8A8_UNORM: T::Rgba8Unorm, R8G8B8A8_SRGB: T::Rgba8UnormSrgb,
    },
    "r8", Features::empty() => { R8_UNORM: T::R8Unorm },
    "rg8", Features::empty() => { R8G8_UNORM: T::Rg8Unorm },
    "r16", Features::TEXTURE_FORMAT_16BIT_NORM => { R16_UNORM: T::R16Unorm },
    "rgba16f", Features::empty() => { R16G16B16A16_SFLOAT: T::Rgba16Float },
    "rgb9e5", Features::empty() => { E5B9G9R9_UFLOAT_PACK32: T::Rgb9e5Ufloat },
    "bc1", Features::TEXTURE_COMPRESSION_BC => {
        BC1_RGBA_UNORM_BLOCK: T::Bc1RgbaUnorm, BC1_RGBA_SRGB_BLOCK: T::Bc1RgbaUnormSrgb,
    },
    "bc4", Features::TEXTURE_COMPRESSION_BC => { BC4_UNORM_BLOCK: T::Bc4RUnorm },
    "bc5", Features::TEXTURE_COMPRESSION_BC => { BC5_UNORM_BLOCK: T::Bc5RgUnorm },
    "bc6h", Features::TEXTURE_COMPRESSION_BC => {
        BC6H_UFLOAT_BLOCK: T::Bc6hRgbUfloat, BC6H_SFLOAT_BLOCK: T::Bc6hRgbFloat,
    },
    "bc7", Features::TEXTURE_COMPRESSION_BC => {
        BC7_UNORM_BLOCK: T::Bc7RgbaUnorm, BC7_SRGB_BLOCK: T::Bc7RgbaUnormSrgb,
    },
    "etc2", Features::TEXTURE_COMPRESSION_ETC2 => {
        ETC2_R8G8B8_UNORM_BLOCK: T::Etc2Rgb8Unorm, ETC2_R8G8B8_SRGB_BLOCK: T::Etc2Rgb8UnormSrgb,
        ETC2_R8G8B8A8_UNORM_BLOCK: T::Etc2Rgba8Unorm, ETC2_R8G8B8A8_SRGB_BLOCK: T::Etc2Rgba8UnormSrgb,
    },
    "astc", Features::TEXTURE_COMPRESSION_ASTC => {
        ASTC_4x4_UNORM_BLOCK: T::Astc { block: B4x4, channel: AstcChannel::Unorm },
        ASTC_4x4_SRGB_BLOCK: T::Astc { block: B4x4, channel: AstcChannel::UnormSrgb },
    },
    "astc-hdr", Features::TEXTURE_COMPRESSION_ASTC_HDR => {
        ASTC_4x4_SFLOAT_BLOCK: T::Astc { block: B4x4, channel: AstcChannel::Hdr },
    },
}

#[inline]
pub fn enabled(format: T) -> bool {
    FORMATS.contains(&format)
}

/// The other way round from [`native_format`].
#[cfg(feature = "ktx2")]
pub fn vk_format(format: T) -> Option<ktx2::Format> {
    VK_FORMATS
        .iter()
        .find_map(|&(gpu, vk)| (gpu == format).then_some(vk))
}
