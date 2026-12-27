//! Filterable 2D textures and arrays. Each mip contains all layers, tightly
//! packed, in layer order. RGB transfer is determined by the format, not the slot.

use wgpu_types::TextureDimension;
pub use wgpu_types::{Extent3d, TextureFormat};

pub mod formats;
pub mod roles;
pub use roles::{TextureProfile, TextureRole};

#[cfg(feature = "encode-bc")]
pub mod encode;
#[cfg(feature = "mips")]
pub mod lanes;
#[cfg(feature = "mips")]
pub mod mip_kernels;
#[cfg(feature = "mips")]
pub mod mips;
#[cfg(feature = "pbr")]
pub mod pbr;

#[cfg(feature = "pbr")]
pub use pbr::{MaterialTable, PbrMaterial, pack_orm, pack_ormh};

#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "render-target")]
pub use gpu::RenderableArrayOptions;
#[cfg(feature = "gpu")]
pub use gpu::{SamplerCache, SamplerConfig, SamplerKey, Texture};
#[cfg(feature = "ktx2")]
pub mod container;
#[cfg(feature = "ktx2")]
pub use container::Ktx2;
#[cfg(feature = "ktx2-write")]
pub mod ktx2_write;
#[cfg(feature = "ktx2-write")]
pub use ktx2_write::{LevelCompression, write_ktx2};

/// How the maps of a material go on where a texture coordinate leaves `0..1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Wrap {
    #[default]
    Repeat,
    /// Every other copy is a mirror image, so the edges meet.
    Mirror,
    /// The last texel goes on for ever.
    Clamp,
}

impl Wrap {
    pub const ALL: [Self; 3] = [Self::Repeat, Self::Mirror, Self::Clamp];

    /// The place in [`Self::ALL`], as material records and `.vela` files keep it.
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Self::ALL.get(usize::from(code)).copied()
    }
}

/// How a material reads the alpha of its base map.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlphaMode {
    #[default]
    Opaque,
    /// Keep coverage >= cutoff, including in the shadow map.
    Mask(f32),
    /// Straight source alpha, sorted by instance center. No depth or shadow writes.
    /// Opacity fades the whole surface, reflection and all, as glTF describes it.
    Blend,
    /// Like [`Self::Blend`], but opacity is that of the body: what a dielectric reflects
    /// stays whole however clear it is, and hides what is behind. The reflection of a metal
    /// is its colour and fades. The alpha of the map still removes everything. Only
    /// `LightingPipeline` tells the two apart.
    Glass,
}

impl AlphaMode {
    /// Drawn after the opaque surfaces, over what is behind.
    pub fn blends(self) -> bool {
        matches!(self, Self::Blend | Self::Glass)
    }
}

#[derive(Debug)]
pub enum TextureError {
    Read(std::io::ErrorKind),
    InvalidSize,
    InvalidMipCount,
    UnalignedBase,
    UnsupportedFormat(TextureFormat),
    LevelSize {
        mip: u32,
        expected: usize,
        actual: u64,
    },
    #[cfg(feature = "ktx2")]
    Container(ktx2::ParseError),
    #[cfg(feature = "ktx2")]
    UnsupportedContainer,
    #[cfg(feature = "ktx2")]
    UnsupportedVkFormat(Option<ktx2::Format>),
    #[cfg(feature = "ktx2")]
    UnsupportedCompression(ktx2::SupercompressionScheme),
    #[cfg(feature = "zstd")]
    InvalidZstd(u32),
}

impl std::fmt::Display for TextureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "texture error: {self:?}")
    }
}
impl std::error::Error for TextureError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureLayout {
    pub size: Extent3d,
    pub format: TextureFormat,
    pub mip_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipLayout {
    pub mip: u32,
    /// Copy extent rounded out to whole blocks, even for the 1x1 mip.
    pub physical: Extent3d,
    pub bytes_per_row: u32,
    pub rows_per_image: u32,
    pub bytes: usize,
}

impl TextureLayout {
    /// WebGPU requires block-aligned base dimensions, but not aligned mip tails.
    pub fn level(self, mip: u32) -> Result<MipLayout, TextureError> {
        let Self {
            size,
            format,
            mip_count,
        } = self;
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return Err(TextureError::InvalidSize);
        }
        if mip >= mip_count || mip_count > size.max_mips(TextureDimension::D2) {
            return Err(TextureError::InvalidMipCount);
        }
        if !formats::enabled(format) {
            return Err(TextureError::UnsupportedFormat(format));
        }
        let block = format
            .block_copy_size(None)
            .ok_or(TextureError::UnsupportedFormat(format))?;
        let (bw, bh) = format.block_dimensions();
        if !size.width.is_multiple_of(bw) || !size.height.is_multiple_of(bh) {
            return Err(TextureError::UnalignedBase);
        }
        let physical = size
            .mip_level_size(mip, TextureDimension::D2)
            .physical_size(format);
        let bytes_per_row = (physical.width / bw)
            .checked_mul(block)
            .ok_or(TextureError::InvalidSize)?;
        let rows_per_image = physical.height / bh;
        let bytes = (bytes_per_row as usize)
            .checked_mul(rows_per_image as usize)
            .and_then(|n| n.checked_mul(size.depth_or_array_layers as usize))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(TextureError::InvalidSize)?;
        Ok(MipLayout {
            mip,
            physical,
            bytes_per_row,
            rows_per_image,
            bytes,
        })
    }
}

impl MipLayout {
    pub fn check(self, actual: u64) -> Result<(), TextureError> {
        if actual != self.bytes as u64 {
            return Err(TextureError::LevelSize {
                mip: self.mip,
                expected: self.bytes,
                actual,
            });
        }
        Ok(())
    }
}
