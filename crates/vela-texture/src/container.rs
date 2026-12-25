//! Native KTX2, without a transcoder. Expects assets baked for the target
//! device, with top-left origin and identity swizzle. No runtime color conversion.
use crate::{Extent3d, MipLayout, TextureError, TextureLayout, formats::native_format};
pub use ktx2;
use ktx2::Reader;

/// Key of the light a full texel stands for, as decimal text.
pub const LIGHT_RANGE_KEY: &str = "VelaLightRange";

pub struct Ktx2<'a> {
    pub reader: Reader<&'a [u8]>,
    pub layout: TextureLayout,
}

/// Read the container of a 2D texture or array in any format, with the origin at the top
/// left and channels in their places. A broken descriptor is an error, not a panic.
pub fn open(bytes: &[u8]) -> Result<Reader<&[u8]>, TextureError> {
    // ktx2 0.5 decodes each dimension as NonZeroU8(raw + 1). Reject
    // 256 before entering its parser, including in later basic blocks.
    let (header, _) = bytes
        .split_first_chunk::<{ ktx2::Header::LENGTH }>()
        .ok_or(TextureError::InvalidSize)?;
    let index = ktx2::Header::from_bytes(header)
        .map_err(TextureError::Container)?
        .index;
    let mut blocks = bytes
        .get(index.dfd_byte_offset as usize..)
        .and_then(|b| b.get(..index.dfd_byte_length as usize))
        .and_then(|b| b.get(4..))
        .ok_or(TextureError::InvalidSize)?;
    while !blocks.is_empty() {
        let (head, _) = blocks
            .split_first_chunk::<8>()
            .ok_or(TextureError::InvalidSize)?;
        let size = usize::from(u16::from_le_bytes([head[6], head[7]]));
        if size < 8 || size > blocks.len() {
            return Err(TextureError::InvalidSize);
        }
        if head[..6] == [0, 0, 0, 0, 2, 0]
            && blocks[..size]
                .get(12..16)
                .is_none_or(|dims| dims.contains(&255))
        {
            return Err(TextureError::UnsupportedContainer);
        }
        blocks = &blocks[size..];
    }
    let reader = Reader::new(bytes).map_err(TextureError::Container)?;
    let h = reader.header();
    if h.pixel_depth != 0 || h.face_count != 1 {
        return Err(TextureError::UnsupportedContainer);
    }
    for (key, value) in reader.key_value_data() {
        let value = value.strip_suffix(&[0]).unwrap_or(value);
        if (key == "KTXorientation" && value != b"rd") || (key == "KTXswizzle" && value != b"rgba")
        {
            return Err(TextureError::UnsupportedContainer);
        }
    }
    Ok(reader)
}

impl<'a> Ktx2<'a> {
    /// Validate the entire level index against the actual GPU block layout
    /// before allocating either a texture or decompression scratch.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, TextureError> {
        let reader = open(bytes)?;
        let h = reader.header();
        let layout = TextureLayout {
            format: native_format(h.format)?,
            size: Extent3d {
                width: h.pixel_width,
                height: h.pixel_height,
                depth_or_array_layers: h.layer_count.max(1),
            },
            mip_count: h.level_count.max(1),
        };
        match h.supercompression_scheme {
            None => (),
            #[cfg(feature = "zstd")]
            Some(ktx2::SupercompressionScheme::Zstandard) => (),
            Some(other) => return Err(TextureError::UnsupportedCompression(other)),
        }
        for (mip, level) in (0..layout.mip_count).zip(reader.levels()) {
            let info = layout.level(mip)?;
            info.check(level.uncompressed_byte_length)?;
            if h.supercompression_scheme.is_none() {
                info.check(level.data.len() as u64)?;
            }
        }
        Ok(Self { reader, layout })
    }

    /// For light stored as a square root: `light = range * texel²`, squared after
    /// filtering. `None` when the texels are the light itself.
    pub fn light_range(&self) -> Option<f32> {
        self.reader
            .key_value_data()
            .find(|(key, _)| *key == LIGHT_RANGE_KEY)
            .and_then(|(_, value)| std::str::from_utf8(value).ok())
            .and_then(|text| text.trim_end_matches('\0').parse().ok())
            .filter(|range: &f32| range.is_finite() && *range > 0.)
    }

    /// Borrow native bytes directly. For Zstd, bound scratch to the largest
    /// mip and reuse it for all smaller levels. `budget` limits decoded mip bytes.
    pub fn visit(
        &self,
        budget: usize,
        mut consume: impl FnMut(MipLayout, &[u8]),
    ) -> Result<(), TextureError> {
        let largest = self.layout.level(0)?.bytes;
        if largest > budget {
            return Err(TextureError::InvalidSize);
        }
        #[cfg(feature = "zstd")]
        let mut scratch = self.reader.header().supercompression_scheme.map(|_| {
            let mut decoder = ruzstd::decoding::FrameDecoder::new();
            decoder.set_max_window_size(decoder.max_window_size().min(budget as u64));
            (decoder, vec![0u8; largest])
        });
        for (mip, level) in (0..self.layout.mip_count).zip(self.reader.levels()) {
            let info = self.layout.level(mip)?;
            #[cfg(feature = "zstd")]
            if let Some((decoder, output)) = &mut scratch {
                let dst = &mut output[..info.bytes];
                let len = decoder
                    .decode_all(level.data, dst)
                    .map_err(|_| TextureError::InvalidZstd(mip))?;
                info.check(len as u64)?;
                consume(info, dst);
                continue;
            }
            consume(info, level.data);
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        budget: usize,
    ) -> Result<crate::Texture, TextureError> {
        if self.layout.level(0)?.bytes > budget {
            return Err(TextureError::InvalidSize);
        }
        let texture = crate::Texture::allocate(device, self.layout)?;
        self.visit(budget, |info, data| texture.write(queue, info, data))?;
        Ok(texture)
    }
}
