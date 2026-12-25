//! Write textures in native formats for [`crate::Ktx2`] to read.
use crate::{
    TextureError, TextureLayout,
    container::LIGHT_RANGE_KEY,
    formats::{enabled, vk_format},
};
use ktx2::{Header, Index, LevelIndex, dfd};

/// How [`write_ktx2`] stores the levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LevelCompression {
    /// As they are, for a server that compresses what it sends.
    #[default]
    None,
    #[cfg(feature = "zstd")]
    Zstd,
}

const WRITER: &str = "vela";

/// A KTX2 file of `levels`, the largest first, each with all layers of the array.
/// `light_range` is kept for [`crate::Ktx2::light_range`].
pub fn write_ktx2(
    layout: TextureLayout,
    levels: &[impl AsRef<[u8]>],
    light_range: Option<f32>,
    compression: LevelCompression,
) -> Result<Vec<u8>, TextureError> {
    let format = layout.format;
    if !enabled(format) {
        return Err(TextureError::UnsupportedFormat(format));
    }
    let vk = vk_format(format).ok_or(TextureError::UnsupportedFormat(format))?;
    if levels.len() != layout.mip_count as usize || levels.is_empty() {
        return Err(TextureError::InvalidMipCount);
    }
    for (mip, level) in (0..layout.mip_count).zip(levels) {
        layout.level(mip)?.check(level.as_ref().len() as u64)?;
    }
    let (basic, type_size) =
        dfd::Basic::from_format(vk).map_err(|_| TextureError::UnsupportedFormat(format))?;
    let block = dfd::Block::Basic(basic);
    let dfd_length = 4 + block.serialized_length();

    // Entries are sorted by key and end at four bytes.
    let mut pairs = Vec::with_capacity(96);
    let mut pair = |key: &str, value: &str| {
        let length = key.len() + value.len() + 2;
        pairs.extend_from_slice(&(length as u32).to_le_bytes());
        for text in [key, value] {
            pairs.extend_from_slice(text.as_bytes());
            pairs.push(0);
        }
        pairs.resize(pairs.len().next_multiple_of(4), 0);
    };
    pair("KTXorientation", "rd");
    pair("KTXwriter", WRITER);
    if let Some(range) = light_range {
        pair(LIGHT_RANGE_KEY, &range.to_string());
    }

    let (scheme, packed): (_, Vec<Vec<u8>>) = match compression {
        LevelCompression::None => (None, Vec::new()),
        #[cfg(feature = "zstd")]
        LevelCompression::Zstd => (
            Some(ktx2::SupercompressionScheme::Zstandard),
            levels
                .iter()
                .map(|level| {
                    // The only level the crate implements besides plain copies.
                    let effort = ruzstd::encoding::CompressionLevel::Fastest;
                    ruzstd::encoding::compress_to_vec(level.as_ref(), effort)
                })
                .collect(),
        ),
    };
    let stored = |mip: usize| {
        packed
            .get(mip)
            .map_or_else(|| levels[mip].as_ref(), Vec::as_slice)
    };
    let align = if scheme.is_some() {
        1
    } else {
        let block = format.block_copy_size(None).unwrap_or(4) as usize;
        block.next_multiple_of(4)
    };

    let dfd_offset = Header::LENGTH + LevelIndex::LENGTH * levels.len();
    let pairs_offset = dfd_offset + dfd_length;
    let mut end = pairs_offset + pairs.len();
    let mut index = vec![[0; LevelIndex::LENGTH]; levels.len()];
    let mut starts = vec![0; levels.len()];
    // The smallest level comes first, so that a part of the file is a small texture.
    for mip in (0..levels.len()).rev() {
        starts[mip] = end.next_multiple_of(align);
        end = starts[mip] + stored(mip).len();
        index[mip] = LevelIndex {
            byte_offset: starts[mip] as u64,
            byte_length: stored(mip).len() as u64,
            uncompressed_byte_length: levels[mip].as_ref().len() as u64,
        }
        .as_bytes();
    }
    let header = Header {
        format: Some(vk),
        type_size,
        pixel_width: layout.size.width,
        pixel_height: layout.size.height,
        pixel_depth: 0,
        layer_count: match layout.size.depth_or_array_layers {
            1 => 0,
            layers => layers,
        },
        face_count: 1,
        level_count: layout.mip_count,
        supercompression_scheme: scheme,
        index: Index {
            dfd_byte_offset: dfd_offset as u32,
            dfd_byte_length: dfd_length as u32,
            kvd_byte_offset: pairs_offset as u32,
            kvd_byte_length: pairs.len() as u32,
            sgd_byte_offset: 0,
            sgd_byte_length: 0,
        },
    };
    let mut out = Vec::with_capacity(end);
    out.extend_from_slice(&header.as_bytes());
    out.extend_from_slice(index.as_flattened());
    out.extend_from_slice(&(dfd_length as u32).to_le_bytes());
    out.extend_from_slice(&block.to_vec());
    out.extend_from_slice(&pairs);
    for mip in (0..levels.len()).rev() {
        out.resize(starts[mip], 0);
        out.extend_from_slice(stored(mip));
    }
    Ok(out)
}
