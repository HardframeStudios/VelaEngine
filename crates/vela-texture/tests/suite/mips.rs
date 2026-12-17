use vela_texture::{Extent3d, TextureError, TextureFormat, TextureLayout};

#[test]
fn only_selected_formats_are_available() {
    use vela_texture::formats::{DEVICE_FEATURES, FORMATS, enabled};
    use wgpu_types::{AstcBlock, AstcChannel, Features};
    let mut caps = Features::empty();
    for &format in FORMATS {
        caps |= format.required_features();
    }
    assert_eq!(caps, DEVICE_FEATURES);
    for (format, selected) in [
        (TextureFormat::Rgba8UnormSrgb, cfg!(feature = "rgba8")),
        (TextureFormat::R8Unorm, cfg!(feature = "r8")),
        (TextureFormat::Rg8Unorm, cfg!(feature = "rg8")),
        (TextureFormat::R16Unorm, cfg!(feature = "r16")),
        (TextureFormat::Rgba16Float, cfg!(feature = "rgba16f")),
        (TextureFormat::Rgb9e5Ufloat, cfg!(feature = "rgb9e5")),
        (TextureFormat::Bc4RUnorm, cfg!(feature = "bc4")),
        (TextureFormat::Bc5RgUnorm, cfg!(feature = "bc5")),
        (TextureFormat::Bc6hRgbUfloat, cfg!(feature = "bc6h")),
        (TextureFormat::Bc7RgbaUnorm, cfg!(feature = "bc7")),
        (TextureFormat::Etc2Rgba8Unorm, cfg!(feature = "etc2")),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Unorm,
            },
            cfg!(feature = "astc"),
        ),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Hdr,
            },
            cfg!(feature = "astc-hdr"),
        ),
    ] {
        assert_eq!(enabled(format), selected);
        let layout = TextureLayout {
            format,
            size: Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_count: 1,
        };
        assert_eq!(layout.level(0).is_ok(), selected);
        if !selected {
            assert!(matches!(
                layout.level(0),
                Err(TextureError::UnsupportedFormat(_))
            ));
        }
    }
    #[cfg(feature = "ktx2")]
    {
        use vela_texture::{container::ktx2::Format, formats::native_format};
        assert_eq!(
            native_format(Some(Format::BC7_SRGB_BLOCK)).is_ok(),
            cfg!(feature = "bc7")
        );
        assert_eq!(
            native_format(Some(Format::R8G8B8A8_UNORM)).is_ok(),
            cfg!(feature = "rgba8")
        );
    }
}

#[cfg(feature = "bc7")]
#[test]
fn block_tails_keep_all_layers_and_reject_invalid_sizes() -> Result<(), TextureError> {
    let mut layout = TextureLayout {
        size: Extent3d {
            width: 12,
            height: 8,
            depth_or_array_layers: 3,
        },
        format: TextureFormat::Bc7RgbaUnormSrgb,
        mip_count: 4,
    };
    for (mip, bytes) in (0..4).zip([288, 96, 48, 48]) {
        let info = layout.level(mip)?;
        assert_eq!(info.bytes, bytes);
        assert_eq!(info.physical.depth_or_array_layers, 3);
        assert!(info.check(bytes as u64 - 1).is_err());
    }
    assert!(layout.level(4).is_err());
    layout.mip_count = 5;
    assert!(layout.level(0).is_err());
    layout.mip_count = 1;
    layout.size.width = 11;
    assert!(matches!(layout.level(0), Err(TextureError::UnalignedBase)));
    layout.size.width = u32::MAX - 3;
    assert!(layout.level(0).is_err());
    layout.size.width = 0;
    assert!(layout.level(0).is_err());
    Ok(())
}

#[cfg(all(feature = "ktx2", feature = "rgba8"))]
mod container {
    use super::*;
    use vela_texture::{
        Ktx2,
        container::ktx2::{self, Format, Header, Index, LevelIndex, SupercompressionScheme, dfd},
    };

    pub fn image(
        payload: &[u8],
        scheme: Option<SupercompressionScheme>,
    ) -> Result<Vec<u8>, String> {
        let format = Format::R8G8B8A8_SRGB;
        let (basic, type_size) = dfd::Basic::from_format(format).map_err(|e| format!("{e:?}"))?;
        let block = dfd::Block::Basic(basic);
        let length = 4 + block.serialized_length();
        let header = Header {
            format: Some(format),
            type_size,
            pixel_width: 1,
            pixel_height: 1,
            pixel_depth: 0,
            layer_count: 0,
            face_count: 1,
            level_count: 1,
            supercompression_scheme: scheme,
            index: Index {
                dfd_byte_offset: 104,
                dfd_byte_length: length as u32,
                kvd_byte_offset: 0,
                kvd_byte_length: 0,
                sgd_byte_offset: 0,
                sgd_byte_length: 0,
            },
        };
        let offset = 104 + length;
        let level = LevelIndex {
            byte_offset: offset as u64,
            byte_length: payload.len() as u64,
            uncompressed_byte_length: 4,
        };
        let mut bytes = vec![0; offset + payload.len()];
        bytes[..80].copy_from_slice(&header.as_bytes());
        bytes[80..104].copy_from_slice(&level.as_bytes());
        bytes[104..108].copy_from_slice(&(length as u32).to_le_bytes());
        block.to_bytes(&mut bytes[108..offset]);
        bytes[offset..].copy_from_slice(payload);
        Ok(bytes)
    }

    #[test]
    fn native_ktx_borrows_validated_bytes() -> Result<(), Box<dyn std::error::Error>> {
        let mut bytes = image(&[2, 3, 4, 5], None)?;
        let ktx = Ktx2::parse(&bytes)?;
        assert_eq!(ktx.layout.format, TextureFormat::Rgba8UnormSrgb);
        assert!(ktx.visit(3, |_, _| {}).is_err());
        let mut seen = false;
        ktx.visit(4, |_, data| {
            seen = true;
            assert_eq!(data.as_ptr(), bytes[bytes.len() - 4..].as_ptr());
        })?;
        assert!(seen);
        assert!(Ktx2::parse(&bytes[..bytes.len() - 1]).is_err());
        bytes[12..16].fill(0);
        assert!(matches!(
            Ktx2::parse(&bytes),
            Err(TextureError::UnsupportedVkFormat(None))
        ));
        #[cfg(not(feature = "zstd"))]
        assert!(matches!(
            Ktx2::parse(&image(&[0], Some(SupercompressionScheme::Zstandard))?),
            Err(TextureError::UnsupportedCompression(_))
        ));
        let short = image(&[2, 3, 4], None)?;
        assert!(matches!(
            Ktx2::parse(&short),
            Err(TextureError::LevelSize { .. })
        ));
        assert!(matches!(
            Ktx2::parse(&image(&[0], Some(ktx2::SupercompressionScheme::ZLIB))?),
            Err(TextureError::UnsupportedCompression(_))
        ));
        Ok(())
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_level_is_bounded_and_exact() -> Result<(), Box<dyn std::error::Error>> {
        // Single-segment Zstandard frame containing one 4-byte raw block.
        let mut bytes = image(
            &[0x28, 0xb5, 0x2f, 0xfd, 0x20, 4, 0x21, 0, 0, 2, 3, 4, 5],
            Some(SupercompressionScheme::Zstandard),
        )?;
        let mut pixel = [0; 4];
        Ktx2::parse(&bytes)?.visit(4, |_, data| pixel.copy_from_slice(data))?;
        assert_eq!(pixel, [2, 3, 4, 5]);
        let start = bytes.len() - 13;
        bytes[start] = 0;
        assert!(Ktx2::parse(&bytes)?.visit(4, |_, _| {}).is_err());
        Ok(())
    }
}
