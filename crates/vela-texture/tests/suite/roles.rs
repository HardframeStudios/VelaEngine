//! Which file a device takes, and the files themselves.
use vela_texture::TextureProfile as Profile;

#[cfg(all(
    feature = "rgba8",
    feature = "rgb9e5",
    feature = "bc5",
    feature = "bc6h",
    feature = "bc7",
    feature = "etc2",
    feature = "astc"
))]
#[test]
fn a_device_gets_the_first_profile_it_can_sample() {
    use vela_texture::TextureRole as Role;
    use wgpu_types::Features;
    const ALL_ROLES: [Role; 4] = [Role::Color, Role::Data, Role::Normal, Role::Light];
    let bc = Features::TEXTURE_COMPRESSION_BC;
    let astc = Features::TEXTURE_COMPRESSION_ASTC;
    let etc2 = Features::TEXTURE_COMPRESSION_ETC2;
    let choose = |features, baked: &[Profile]| Profile::choose(features, &ALL_ROLES, baked);
    for (features, expected) in [
        (bc, Profile::Bc),
        (astc | etc2, Profile::Astc),
        (etc2, Profile::Etc2),
        (bc | astc | etc2, Profile::Bc),
        (Features::empty(), Profile::Plain),
    ] {
        assert_eq!(choose(features, &Profile::ALL), Some(expected));
    }
    // What was not baked is not an answer.
    let few = [Profile::Plain, Profile::Astc];
    assert_eq!(choose(bc, &few), Some(Profile::Plain));
    assert_eq!(choose(etc2, &[Profile::Bc]), None);
}

#[test]
fn names_tell_the_profiles_apart() {
    for profile in Profile::ALL {
        assert_eq!(Profile::from_name(profile.name()), Some(profile));
        let name = profile.file_name("maps/hall.ktx2");
        assert_eq!(name, format!("maps/hall.{}.ktx2", profile.name()));
    }
    assert_eq!(Profile::from_name("pvrtc"), None);
}

#[cfg(all(
    feature = "ktx2-write",
    feature = "zstd",
    feature = "rgba8",
    feature = "bc7"
))]
#[test]
fn a_written_file_reads_back_and_wrong_levels_are_refused() -> Result<(), vela_texture::TextureError>
{
    use vela_texture::{
        Extent3d, Ktx2, LevelCompression, TextureError, TextureFormat, TextureLayout, write_ktx2,
    };
    for (format, texel) in [
        (TextureFormat::Rgba8UnormSrgb, 4),
        (TextureFormat::Bc7RgbaUnorm, 16),
    ] {
        let layout = TextureLayout {
            size: Extent3d {
                width: 20,
                height: 12,
                depth_or_array_layers: 3,
            },
            format,
            mip_count: 5,
        };
        let levels = (0..5)
            .map(|mip| {
                let bytes = layout.level(mip)?.bytes;
                assert_eq!(bytes % (texel * 3), 0);
                Ok((0..bytes).map(|i| (i * 7 + mip as usize) as u8).collect())
            })
            .collect::<Result<Vec<Vec<u8>>, TextureError>>()?;
        for compression in [LevelCompression::None, LevelCompression::Zstd] {
            let file = write_ktx2(layout, &levels, Some(12.5), compression)?;
            let back = Ktx2::parse(&file)?;
            assert_eq!(back.layout, layout);
            assert_eq!(back.light_range(), Some(12.5));
            let mut found = Vec::with_capacity(5);
            back.visit(1 << 20, |_, level| found.push(level.to_vec()))?;
            assert_eq!(found, levels);
            assert!(write_ktx2(layout, &levels[1..], None, compression).is_err());
        }
    }
    Ok(())
}
