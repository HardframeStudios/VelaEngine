//! KTX2 textures and light maps in the formats of each profile.
//!
//! `fixtures/make_textures.py` makes the files with the tools of Basis Universal and
//! Khronos from the formulas below. The hashes are those of the C++ transcoder.
use anyhow::{Context, Result, ensure};
use basisu::TargetFormat;
use texture_compressor::{Format, decode_bc6h};
use vela::asset::{Asset, Profile, Slot};
use vela_bake::{
    Bake, BakeOptions,
    basis::{BasisTexture, from_half},
    ktx2::{
        Ktx2Options, LevelCompression, NativeTexture, TextureProfile, TextureRole, convert,
        open_slot,
    },
    light_map::{LightLevels, LightOptions, pack_rgb9e5, unpack_rgb9e5},
};
use vela_texture::{Ktx2, TextureFormat};

const COLOR: &[u8] = include_bytes!("../fixtures/color-etc1s.ktx2");
const COLOR_UASTC: &[u8] = include_bytes!("../fixtures/color-uastc.ktx2");
const COLOR_RGBA8: &[u8] = include_bytes!("../fixtures/color-rgba8.ktx2");
const ORM: &[u8] = include_bytes!("../fixtures/orm-etc1s.ktx2");
const NORMAL: &[u8] = include_bytes!("../fixtures/normal-uastc.ktx2");
const NORMAL_XY: &[u8] = include_bytes!("../fixtures/normal-xy-etc1s.ktx2");
const LIGHT: &[u8] = include_bytes!("../fixtures/light-6x6i.ktx2");
const LIGHT_4X4: &[u8] = include_bytes!("../fixtures/light-4x4.ktx2");
const SIDE: usize = 32;
const LIMIT: usize = 1 << 20;

fn color(layer: usize, x: usize, y: usize) -> [u8; 4] {
    let checker = (x / 8 + y / 8) % 2 == 1;
    match layer {
        0 => [x * 8, y * 8, 128, 255 - x * 4],
        _ => [200, x * 8, y * 4, if checker { 255 } else { 0 }],
    }
    .map(|c| c as u8)
}

fn orm(_: usize, x: usize, y: usize) -> [u8; 4] {
    let metal = if x >= 16 { 255 } else { 0 };
    [255 - x * 4, 64 + y * 4, metal, 255].map(|c| c as u8)
}

fn normal(_: usize, x: usize, y: usize) -> [u8; 4] {
    let (nx, ny) = ((x as i32 - 16) * 5, (y as i32 - 16) * 5);
    let nz = (127 * 127 - nx * nx - ny * ny).isqrt();
    [128 + nx, 128 + ny, 128 + nz, 255].map(|c| c as u8)
}

fn light(x: usize, y: usize) -> [f32; 3] {
    let r = (1. + (x % 4) as f32 / 4.) * 2f32.powi(x as i32 / 4 - 4) * (1 + y / 16) as f32;
    [r, r / 2., r / 4.]
}

fn options(profile: TextureProfile, role: TextureRole) -> Ktx2Options {
    Ktx2Options {
        profile,
        role: Some(role),
        max_decompressed_size: LIMIT,
        ..Ktx2Options::default()
    }
}

fn hash(levels: &[Vec<u8>]) -> u64 {
    levels
        .iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// Root of the mean square difference over all channels.
fn error(rgba: &[u8], source: impl Fn(usize, usize, usize) -> [u8; 4]) -> f64 {
    let texels = rgba.as_chunks::<4>().0;
    let sum: f64 = (texels.iter().enumerate())
        .flat_map(|(i, p)| {
            let want = source(i / (SIDE * SIDE), i % SIDE, i / SIDE % SIDE);
            p.map(f64::from).into_iter().zip(want.map(f64::from))
        })
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    (sum / rgba.len() as f64).sqrt()
}

/// One channel of a BC5 block.
fn bc4(block: &[u8], k: usize) -> f32 {
    let (a, b) = (f32::from(block[0]), f32::from(block[1]));
    let bits = block[2..8]
        .iter()
        .rev()
        .fold(0u64, |v, &b| v << 8 | u64::from(b));
    match (bits >> (3 * k) & 7) as f32 {
        0. => a,
        1. => b,
        i if a > b => (a * (8. - i) + b * (i - 1.)) / 7.,
        6. => 0.,
        7. => 255.,
        i => (a * (6. - i) + b * (i - 1.)) / 5.,
    }
}

#[test]
fn blocks_match_the_reference_transcoder() -> Result<()> {
    const LDR: [TargetFormat; 4] = [
        TargetFormat::Rgba32,
        TargetFormat::Bc7Rgba,
        TargetFormat::Astc4x4Rgba,
        TargetFormat::Etc2Rgba,
    ];
    let files: [(&str, &[u8], [u64; 4]); 5] = [
        (
            "color-etc1s",
            COLOR,
            [
                0x71960176b8cd6da9,
                0x6ff29e432166cb27,
                0x1cd5a3cac6d38433,
                0x84b22a93f4cda57f,
            ],
        ),
        (
            "color-uastc",
            COLOR_UASTC,
            [
                0x52bcae928370acf0,
                0x25a293504ee5f355,
                0xe993c721c3aeccb0,
                0xeb1d5ae1e343dceb,
            ],
        ),
        (
            "orm-etc1s",
            ORM,
            [
                0x5be9be9f8442c014,
                0x0d5684560c1eee44,
                0xa85180dc8077aeb4,
                0x29836169df145ac2,
            ],
        ),
        (
            "normal-uastc",
            NORMAL,
            [
                0x748d9453c675b8e6,
                0x622d0ff08d434ca4,
                0xbaa8b30fe02d92b8,
                0x9301305d5a39e75a,
            ],
        ),
        (
            "normal-xy-etc1s",
            NORMAL_XY,
            [
                0x759da0349aab9f91,
                0x1d280b831fab4710,
                0x236945c2113457f5,
                0xa6a5f2228ebcfbf9,
            ],
        ),
    ];
    for (name, bytes, expected) in files {
        let texture = BasisTexture::open(bytes, LIMIT)?;
        for (target, expected) in LDR.into_iter().zip(expected) {
            let found = hash(&texture.levels(target)?);
            ensure!(found == expected, "{name} as {target:?}: {found:#x}");
        }
    }
    for (bytes, expected) in [(LIGHT, 0x65871641300a6f77), (LIGHT_4X4, 0xddd0bc0311a1fe27)] {
        let levels = BasisTexture::open(bytes, LIMIT)?.levels(TargetFormat::Rgb9e5)?;
        assert_eq!(hash(&levels), expected);
    }
    Ok(())
}

#[test]
fn every_profile_keeps_layers_mips_and_transfer() -> Result<()> {
    use TextureRole::{Color, Data, Normal};
    for profile in TextureProfile::ALL {
        for (bytes, role, layers) in [
            (COLOR, Color, 2),
            (COLOR_UASTC, Color, 1),
            (ORM, Data, 1),
            (NORMAL, Normal, 1),
        ] {
            let texture = convert(bytes, &options(profile, role))?;
            assert_eq!(texture.layout.format, profile.format(role));
            assert_eq!(texture.layout.format.is_srgb(), role == Color);
            assert_eq!(texture.layout.size.depth_or_array_layers, layers);
            assert_eq!(texture.layout.mip_count, 6);
            for compression in [LevelCompression::None, LevelCompression::Zstd] {
                let file = texture.write(compression)?;
                let back = Ktx2::parse(&file)?;
                assert_eq!(back.layout, texture.layout);
                let mut found = Vec::with_capacity(texture.bytes.len());
                back.visit(LIMIT, |_, level| found.extend_from_slice(level))?;
                assert_eq!(found, texture.bytes);
            }
        }
    }
    Ok(())
}

#[test]
fn colour_alpha_and_orm_stay_near_their_sources() -> Result<()> {
    let plain = |bytes, role| convert(bytes, &options(TextureProfile::Plain, role));
    let level = |texture: &NativeTexture| Ok::<_, anyhow::Error>(texture.levels()?[0].to_vec());
    // ETC1S has one tint for sixteen texels, so gradients across colours cost the most.
    let etc1s = error(&level(&plain(COLOR, TextureRole::Color)?)?, color);
    let uastc = error(&level(&plain(COLOR_UASTC, TextureRole::Color)?)?, color);
    let orm = error(&level(&plain(ORM, TextureRole::Data)?)?, orm);
    assert!(
        etc1s < 7. && uastc < 2.2 && orm < 3.2,
        "{etc1s} {uastc} {orm}"
    );

    // Alpha comes from a slice of its own: the second layer is a hard checker.
    let texture = plain(COLOR, TextureRole::Color)?;
    let checker = &texture.levels()?[0].as_chunks::<4>().0[SIDE * SIDE..];
    for (i, p) in checker.iter().enumerate() {
        assert!(p[3].abs_diff(color(1, i % SIDE, i / SIDE)[3]) < 8);
    }
    // The last mip is the mean of the metal half and the other one.
    let orm = plain(ORM, TextureRole::Data)?;
    let last = orm.levels()?[5];
    assert!(last[2].abs_diff(128) < 12, "{last:?}");
    Ok(())
}

#[test]
fn normals_turn_and_find_their_channels() -> Result<()> {
    let role = TextureRole::Normal;
    let flipped = |p: [u8; 4]| [p[0], 255 - p[1], p[2], p[3]];
    for (bytes, limit) in [(NORMAL, 1.5), (NORMAL_XY, 5.)] {
        for flip_y in [false, true] {
            let opts = Ktx2Options {
                flip_y,
                ..options(TextureProfile::Plain, role)
            };
            let texture = convert(bytes, &opts)?;
            let found = error(texture.levels()?[0], |l, x, y| {
                let texel = normal(l, x, y);
                if flip_y { flipped(texel) } else { texel }
            });
            assert!(found < limit, "{found}");

            let opts = Ktx2Options {
                profile: TextureProfile::Bc,
                ..opts
            };
            let texture = convert(bytes, &opts)?;
            assert_eq!(texture.layout.format, TextureFormat::Bc5RgUnorm);
            let blocks = texture.levels()?[0].as_chunks::<16>().0;
            for (i, block) in blocks.iter().enumerate() {
                for k in 0..16 {
                    let texel = normal(0, i % 8 * 4 + k % 4, i / 8 * 4 + k / 4);
                    let want = if flip_y { flipped(texel) } else { texel };
                    let found = [bc4(&block[..8], k), bc4(&block[8..], k)];
                    for (a, b) in found.into_iter().zip(want) {
                        assert!((a - f32::from(b)).abs() < 14., "{found:?} {want:?}");
                    }
                }
            }
        }
    }
    Ok(())
}

/// The light a device reads from level `mip`.
fn read_light(texture: &NativeTexture, mip: usize) -> Result<Vec<[f32; 3]>> {
    let level = texture.levels()?[mip];
    let w = SIDE >> mip;
    Ok(match texture.layout.format {
        TextureFormat::Rgb9e5Ufloat => (level.as_chunks::<4>().0.iter())
            .map(|&word| unpack_rgb9e5(u32::from_le_bytes(word)))
            .collect(),
        TextureFormat::Bc6hRgbUfloat => {
            let mut out = vec![[0.; 3]; w * w];
            for (i, block) in level.as_chunks::<16>().0.iter().enumerate() {
                for (k, texel) in decode_bc6h(block, Format::Bc6hUf16)?.iter().enumerate() {
                    let (x, y) = (i % (w / 4) * 4 + k % 4, i / (w / 4) * 4 + k / 4);
                    out[y * w + x] = texel.map(from_half);
                }
            }
            out
        }
        // Another decoder reads the blocks this crate wrote.
        TextureFormat::Astc { .. } => {
            let range = texture.light_range.context("range")?;
            let file = texture.write(LevelCompression::None)?;
            assert_eq!(Ktx2::parse(&file)?.light_range(), Some(range));
            let texels = BasisTexture::open(&file, LIMIT)?.levels(TargetFormat::Rgba32)?;
            (texels[mip].as_chunks::<4>().0.iter())
                .map(|&[r, g, b, a]| {
                    assert_eq!(a, 255);
                    [r, g, b].map(|c| range * (f32::from(c) / 255.).powi(2))
                })
                .collect()
        }
        other => anyhow::bail!("{other:?} is no light format"),
    })
}

#[test]
fn light_above_one_reaches_every_profile() -> Result<()> {
    let texels = (0..SIDE * SIDE)
        .map(|i| light(i % SIDE, i / SIDE))
        .collect();
    let source = LightLevels::with_mips(SIDE as u32, SIDE as u32, texels)?;
    let brightest = source.brightest();
    assert_eq!(brightest, 28.);
    let mean = |light: &[[f32; 3]]| light.as_flattened().iter().sum::<f32>() / light.len() as f32;
    for profile in TextureProfile::ALL {
        let direct = source.encode(&LightOptions {
            profile,
            ..LightOptions::default()
        })?;
        let textures = [
            // The square root in eight bits is coarse for light 400 times below the range.
            (direct, 0.12),
            (convert(LIGHT, &options(profile, TextureRole::Light))?, 0.35),
            (
                convert(LIGHT_4X4, &options(profile, TextureRole::Light))?,
                0.35,
            ),
        ];
        for (texture, limit) in textures {
            assert_eq!(texture.layout.mip_count, 6);
            assert_eq!(
                texture.light_range.is_some(),
                profile == TextureProfile::Astc
            );
            let found = read_light(&texture, 0)?;
            assert!((mean(&found) / mean(&source.levels[0]) - 1.).abs() < 0.03);
            assert!(found.as_flattened().iter().any(|&c| c > 20.));
            for (a, b) in found.iter().zip(&source.levels[0]) {
                for (a, b) in a.iter().zip(b) {
                    let floor = if profile == TextureProfile::Astc {
                        0.5
                    } else {
                        0.05
                    };
                    assert!((a - b).abs() < limit * b.max(floor), "{profile:?} {a} {b}");
                }
            }
            let third = mean(&read_light(&texture, 2)?);
            assert!(
                (third / mean(&source.levels[2]) - 1.).abs() < 0.05,
                "{third}"
            );
        }
    }
    Ok(())
}

#[test]
fn rgb9e5_rounds_to_the_nearest() {
    for c in [
        [0.; 3],
        [1., 0.5, 0.25],
        [511.6, 0.1, 3.],
        [65408., 1., 0.],
        [1e-7; 3],
    ] {
        let found = unpack_rgb9e5(pack_rgb9e5(c));
        let step = c[0].max(c[1]).max(c[2]).max(2f32.powi(-15)) / 255.;
        for (a, b) in c.into_iter().zip(found) {
            assert!((a - b).abs() <= step / 2. + f32::EPSILON, "{c:?} {found:?}");
        }
    }
    assert_eq!(
        unpack_rgb9e5(pack_rgb9e5([f32::NAN, -1., 1e9])),
        [0., 0., 65408.]
    );
}

#[test]
fn a_device_without_block_compression_gets_a_material() -> Result<()> {
    let opts = BakeOptions {
        profile: Profile::Plain,
        ..BakeOptions::default()
    };
    let mut bake = Bake {
        profile: Profile::Plain,
        ..Bake::default()
    };
    for (slot, bytes) in [
        (Slot::Base, COLOR),
        (Slot::Normal, NORMAL),
        (Slot::Orm, ORM),
    ] {
        bake.set_slot_texture(slot, open_slot(slot, bytes, &opts)?)?;
    }
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let image = asset.images[0].as_ref().context("base")?;
    assert_eq!(image.header.profile(), Some(Profile::Plain));
    assert_eq!(image.levels[0].len(), SIDE * SIDE * 4 * 2);
    assert!(error(image.levels[0], color) < 9.);

    // A PNG takes the same way, and a size limit leaves out levels.
    let small = BakeOptions {
        max_texture_size: 16,
        ..opts
    };
    let limited = open_slot(Slot::Base, COLOR, &small)?;
    assert_eq!(limited.header.width, 16);
    assert_eq!(&limited.bytes, &image.levels[1..].concat());
    let source = image::RgbaImage::from_pixel(5, 7, image::Rgba([1, 2, 3, 255]));
    let data = vela_bake::maps::compress_profile(Slot::Base, &[source], Profile::Plain)?;
    assert_eq!(data.bytes[..4], [1, 2, 3, 255]);
    assert_eq!(data.bytes.len(), (64 + 16 + 4 + 1) * 4);
    Ok(())
}

#[test]
fn an_rgba8_file_is_a_source_too() -> Result<()> {
    let texture = convert(
        COLOR_RGBA8,
        &options(TextureProfile::Plain, TextureRole::Color),
    )?;
    let level = texture.levels()?[0];
    assert_eq!(texture.layout.size.width, 18);
    assert_eq!(level[4 * (18 * 5 + 7)..][..4], color(0, 7, 5));
    // Blocks need whole multiples of four.
    let texture = convert(
        COLOR_RGBA8,
        &options(TextureProfile::Bc, TextureRole::Color),
    )?;
    assert_eq!(texture.layout.size.width, 20);
    assert_eq!(texture.layout.size.height, 16);
    Ok(())
}

#[test]
fn wrong_roles_and_large_sizes_are_refused() -> Result<()> {
    let refused = |bytes, opts: &Ktx2Options, words: &str| {
        let message = match convert(bytes, opts) {
            Ok(_) => anyhow::bail!("accepted, but {words}"),
            Err(error) => format!("{error:#}"),
        };
        ensure!(message.contains(words), "{message}");
        Ok(())
    };
    let plain = |role| options(TextureProfile::Plain, role);
    refused(ORM, &plain(TextureRole::Color), "linear")?;
    refused(COLOR, &plain(TextureRole::Normal), "sRGB")?;
    refused(COLOR, &plain(TextureRole::Light), "without HDR")?;
    refused(LIGHT, &plain(TextureRole::Color), "of light")?;
    // One byte less than all levels and layers need.
    let size = (1024 + 256 + 64 + 16 + 4 + 1) * 4 * 2;
    for (max_decompressed_size, fits) in [(size, true), (size - 1, false)] {
        let opts = Ktx2Options {
            max_decompressed_size,
            ..plain(TextureRole::Color)
        };
        assert_eq!(convert(COLOR, &opts).is_ok(), fits);
    }
    // A header that asks for 16 TiB.
    let mut huge = COLOR.to_vec();
    huge[20..28].copy_from_slice(&[0, 0, 32, 0, 0, 0, 32, 0]);
    refused(&huge, &Ktx2Options::default(), "larger than the limit")
}

#[test]
fn broken_files_are_errors_and_not_panics() {
    let opts = Ktx2Options {
        profile: TextureProfile::Plain,
        max_decompressed_size: 1 << 16,
        ..Ktx2Options::default()
    };
    for bytes in [COLOR, COLOR_UASTC, COLOR_RGBA8, NORMAL_XY, LIGHT, LIGHT_4X4] {
        for length in 0..bytes.len() {
            assert!(convert(&bytes[..length], &opts).is_err(), "{length}");
        }
        // Every byte of the header and the descriptors, then some of the texels.
        let places = (0..400)
            .chain((400..).step_by(5))
            .take_while(|&at| at < bytes.len());
        for (at, bit) in places.flat_map(|at| [1, 128].map(|bit| (at, bit))) {
            let mut broken = bytes.to_vec();
            broken[at] ^= bit;
            // Some bits only change texels.
            let _ = convert(&broken, &opts);
        }
    }
}
