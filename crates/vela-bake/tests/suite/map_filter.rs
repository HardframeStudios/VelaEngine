//! The size cap and the baked mips follow one set of rules: linear light,
//! visible texels only, whole normals, kept coverage. Checked on the texels
//! before block compression.
#![cfg(feature = "png")]
use anyhow::{Context, Result, ensure};
use image::{Rgba, RgbaImage};
use vela::asset::{Slot, Surface};
use vela_bake::maps::{self, LayerSource, MapLayer, NormalVariancePyramid};
use vela_texture::{AlphaMode, mips};

/// GGX alpha^2 that one 1 / kappa of normal variance adds at strength 1, by the
/// peak of a narrow Gaussian lobe. How close that comes to the exact mean of GGX
/// lobes is checked in `roughness_matches_the_lobes_of_the_bumps`.
pub const VARIANCE: f64 = 2.;

pub struct Rng(pub u64);
impl Rng {
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / 16_777_215.
    }
    pub fn byte(&mut self) -> u8 {
        (self.unit() * 255.) as u8
    }
    pub fn gauss(&mut self) -> f32 {
        (-2. * self.unit().max(1e-7).ln()).sqrt() * (self.unit() * std::f32::consts::TAU).cos()
    }
}

/// Every baked level of one layer as RGBA8.
pub fn levels(
    slot: Slot,
    src: LayerSource<'_>,
    toksvig: Option<&NormalVariancePyramid>,
) -> Result<Vec<RgbaImage>> {
    let mut out = Vec::with_capacity(16);
    let (w, h) = src.image.dimensions();
    let toksvig = toksvig.map(|nv| (nv, 1.));
    maps::filter_layer(slot, &src, [w, h], toksvig, None, |w, h, rgba| {
        out.push(RgbaImage::from_raw(w, h, rgba.to_vec()).context("level size")?);
        Ok(())
    })?;
    Ok(out)
}

pub fn variance(layer: &MapLayer) -> Result<NormalVariancePyramid> {
    let mut nv = NormalVariancePyramid {
        mips: Vec::with_capacity(16),
    };
    let (w, h) = layer.image.dimensions();
    let source = layer.source(AlphaMode::Opaque);
    maps::filter_layer(
        Slot::Normal,
        &source,
        [w, h],
        None,
        Some(&mut nv),
        |_, _, _| Ok(()),
    )?;
    Ok(nv)
}

pub fn light(img: &RgbaImage) -> [f64; 3] {
    let n = f64::from(img.width() * img.height());
    std::array::from_fn(|c| {
        img.pixels()
            .map(|p| f64::from(maps::linear(f32::from(p[c]) / 255.)))
            .sum::<f64>()
            / n
    })
}

pub fn cap(img: &RgbaImage, size: u32, slot: Slot, alpha: AlphaMode) -> Result<MapLayer> {
    maps::cap_layer(img, size, maps::map_kind(slot, alpha, false)).context("nothing to cap")
}

#[test]
fn size_cap_keeps_the_light_of_a_colour_map() -> Result<()> {
    let checker = RgbaImage::from_fn(64, 64, |x, y| {
        let v = if (x + y) % 2 == 0 { 255 } else { 0 };
        Rgba([v, v, v, 255])
    });
    let small = maps::clamp_extent(&checker, 32).context("cap")?;
    // The filter clamps at the border, which leaves half a checker there.
    for (x, y, p) in small.enumerate_pixels() {
        if (1..31).contains(&x) && (1..31).contains(&y) {
            assert!(p[0].abs_diff(188) <= 1, "{p:?} at {x}, {y}");
        }
    }
    let mut rng = Rng(0xC0105);
    let noise = RgbaImage::from_fn(316, 130, |x, _| {
        Rgba([
            rng.byte(),
            if x % 3 == 0 { 250 } else { 4 },
            rng.byte() / 8,
            255,
        ])
    });
    for size in [32, 100, 212] {
        for slot in [Slot::Base, Slot::Emissive] {
            let small = cap(&noise, size, slot, AlphaMode::Opaque)?;
            ensure!(small.image.width() == size);
            for (a, b) in light(&small.image).into_iter().zip(light(&noise)) {
                assert!(
                    (a / b - 1.).abs() < 0.03,
                    "{slot:?} to {size}: light {a:.4}, not {b:.4}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn size_cap_ignores_hidden_texels_and_keeps_cutouts() -> Result<()> {
    let mut rng = Rng(404);
    let leaf = RgbaImage::from_fn(256, 256, |_, _| {
        if rng.unit() < 0.4 {
            Rgba([60, 180, 30, 255])
        } else {
            Rgba([255, 0, 255, 0])
        }
    });
    for alpha in [AlphaMode::Blend, AlphaMode::Mask(0.5)] {
        let small = cap(&leaf, 60, Slot::Base, alpha)?.image;
        for p in small.pixels().filter(|p| p[3] > 0) {
            let off =
                p.0.iter()
                    .zip([60, 180, 30])
                    .map(|(a, b)| a.abs_diff(b))
                    .max();
            assert!(off <= Some(1), "{alpha:?}: {p:?}");
        }
    }
    // Cut-outs hold through the cap and through the mips below it.
    for (cutoff, share) in [(0.5, 0.04), (0.5, 0.3), (0.5, 0.65), (0.25, 0.3)] {
        let leaf = RgbaImage::from_fn(256, 256, |_, _| {
            Rgba([60, 180, 30, if rng.unit() < share { 255 } else { 0 }])
        });
        let source = mips::coverage(leaf.as_raw(), cutoff);
        let small = cap(&leaf, 64, Slot::Base, AlphaMode::Mask(cutoff))?;
        let chain = levels(Slot::Base, small.source(AlphaMode::Mask(cutoff)), None)?;
        let capped = mips::coverage(small.image.as_raw(), cutoff);
        for (level, share) in std::iter::once((&small.image, source))
            .chain(chain[1..4].iter().map(|level| (level, capped)))
        {
            keeps_coverage(level, cutoff, share);
        }
    }
    Ok(())
}

/// Texels of equal alpha pass together, so only that last group may be surplus.
pub fn keeps_coverage(level: &RgbaImage, cutoff: f32, share: f64) {
    let mut kept: Vec<u8> = level
        .pixels()
        .map(|p| p[3])
        .filter(|&a| f32::from(a) >= cutoff * 255.)
        .collect();
    kept.sort_unstable();
    let target = (share * f64::from(level.width() * level.height())).round() as usize;
    let sure = kept.iter().filter(|&&a| a > kept[0]).count();
    assert!(
        kept.len() >= target && sure < target.max(1),
        "cutoff {cutoff}: {} kept at {:?}, not {target}",
        kept.len(),
        level.dimensions()
    );
}

/// A layer smaller than its array is stretched to it. The filter spreads alpha
/// there as well, so the first level needs the scale of the others.
#[test]
fn stretched_cutouts_keep_their_coverage() -> Result<()> {
    let mut rng = Rng(77);
    let column = RgbaImage::from_fn(4, 4, |x, _| Rgba([9, 99, 9, if x == 0 { 255 } else { 0 }]));
    let mut sparse = |w, h| {
        RgbaImage::from_fn(w, h, |_, _| {
            Rgba([
                9,
                99,
                9,
                if rng.unit() < 0.3 {
                    255
                } else {
                    rng.byte() / 16
                },
            ])
        })
    };
    for (leaf, size) in [
        (column, [8, 8]),
        (sparse(64, 64), [128, 128]),
        (sparse(64, 32), [64, 128]),
        (sparse(37, 61), [40, 64]),
        (sparse(48, 48), [48, 48]),
    ] {
        for cutoff in [0.1, 0.5, 0.8] {
            let mut chain = Vec::with_capacity(8);
            let layer = MapLayer::from(leaf.clone());
            let source = layer.source(AlphaMode::Mask(cutoff));
            maps::filter_layer(Slot::Base, &source, size, None, None, |w, h, rgba| {
                chain.push(RgbaImage::from_raw(w, h, rgba.to_vec()).context("level size")?);
                Ok(())
            })?;
            let share = mips::coverage(leaf.as_raw(), cutoff);
            chain[..3]
                .iter()
                .for_each(|level| keeps_coverage(level, cutoff, share));
            if leaf.dimensions() == chain[0].dimensions() {
                assert!(chain[0] == leaf, "level 0 changed without a resize");
            }
        }
    }
    Ok(())
}

/// Unrelated data in the alpha of an opaque material stays out of its colour;
/// the height in the alpha of ORM weights nothing.
#[test]
fn alpha_only_weights_colour_a_material_blends() -> Result<()> {
    let mut rng = Rng(1234);
    let junk = RgbaImage::from_fn(60, 28, |_, _| Rgba(std::array::from_fn(|_| rng.byte())));
    let mut clean = junk.clone();
    clean.pixels_mut().for_each(|p| p[3] = 255);
    let rgb =
        |img: &RgbaImage| -> Vec<u8> { img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect() };
    for slot in [Slot::Base, Slot::Orm] {
        let bake = |img| -> Result<Vec<Vec<u8>>> {
            let small = cap(img, 32, slot, AlphaMode::Opaque)?;
            Ok(levels(slot, small.source(AlphaMode::Opaque), None)?
                .iter()
                .map(rgb)
                .collect())
        };
        assert_eq!(bake(&junk)?, bake(&clean)?, "{slot:?}");
    }
    let of = |alpha, cutoff, opacity, map| Surface {
        alpha,
        cutoff,
        base: [1., 1., 1., opacity],
        maps: [map, 0, 0, 0],
        ..Surface::default()
    };
    let materials = [
        of(0, 0.5, 1., 1),
        of(1, 0.4, 0.8, 2),
        of(0, 0.5, 1., 2),
        of(2, 0.5, 1., 3),
        of(0, 0.5, 1., 3),
        of(1, 0.4, 1., 4),
        of(1, 0.6, 1., 4),
        of(1, 0., 1., 5),
        of(1, 0.3, 1., 6),
        of(2, 0.3, 1., 6),
    ];
    let want = [
        AlphaMode::Opaque,
        AlphaMode::Mask(0.5),
        AlphaMode::Blend,
        AlphaMode::Blend,
        AlphaMode::Opaque,
        AlphaMode::Blend,
        AlphaMode::Opaque,
    ];
    assert_eq!(maps::layer_alpha(Slot::Base, &materials, 7), want);
    let mut back = materials;
    back.reverse();
    assert_eq!(maps::layer_alpha(Slot::Base, &back, 7), want);
    assert_eq!(
        maps::layer_alpha(Slot::Orm, &materials, 7),
        [AlphaMode::Opaque; 7]
    );
    Ok(())
}

pub fn normal_map(w: u32, h: u32, sigma: f32, wave: f32) -> RgbaImage {
    let mut rng = Rng(u64::from(w * 31 + h));
    RgbaImage::from_fn(w, h, |x, y| {
        // Bumps of eight texels under the grain: coarse levels lose more.
        let slope = |i: u32| wave * (i as f32 * std::f32::consts::FRAC_PI_4).sin();
        let n = mips::normalize([
            slope(x) + sigma * rng.gauss(),
            slope(y) + sigma * rng.gauss(),
            1.,
        ]);
        let [x, y, z] = n.map(|v| ((v * 0.5 + 0.5) * 255. + 0.5) as u8);
        Rgba([x, y, z, 255])
    })
}

/// Mean 1 / kappa of the normals a `w` by `h` map averages under its texels: the
/// source vectors halved with the wrapping [1 3 3 1] kernel of the baked mips,
/// never renormalised.
pub fn exact_variance(normals: &RgbaImage, w: u32, h: u32) -> f64 {
    let (mut nw, mut nh) = normals.dimensions();
    let mut v: Vec<[f64; 3]> = normals
        .pixels()
        .map(|p| {
            mips::normalize([p[0], p[1], p[2]].map(|v| f32::from(v) / 127.5 - 1.)).map(f64::from)
        })
        .collect();
    let taps = |i: u32, n: u32, halve: bool| -> Vec<(u32, f64)> {
        if halve {
            [(n - 1, 1.), (0, 3.), (1, 3.), (2, 1.)]
                .map(|(k, w)| ((2 * i + k) % n, w / 8.))
                .to_vec()
        } else {
            vec![(i, 1.)]
        }
    };
    while nw > w || nh > h {
        let (hx, hy) = (nw > 1, nh > 1);
        let (dw, dh) = ((nw / 2).max(1), (nh / 2).max(1));
        v = (0..dw * dh)
            .map(|i| {
                let mut sum = [0.; 3];
                for (y, wy) in taps(i / dw, nh, hy) {
                    for (x, wx) in taps(i % dw, nw, hx) {
                        let n = v[(y * nw + x) as usize];
                        sum.iter_mut().zip(n).for_each(|(s, n)| *s += wx * wy * n);
                    }
                }
                sum
            })
            .collect();
        (nw, nh) = (dw, dh);
    }
    let n = v.len() as f64;
    v.iter()
        .map(|v| {
            let r2 = v.iter().map(|x| x * x).sum::<f64>().min(1.);
            (1. - r2) / (r2.sqrt() * (3. - r2))
        })
        .sum::<f64>()
        / n
}

/// Roughness has to take over the bumps its own texel covers, whatever the two
/// resolutions are and whether or not the size cap removed the bumps first.
#[test]
fn roughness_takes_over_the_bumps_under_its_own_texel() -> Result<()> {
    let rough = 77u8;
    let a0 = (f64::from(rough) / 255.).powi(4);
    for (normal, orm, limit) in [
        // Equal, smaller, larger; then the same with a cap on the normals.
        ([128, 128], [128, 128], 0),
        ([256, 256], [64, 64], 0),
        ([256, 256], [16, 16], 0),
        ([64, 64], [256, 256], 0),
        ([256, 64], [64, 16], 0),
        ([32, 128], [64, 256], 0),
        ([256, 256], [64, 64], 64),
        ([256, 256], [256, 256], 64),
        ([256, 256], [16, 16], 64),
        ([256, 64], [64, 16], 64),
    ] {
        let normals = normal_map(normal[0], normal[1], 0.12, 0.35);
        let layer = match limit {
            0 => normals.clone().into(),
            _ => cap(&normals, limit, Slot::Normal, AlphaMode::Opaque)?,
        };
        let nv = variance(&layer)?;
        let orm_map = RgbaImage::from_pixel(orm[0], orm[1], Rgba([255, rough, 0, 255]));
        let source = LayerSource {
            image: &orm_map,
            alpha: AlphaMode::Opaque,
            normal_length: &[],
        };
        for (mip, level) in levels(Slot::Orm, source, Some(&nv))?
            .iter()
            .enumerate()
            .take(5)
        {
            let (w, h) = level.dimensions();
            let texels = f64::from(w * h);
            let a2 = level
                .pixels()
                .map(|p| (f64::from(p[1]) / 255.).powi(4))
                .sum::<f64>()
                / texels;
            // A cap is one more texel grid the bumps cannot be finer than.
            let grid = |orm: u32, axis: usize| match limit {
                0 => orm,
                _ => orm.min(layer.image.dimensions().0.min(limit) * normal[axis] / normal[0]),
            };
            let ik = exact_variance(&normals, grid(w, 0), grid(h, 1));
            let byte = |a2: f64| 255. * a2.min(1.).powf(0.25);
            let (got, want) = (byte(a2), byte(a0 + VARIANCE * ik));
            // The cap filters with a tent, a little narrower than two halvings.
            let slack = if limit != 0 && grid(w, 0) == limit {
                5.
            } else {
                0.6
            };
            assert!(
                (got - want).abs() < slack,
                "normal {normal:?} capped to {limit}, ORM {orm:?} mip {mip}: roughness {got:.1}, not {want:.1}"
            );
        }
    }
    Ok(())
}

/// The highlight of a filtered texel is as bright as the bumps under it on
/// average, integrated over the microfacet lobes instead of the roughness.
#[test]
fn roughness_matches_the_lobes_of_the_bumps() -> Result<()> {
    for (sigma, rough) in [(0.1, 77u8), (0.2, 77), (0.2, 128), (0.3, 60)] {
        let normals = normal_map(256, 256, sigma, 0.);
        let nv = variance(&normals.clone().into())?;
        let orm = RgbaImage::from_pixel(256, 256, Rgba([255, rough, 0, 255]));
        let source = LayerSource {
            image: &orm,
            alpha: AlphaMode::Opaque,
            normal_length: &[],
        };
        let last = levels(Slot::Orm, source, Some(&nv))?
            .pop()
            .context("mips")?;
        let a2 = (f64::from(last.get_pixel(0, 0)[1]) / 255.).powi(4);
        let a0 = (f64::from(rough) / 255.).powi(4);
        // GGX density towards the mean normal, for a facet tilted by acos(z).
        let lobe = |a2: f64, z: f64| {
            let d = z * z * (a2 - 1.) + 1.;
            a2 / (std::f64::consts::PI * d * d)
        };
        let exact = normals
            .pixels()
            .map(|p| {
                let n = mips::normalize([p[0], p[1], p[2]].map(|v| f32::from(v) / 127.5 - 1.));
                lobe(a0, f64::from(n[2]))
            })
            .sum::<f64>()
            / f64::from(normals.width() * normals.height());
        let ratio = lobe(a2, 1.) / exact;
        assert!(
            (0.8..1.4).contains(&ratio),
            "bumps {sigma}, roughness {rough}: highlight {ratio:.2} times the exact one"
        );
    }
    Ok(())
}

/// Different aspect ratios have no exact level. Match the area under a texel:
/// the longer side decides, or the bumps along it would be lost.
#[test]
fn roughness_of_another_aspect_keeps_the_bumps_of_its_longer_side() -> Result<()> {
    let normals = normal_map(256, 64, 0.05, 0.4);
    let nv = variance(&normals.clone().into())?;
    let orm = RgbaImage::from_pixel(64, 64, Rgba([255, 60, 0, 255]));
    let source = LayerSource {
        image: &orm,
        alpha: AlphaMode::Opaque,
        normal_length: &[],
    };
    let level = &levels(Slot::Orm, source, Some(&nv))?[0];
    let a2 = level
        .pixels()
        .map(|p| (f64::from(p[1]) / 255.).powi(4))
        .sum::<f64>()
        / 4096.;
    let ik = (a2 - (60f64 / 255.).powi(4)) / VARIANCE;
    let wide = exact_variance(&normals, 64, 16);
    assert!((ik / wide - 1.).abs() < 0.02, "{ik:.4}, not {wide:.4}");
    // Ridges along one axis only, under a mirror-like map of the same area.
    for flip in [false, true] {
        let (w, h) = if flip { (4, 16) } else { (16, 4) };
        let ridges = RgbaImage::from_fn(w, h, |x, y| {
            let up = if flip { y } else { x } % 2 == 0;
            let lean = if up { 204 } else { 51 };
            Rgba(if flip {
                [128, lean, 230, 255]
            } else {
                [lean, 128, 230, 255]
            })
        });
        let nv = variance(&ridges.clone().into())?;
        let orm = RgbaImage::from_pixel(8, 8, Rgba([255, 0, 0, 255]));
        let source = LayerSource {
            image: &orm,
            alpha: AlphaMode::Opaque,
            normal_length: &[],
        };
        let got = levels(Slot::Orm, source, Some(&nv))?[0].get_pixel(3, 3)[1];
        let want = 255. * (VARIANCE * exact_variance(&ridges, w.min(8), h.min(8))).powf(0.25);
        assert!(
            (f64::from(got) - want).abs() < 1.,
            "roughness {got}, not {want:.1}"
        );
    }
    Ok(())
}

#[cfg(all(feature = "gltf", feature = "profile-bc"))]
pub mod import {
    use super::*;
    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::ImageEncoder;
    use vela_bake::{Bake, BakeOptions, gltf::import_with_options};

    pub fn gltf(images: &[&RgbaImage], materials: &str) -> Result<String> {
        let mut list = Vec::with_capacity(images.len());
        for img in images {
            let mut png = Vec::with_capacity(img.len());
            image::codecs::png::PngEncoder::new(&mut png).write_image(
                img,
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgba8,
            )?;
            list.push(format!(
                r#"{{"uri":"data:image/png;base64,{}"}}"#,
                STANDARD.encode(png)
            ));
        }
        let mut bin = Vec::with_capacity(60);
        bin.extend_from_slice(bytemuck::cast_slice(&[
            0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.,
        ]));
        let count = materials.matches("pbrMetallicRoughness").count();
        let primitives: Vec<_> = (0..count)
            .map(|m| format!(r#"{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}},"material":{m}}}"#))
            .collect();
        let textures: Vec<_> = (0..images.len())
            .map(|i| format!(r#"{{"source":{i}}}"#))
            .collect();
        Ok(format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":60,"uri":"data:application/octet-stream;base64,{}"}}],
            "bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":24}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5126,"type":"VEC2","count":3}}],
            "images":[{}],"textures":[{}],"materials":[{materials}],
            "meshes":[{{"primitives":[{}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            STANDARD.encode(bin),
            list.join(","),
            textures.join(","),
            primitives.join(","),
        ))
    }

    pub fn bake(images: &[&RgbaImage], materials: &str, opts: &BakeOptions) -> Result<Bake> {
        import_with_options(gltf(images, materials)?.as_bytes(), None, opts)
    }

    pub fn bytes(
        slot: Slot,
        source: LayerSource<'_>,
        nv: Option<&NormalVariancePyramid>,
    ) -> Result<Vec<u8>> {
        let toksvig = [nv];
        let opts = maps::CompressOptions {
            profile: vela::asset::Profile::Bc,
            effort: vela_bake::BakeEffort::Fast.to_compressor(),
            masks: &[],
            toksvig_in: Some(&toksvig),
            toksvig_strength: 1.,
            compress_bc1: false,
        };
        Ok(maps::compress_sources(slot, &[source], &opts, None)?.bytes)
    }

    pub fn texture(bake: &Bake, slot: Slot) -> Result<&[u8]> {
        Ok(&bake.textures[slot as usize].as_ref().context("slot")?.bytes)
    }

    /// The importer asks the material, not the image, what alpha means.
    #[test]
    fn material_decides_what_alpha_means() -> Result<()> {
        let mut rng = Rng(55);
        let img = RgbaImage::from_fn(96, 48, |_, _| Rgba(std::array::from_fn(|_| rng.byte())));
        let texture_of = |mode: &str| {
            format!(r#"{{{mode}"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}"#)
        };
        let (opaque, blend, mask) = (
            texture_of(""),
            texture_of(r#""alphaMode":"BLEND","#),
            texture_of(r#""alphaMode":"MASK","alphaCutoff":0.7,"#),
        );
        for limit in [0, 40] {
            let opts = BakeOptions {
                max_texture_size: limit,
                ..BakeOptions::default()
            };
            for (materials, alpha) in [
                (opaque.clone(), AlphaMode::Opaque),
                (blend.clone(), AlphaMode::Blend),
                (mask.clone(), AlphaMode::Mask(0.7)),
                (format!("{opaque},{blend}"), AlphaMode::Blend),
                (format!("{mask},{opaque}"), AlphaMode::Mask(0.7)),
                (format!("{mask},{blend}"), AlphaMode::Blend),
            ] {
                let baked = bake(&[&img], &materials, &opts)?;
                let layer =
                    cap(&img, limit, Slot::Base, alpha).unwrap_or_else(|_| img.clone().into());
                assert!(
                    texture(&baked, Slot::Base)? == bytes(Slot::Base, layer.source(alpha), None)?,
                    "cap {limit}, {alpha:?}"
                );
            }
        }
        Ok(())
    }

    /// Bumps the size cap averages away arrive in the roughness, even when they
    /// cancel to a flat map that constant folding would drop.
    #[test]
    fn bumps_removed_by_the_size_cap_reach_roughness() -> Result<()> {
        let bumps = RgbaImage::from_fn(128, 128, |x, y| match (x + y) % 2 {
            0 => Rgba([200, 128, 232, 255]),
            _ => Rgba([56, 128, 232, 255]),
        });
        // Glossy and rough texels: the cap has to average the energy as mips do.
        let orm = RgbaImage::from_fn(128, 128, |x, _| Rgba([255, 30 + x as u8 % 2 * 90, 0, 255]));
        let material = r#"{"normalTexture":{"index":0},"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":1}}}"#;
        let opts = BakeOptions {
            max_texture_size: 32,
            fold_constant_maps: true,
            ..BakeOptions::default()
        };
        let baked = bake(&[&bumps, &orm], material, &opts)?;
        assert_ne!(
            baked.materials[0].maps[1], 0,
            "bumps folded away as a flat map"
        );
        let normals = cap(&bumps, 32, Slot::Normal, AlphaMode::Opaque)?;
        assert!(normals.lost_bumps());
        let energy = maps::map_kind(Slot::Orm, AlphaMode::Opaque, true);
        let small = maps::cap_layer(&orm, 32, energy).context("cap")?;
        assert!(small.image.pixels().all(|p| p[1] > 95));
        let source = small.source(AlphaMode::Opaque);
        let want = bytes(Slot::Orm, source, Some(&variance(&normals)?))?;
        assert!(texture(&baked, Slot::Orm)? == want);
        let first = &levels(Slot::Orm, source, Some(&variance(&normals)?))?[0];
        assert!(
            first.pixels().all(|p| p[1] > 150),
            "{:?}",
            first.get_pixel(3, 3)
        );
        Ok(())
    }
}
