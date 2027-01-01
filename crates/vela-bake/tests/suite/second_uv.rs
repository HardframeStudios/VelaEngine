//! Maps that do not fit the one UV stream of a primitive are left out, not the scene.
use crate::{
    skipped_data::TRIANGLE,
    vertices::{Doc, Random},
};
use anyhow::{Context, Result, ensure};
use image::ImageEncoder;
use vela_bake::{
    BakeOptions, WarningKind,
    gltf::{import, import_with_options},
};

const SIDE: usize = 4;
const UVS: [[[f32; 2]; 3]; 2] = [
    [[0.1, 0.2], [0.93, 0.31], [0.27, 0.88]],
    [[0.41, 0.07], [0.52, 0.66], [0.83, 0.94]],
];
/// UV set and scale. No two of them agree.
const MAPPINGS: [(usize, [f32; 2]); 3] = [(0, [1., 1.]), (1, [1., 1.]), (0, [7., 3.5])];
const NAMES: [&str; 5] = [
    "base colour",
    "emissive",
    "metallic-roughness",
    "normal",
    "occlusion",
];

/// The mapping of every map, in the order of `NAMES`, and the factors.
#[derive(Clone, Debug)]
struct Look {
    maps: [Option<usize>; 5],
    emissive: [f32; 3],
    roughness: f32,
    metallic: f32,
    normal_scale: f32,
    strength: f32,
}

fn pixels(image: usize) -> Vec<u8> {
    let mut random = Random(image as u64 * 77 + 5);
    let mut out = Vec::with_capacity(SIDE * SIDE * 4);
    for _ in 0..SIDE * SIDE {
        out.extend([
            random.below(256) as u8,
            random.below(200) as u8,
            random.below(90) as u8,
            255,
        ]);
    }
    out
}

/// All 1,024 configurations use the same geometry and five encoded images.
fn fixture() -> Result<impl Fn(&Look) -> Result<Vec<u8>>> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let [uv0, uv1] = UVS.map(|uv| d.floats(&uv));
    let mut images = Vec::with_capacity(5);
    for image in 0..5 {
        let mut png = Vec::with_capacity(256);
        image::codecs::png::PngEncoder::new(&mut png).write_image(
            &pixels(image),
            SIDE as u32,
            SIDE as u32,
            image::ExtendedColorType::Rgba8,
        )?;
        let view = d.view(&png, "");
        images.push(format!(r#"{{"bufferView":{view},"mimeType":"image/png"}}"#));
    }
    let images = images.join(",");
    Ok(move |look: &Look| {
        let info = |map: usize, name: &str, more: &str| {
            look.maps[map].map(|mapping| {
                let (set, scale) = MAPPINGS[mapping];
                format!(r#""{name}":{{"index":{map},"texCoord":{set}{more},"extensions":{{"KHR_texture_transform":{{"scale":{scale:?}}}}}}}"#)
            })
        };
        let pbr: Vec<_> = [
            Some(format!(
                r#""roughnessFactor":{:?},"metallicFactor":{:?}"#,
                look.roughness, look.metallic
            )),
            info(0, "baseColorTexture", ""),
            info(2, "metallicRoughnessTexture", ""),
        ]
        .into_iter()
        .flatten()
        .collect();
        let material: Vec<_> = [
            Some(format!(
                r#""name":"Bark","emissiveFactor":{:?},"pbrMetallicRoughness":{{{}}}"#,
                look.emissive,
                pbr.join(",")
            )),
            info(1, "emissiveTexture", ""),
            info(
                3,
                "normalTexture",
                &format!(r#","scale":{:?}"#, look.normal_scale),
            ),
            info(
                4,
                "occlusionTexture",
                &format!(r#","strength":{:?}"#, look.strength),
            ),
        ]
        .into_iter()
        .flatten()
        .collect();
        d.glb(&format!(
        r#""extensionsUsed":["KHR_texture_transform"],"images":[{}],"textures":[{{"source":0}},{{"source":1}},{{"source":2}},{{"source":3}},{{"source":4}}],
        "materials":[{{{}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"TEXCOORD_0":{uv0},"TEXCOORD_1":{uv1}}},"material":0}}]}}],
        "nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}]"#,
        images,
        material.join(",")
    ))
    })
}

/// The bake equals that of a file that never had the dropped maps, down to the byte.
#[test]
fn a_bake_without_the_odd_maps_is_that_of_a_file_without_them() -> Result<()> {
    let file = fixture()?;
    let mut random = Random(9);
    let mut factor = |low: f32| low + random.below(1000) as f32 / 1000. * (1. - low);
    let mut dropped_maps = 0;
    // Every choice of absent or one of three mappings, for five maps.
    for case in 0..4usize.pow(5) {
        let maps = [1, 4, 16, 64, 256].map(|digit| (case / digit % 4).checked_sub(1));
        let look = Look {
            maps,
            emissive: if case % 7 < 3 {
                [0.; 3]
            } else {
                [factor(0.1), 0.6, 0.]
            },
            roughness: factor(0.2),
            metallic: factor(0.2),
            normal_scale: factor(0.3),
            strength: factor(0.3),
        };
        let dark = look.emissive == [0.; 3];
        let order = if dark {
            [0, 2, 3, 4, 1]
        } else {
            [0, 1, 2, 3, 4]
        };
        let first = order.into_iter().find_map(|map| maps[map]);
        let mut plain = look.clone();
        let mut names = Vec::with_capacity(5);
        for map in 0..5 {
            if maps[map].is_none() || maps[map] == first {
                continue;
            }
            names.push(NAMES[map]);
            plain.maps[map] = None;
            match map {
                1 => plain.emissive = [0.; 3],
                2 => {
                    let mean = |channel: usize| {
                        let sum: f64 = pixels(2)
                            .iter()
                            .skip(channel)
                            .step_by(4)
                            .map(|&v| f64::from(v))
                            .sum();
                        (sum / (255. * (SIDE * SIDE) as f64)) as f32
                    };
                    plain.roughness *= mean(1);
                    plain.metallic *= mean(2);
                }
                _ => {}
            }
        }
        let bake = import(&file(&look)?, None).with_context(|| format!("{look:?}"))?;
        let expected = import(&file(&plain)?, None)?;
        ensure!(expected.warnings.is_empty(), "{:?}", expected.warnings);
        ensure!(bake.encode()? == expected.encode()?, "{look:?}");
        if let Some(mapping) = first {
            let (set, scale) = MAPPINGS[mapping];
            let uvs = bake.geometries[0].uvs().context("uvs")?;
            for (uv, source) in uvs.iter().zip(UVS[set]) {
                let near = (0..2).all(|i| (uv[i] - source[i] * scale[i]).abs() < 1e-6);
                ensure!(near, "{look:?}: {uv:?} from {source:?}");
            }
        }
        if names.is_empty() {
            ensure!(bake.warnings.is_empty(), "{:?}", bake.warnings);
        } else {
            let [warning] = &bake.warnings[..] else {
                anyhow::bail!("{look:?}: {:?}", bake.warnings);
            };
            ensure!(warning.kind == WarningKind::Material);
            ensure!(warning.place == r#"material 0 "Bark""#, "{warning}");
            ensure!(
                warning.detail.ends_with(&format!(": {}", names.join(", "))),
                "{look:?}: {warning}"
            );
            dropped_maps += names.len();
        }
    }
    ensure!(dropped_maps > 1000);
    Ok(())
}

#[test]
fn a_strict_bake_refuses_to_leave_a_map_out() -> Result<()> {
    let file = fixture()?;
    let strict = BakeOptions {
        strict: true,
        ..BakeOptions::default()
    };
    let mut look = Look {
        maps: [Some(0), None, Some(0), Some(0), Some(1)],
        emissive: [0.; 3],
        roughness: 1.,
        metallic: 1.,
        normal_scale: 1.,
        strength: 1.,
    };
    let error = import_with_options(&file(&look)?, None, &strict)
        .err()
        .context("accepted")?;
    ensure!(format!("{error:#}").contains("occlusion"), "{error:#}");
    look.maps[4] = Some(0);
    import_with_options(&file(&look)?, None, &strict)?;
    Ok(())
}
