//! `KHR_texture_transform` turns textures the way other viewers do.
use crate::{
    singular_matrix::uneven,
    vertices::{Doc, Random},
};
use anyhow::{Context, Result, ensure};
use image::ImageEncoder;
use vela_bake::gltf::import;

/// The matrix three.js (`GLTFTextureTransformExtension`) and the Khronos sample
/// renderer build, written out so it does not depend on a matrix library.
fn reference(uv: [f32; 2], offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> [f32; 2] {
    let (s, c) = rotation.sin_cos();
    [
        scale[0] * c * uv[0] + scale[1] * s * uv[1] + offset[0],
        -scale[0] * s * uv[0] + scale[1] * c * uv[1] + offset[1],
    ]
}

fn texture() -> Result<Vec<u8>> {
    let mut png = Vec::with_capacity(128);
    image::codecs::png::PngEncoder::new(&mut png).write_image(
        &[90; 64],
        4,
        4,
        image::ExtendedColorType::Rgba8,
    )?;
    Ok(png)
}

/// UVs of a triangle whose only map has this transform.
fn baked(uvs: &[[f32; 2]; 3], map: &str, transform: &str, png: &[u8]) -> Result<Vec<[f32; 2]>> {
    let mut d = Doc::default();
    // The positions carry the source UVs, in case vertices change places.
    let p = d.floats(&uvs.map(|[u, v]| [u, v, 0.]));
    let uv = d.floats(uvs);
    let view = d.view(png, "");
    let info = format!(r#"{{"index":0,"extensions":{{"KHR_texture_transform":{{{transform}}}}}}}"#);
    let material = map.replace('@', &info);
    let bake = import(
        &d.glb(&format!(
            r#""extensionsUsed":["KHR_texture_transform"],"images":[{{"bufferView":{view},"mimeType":"image/png"}}],"textures":[{{"source":0}}],
            "materials":[{{{material}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"TEXCOORD_0":{uv}}},"material":0}}]}}]"#
        ))?,
        None,
    )?;
    let geometry = &bake.geometries[0];
    for (vertex, source) in geometry.vertices().iter().zip(uvs) {
        ensure!(vertex.position[..2] == source[..], "vertices moved");
    }
    Ok(geometry.uvs().context("uvs")?.to_vec())
}

#[test]
fn textures_turn_like_in_the_reference_viewers() -> Result<()> {
    let mut random = Random(23);
    let png = texture()?;
    // The gltf crate reads the extension of the first two, Vela that of the others.
    let maps = [
        r#""pbrMetallicRoughness":{"baseColorTexture":@}"#,
        r#""emissiveTexture":@"#,
        r#""normalTexture":@"#,
        r#""occlusionTexture":@"#,
    ];
    for case in 0..200 {
        let mut pair = |size: f32| [uneven(&mut random) * size, uneven(&mut random) * size];
        let uvs = [pair(1.3), pair(1.3), pair(1.3)];
        let (offset, scale) = (pair(2.), pair(5.));
        let rotation = pair(7.)[0];
        let transform = format!(r#""offset":{offset:?},"rotation":{rotation:?},"scale":{scale:?}"#);
        let actual = baked(&uvs, maps[case % 4], &transform, &png)?;
        for (uv, actual) in uvs.iter().zip(actual) {
            let expected = reference(*uv, offset, rotation, scale);
            ensure!(
                (0..2).all(|i| (actual[i] - expected[i]).abs() < 1e-5),
                "{transform}: {uv:?} became {actual:?}, not {expected:?}"
            );
        }
    }
    Ok(())
}

/// The example of the specification: "utilize only the lower left quadrant of the
/// source image, rotated clockwise 90 degrees".
#[test]
fn the_example_of_the_specification_shows_its_quadrant() -> Result<()> {
    let transform = r#""offset":[0,1],"rotation":1.57079632679,"scale":[0.5,0.5]"#;
    // Corners of the surface and the texels they show; V points down.
    let corners = [[0., 0.], [1., 0.], [0., 1.]];
    let texels = [[0., 1.], [0., 0.5], [0.5, 1.]];
    let actual = baked(&corners, r#""normalTexture":@"#, transform, &texture()?)?;
    for (actual, expected) in actual.iter().zip(texels) {
        ensure!(
            (0..2).all(|i| (actual[i] - expected[i]).abs() < 1e-6),
            "{actual:?}, not {expected:?}"
        );
    }
    Ok(())
}

/// Files without a rotation keep their bytes, including the sign of zero.
#[test]
fn no_rotation_changes_nothing() -> Result<()> {
    let uvs = [[0., 0.3], [0.7, 0.], [0.2, 0.9]];
    for uv in baked(&uvs, r#""normalTexture":@"#, "", &texture()?)? {
        ensure!(uv.iter().all(|x| x.is_sign_positive()), "{uv:?}");
    }
    Ok(())
}
