//! `wrapS` and `wrapT` of glTF samplers reach the material, or the import says they do not.
use crate::{skipped_data::kinds, vertices::Doc};
use anyhow::{Context, Result, ensure};
use image::ImageEncoder;
use vela::asset::{Asset, Surface};
use vela_bake::{Bake, WarningKind, gltf::import};
use vela_texture::Wrap::{self, Clamp, Mirror, Repeat};

/// A triangle whose material has these maps, each `@N` a texture with sampler `N`.
fn baked(samplers: &str, maps: &str) -> Result<Bake> {
    let mut png = Vec::with_capacity(128);
    image::codecs::png::PngEncoder::new(&mut png).write_image(
        &[90; 64],
        4,
        4,
        image::ExtendedColorType::Rgba8,
    )?;
    let mut d = Doc::default();
    let p = d.floats(&[[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
    let uv = d.floats(&[[-1.5f32, 0.], [2.5, 0.], [0., 3.]]);
    let view = d.view(&png, "");
    import(
        &d.glb(&format!(
            r#""images":[{{"bufferView":{view},"mimeType":"image/png"}}],"samplers":[{samplers}],
            "textures":[{{"source":0,"sampler":0}},{{"source":0,"sampler":1}},{{"source":0}}],
            "materials":[{{{maps}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"TEXCOORD_0":{uv}}},"material":0}}]}}]"#
        ))?,
        None,
    )
}

fn wrap(bake: &mut Bake) -> Result<[Wrap; 2]> {
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let codes = asset.materials.first().context("material")?.wrap;
    let [u, v] = codes.map(Wrap::from_code);
    Ok([u.context("U")?, v.context("V")?])
}

#[test]
fn wrapping_modes_reach_the_file() -> Result<()> {
    let samplers = r#"{"wrapS":33648,"wrapT":33071},{"wrapT":33648}"#;
    let map = |texture| format!(r#""emissiveTexture":{{"index":{texture}}}"#);
    for (texture, expected) in [[Mirror, Clamp], [Repeat, Mirror], [Repeat; 2]]
        .into_iter()
        .enumerate()
    {
        let mut bake = baked(samplers, &map(texture))?;
        ensure!(bake.warnings.is_empty(), "{:?}", bake.warnings);
        ensure!(wrap(&mut bake)? == expected, "texture {texture}");
    }
    Ok(())
}

/// One mode for each material: the first map decides, the others are named.
#[test]
fn maps_that_wrap_in_another_way_are_named() -> Result<()> {
    let samplers = r#"{"wrapS":33648,"wrapT":33648},{"wrapS":33071}"#;
    let maps = |normal| {
        format!(
            r#""pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}},"normalTexture":{{"index":{normal}}}"#
        )
    };
    let mut same = baked(samplers, &maps(0))?;
    ensure!(same.warnings.is_empty() && wrap(&mut same)? == [Mirror; 2]);
    let mut other = baked(samplers, &maps(1))?;
    ensure!(kinds(&other) == [WarningKind::Material]);
    let detail = &other.warnings[0].detail;
    ensure!(detail.ends_with("samplers: normal"), "{detail}");
    ensure!(wrap(&mut other)? == [Mirror; 2]);
    Ok(())
}

/// The modes took the upper half of a word that held 0 or 1, so files from before repeat.
#[test]
fn files_from_before_repeat() -> Result<()> {
    let surface = Surface {
        double_sided: 1,
        ..Default::default()
    };
    ensure!(bytemuck::bytes_of(&surface).ends_with(&1u32.to_le_bytes()));
    let mut bake = Bake {
        materials: vec![surface],
        ..Bake::default()
    };
    ensure!(wrap(&mut bake)? == [Repeat; 2]);
    bake.materials[0].wrap = [0, 3];
    ensure!(bake.encode().is_err());
    Ok(())
}
