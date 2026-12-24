//! The UV mapping a glTF material is baked with.
use anyhow::{Context, Result, ensure};
use gltf::{
    Material,
    json::{Value, deserialize, extensions::texture::TextureTransform},
    texture::Info,
};
use vela::glam::Affine2;

/// Vela stores one UV stream per primitive: this set, moved by this transform.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialUv {
    pub set: u32,
    pub transform: Affine2,
}

/// The mapping `KHR_texture_transform` describes.
pub fn mapping(set: u32, offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> Result<MaterialUv> {
    let transform = Affine2::from_scale_angle_translation(scale.into(), rotation, offset.into());
    ensure!(transform.is_finite(), "non-finite KHR_texture_transform");
    Ok(MaterialUv { set, transform })
}

/// Mapping of a map whose extension the gltf crate parses.
pub fn info_mapping(t: &Info<'_>) -> Result<MaterialUv> {
    t.texture_transform().map_or_else(
        || mapping(t.tex_coord(), [0.; 2], 0., [1.; 2]),
        |xf| {
            let set = xf.tex_coord().unwrap_or(t.tex_coord());
            mapping(set, xf.offset(), xf.rotation(), xf.scale())
        },
    )
}

/// Mapping of a normal or occlusion map: the gltf crate leaves their extension as JSON.
pub fn raw_mapping(set: u32, extension: Option<&Value>) -> Result<MaterialUv> {
    let xf: TextureTransform = extension
        .cloned()
        .map(deserialize::from_value)
        .transpose()
        .context("invalid KHR_texture_transform")?
        .unwrap_or_default();
    mapping(
        xf.tex_coord.unwrap_or(set),
        xf.offset.0,
        xf.rotation.0,
        xf.scale.0,
    )
}

/// Resolve overrides before comparing maps, including the identity mapping of
/// slots without the extension.
pub fn material_uv_transform(m: &Material<'_>) -> Result<MaterialUv> {
    let pbr = m.pbr_metallic_roughness();
    let extension = "KHR_texture_transform";
    let maps = [
        pbr.base_color_texture().map(|t| info_mapping(&t)),
        pbr.metallic_roughness_texture().map(|t| info_mapping(&t)),
        m.emissive_texture().map(|t| info_mapping(&t)),
        m.normal_texture()
            .map(|t| raw_mapping(t.tex_coord(), t.extension_value(extension))),
        m.occlusion_texture()
            .map(|t| raw_mapping(t.tex_coord(), t.extension_value(extension))),
    ];
    let mut selected = None;
    for uv in maps.into_iter().flatten() {
        let uv = uv?;
        ensure!(
            selected.is_none_or(|other| other == uv),
            "material {:?} requires different UV sets or transforms; Vela stores one UV stream",
            m.index()
        );
        selected = Some(uv);
    }
    Ok(selected.unwrap_or_default())
}
