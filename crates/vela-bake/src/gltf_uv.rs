//! The UV mapping a glTF material is baked with, and the maps that fit it.
use anyhow::{Context, Error, Result, ensure};
use gltf::{
    Material,
    json::{Value, deserialize, extensions::texture::TextureTransform},
    texture::{Info, MagFilter, Texture, WrappingMode},
};
use vela::glam::Affine2;
use vela_texture::Wrap;

/// Vela stores one UV stream per primitive: this set, moved by this transform.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialUv {
    pub set: u32,
    pub transform: Affine2,
}

/// The mapping `KHR_texture_transform` describes: scale, then rotation, then offset.
///
/// `u' = cos·sx·u + sin·sy·v + ox`, `v' = −sin·sx·u + cos·sy·v + oy`. The rotation is
/// counter-clockwise for V pointing up. Texture V points down, so the matrix, whose
/// positive angles turn U towards V, gets the negative angle.
pub fn mapping(set: u32, offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> Result<MaterialUv> {
    // Not `-rotation`: no rotation has to stay a positive zero.
    let angle = 0. - rotation;
    let transform = Affine2::from_scale_angle_translation(scale.into(), angle, offset.into());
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

/// How the sampler of a texture goes on beyond its edges, along U and V.
pub fn wraps(texture: &Texture<'_>) -> [Wrap; 2] {
    let sampler = texture.sampler();
    [sampler.wrap_s(), sampler.wrap_t()].map(|mode| match mode {
        WrappingMode::Repeat => Wrap::Repeat,
        WrappingMode::MirroredRepeat => Wrap::Mirror,
        WrappingMode::ClampToEdge => Wrap::Clamp,
    })
}

/// Whether the sampler of a texture asks for hard texels up close.
///
/// Only `magFilter` counts. Some exporters write a nearest `minFilter` next to a linear
/// `magFilter` by default, and the mip chain replaces it for the better.
pub fn magnifies_nearest(texture: &Texture<'_>) -> bool {
    texture.sampler().mag_filter() == Some(MagFilter::Nearest)
}

/// Texture maps of a glTF material, the most visible first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum MapKind {
    BaseColor,
    Emissive,
    MetallicRoughness,
    Normal,
    Occlusion,
}
impl MapKind {
    pub const ALL: [Self; 5] = [
        Self::BaseColor,
        Self::Emissive,
        Self::MetallicRoughness,
        Self::Normal,
        Self::Occlusion,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::BaseColor => "base colour",
            Self::Emissive => "emissive",
            Self::MetallicRoughness => "metallic-roughness",
            Self::Normal => "normal",
            Self::Occlusion => "occlusion",
        }
    }
}

/// The maps of a material that can share one UV stream.
///
/// The first map in the order of [`MapKind`] decides the mapping, and every map
/// with another one is dropped. An emissive map under a black emissive factor is
/// invisible and decides only if there is no other map. The same map decides how all of
/// them go on beyond their edges; the others stay even when they ask for something else.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialMaps {
    pub uv: MaterialUv,
    /// Image of each map that is baked, by [`MapKind`].
    pub kept: [Option<usize>; 5],
    /// Image of each map that needs another UV set or transform.
    pub dropped: [Option<usize>; 5],
    pub wrap: [Wrap; 2],
    /// Kept maps whose own sampler goes on in another way, by [`MapKind`].
    pub rewrapped: [bool; 5],
    /// Kept maps that ask for [hard texels](magnifies_nearest), by [`MapKind`].
    pub nearest: [bool; 5],
}
impl MaterialMaps {
    pub fn new(m: &Material<'_>) -> Result<Self> {
        let pbr = m.pbr_metallic_roughness();
        let extension = "KHR_texture_transform";
        let map = |texture: Texture<'_>, uv: MaterialUv| {
            let image = texture.source().index();
            (image, uv, wraps(&texture), magnifies_nearest(&texture))
        };
        let info = |t: Option<Info<'_>>| {
            t.map(|t| Ok::<_, Error>(map(t.texture(), info_mapping(&t)?)))
                .transpose()
        };
        let normal = m.normal_texture().map(|t| {
            let uv = raw_mapping(t.tex_coord(), t.extension_value(extension))?;
            Ok::<_, Error>(map(t.texture(), uv))
        });
        let occlusion = m.occlusion_texture().map(|t| {
            let uv = raw_mapping(t.tex_coord(), t.extension_value(extension))?;
            Ok::<_, Error>(map(t.texture(), uv))
        });
        let maps = [
            info(pbr.base_color_texture())?,
            info(m.emissive_texture())?,
            info(pbr.metallic_roughness_texture())?,
            normal.transpose()?,
            occlusion.transpose()?,
        ];
        let dark = m.emissive_factor() == [0.; 3];
        let visible = |kind: &MapKind| !(dark && *kind == MapKind::Emissive);
        let first = MapKind::ALL
            .into_iter()
            .filter(visible)
            .chain([MapKind::Emissive])
            .find_map(|kind| maps[kind as usize]);
        let Some((_, uv, wrap, _)) = first else {
            return Ok(Self::default());
        };
        let images = |fits: bool| {
            maps.map(|map| map.filter(|m| (m.1 == uv) == fits).map(|(image, ..)| image))
        };
        Ok(Self {
            uv,
            kept: images(true),
            dropped: images(false),
            wrap,
            rewrapped: maps.map(|map| map.is_some_and(|m| m.1 == uv && m.2 != wrap)),
            nearest: maps.map(|map| map.is_some_and(|m| m.1 == uv && m.3)),
        })
    }
}

/// The mapping of the UV stream of every primitive with this material.
pub fn material_uv_transform(m: &Material<'_>) -> Result<MaterialUv> {
    Ok(MaterialMaps::new(m)?.uv)
}
