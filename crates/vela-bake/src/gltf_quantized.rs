//! Vertex attributes in the component types `KHR_mesh_quantization` adds.
//!
//! The scale and offset of quantized positions are part of a node, those of quantized
//! texture coordinates part of `KHR_texture_transform`: neither is applied here.
use super::read::column;
use anyhow::{Result, bail};
use bytemuck::{AnyBitPattern, NoUninit};
use gltf::{
    accessor::{Accessor, DataType as D, Dimensions as Dim, Item},
    mesh::Semantic,
};
use std::borrow::Cow;

/// Whether glTF, with the extension, allows this accessor for the attribute.
pub fn is_valid(semantic: &Semantic, a: &Accessor<'_>) -> bool {
    let (kind, dimensions) = (a.data_type(), a.dimensions());
    let signed = matches!(kind, D::I8 | D::I16);
    let short = signed || matches!(kind, D::U8 | D::U16);
    match semantic {
        Semantic::Positions => dimensions == Dim::Vec3 && (kind == D::F32 || short),
        Semantic::Normals => {
            dimensions == Dim::Vec3 && (kind == D::F32 || (signed && a.normalized()))
        }
        Semantic::Tangents => {
            dimensions == Dim::Vec4 && (kind == D::F32 || (signed && a.normalized()))
        }
        Semantic::TexCoords(_) => dimensions == Dim::Vec2 && (kind == D::F32 || short),
        // The extension leaves colours as they are.
        _ => matches!(dimensions, Dim::Vec3 | Dim::Vec4) && matches!(kind, D::F32 | D::U8 | D::U16),
    }
}

/// Elements `skip..skip + count` as floats, normalized if the accessor says so.
pub fn vectors<'a, const N: usize>(
    a: &Accessor<'_>,
    buffers: &'a [Cow<'_, [u8]>],
    skip: usize,
    count: usize,
) -> Result<Cow<'a, [[f32; N]]>>
where
    [f32; N]: Item + AnyBitPattern + NoUninit,
    [i8; N]: Item + AnyBitPattern + NoUninit,
    [u8; N]: Item + AnyBitPattern + NoUninit,
    [i16; N]: Item + AnyBitPattern + NoUninit,
    [u16; N]: Item + AnyBitPattern + NoUninit,
{
    // The lowest signed number is one step below -1.
    macro_rules! floats {
        ($t:ty) => {{
            let max = if a.normalized() {
                f32::from(<$t>::MAX)
            } else {
                1.
            };
            let low = if a.normalized() { -1. } else { f32::MIN };
            let convert = |v: &[$t; N]| v.map(|c| (f32::from(c) / max).max(low));
            let values = column::<[$t; N]>(a, buffers, skip, count)?;
            Cow::Owned(values.iter().map(convert).collect())
        }};
    }
    Ok(match a.data_type() {
        D::F32 => column(a, buffers, skip, count)?,
        D::I8 => floats!(i8),
        D::U8 => floats!(u8),
        D::I16 => floats!(i16),
        D::U16 => floats!(u16),
        D::U32 => bail!("invalid component type"),
    })
}

/// Like [`vectors`], for normals and tangents: a quantized vector is only nearly of
/// length one, so its first three components are normalized. Floats stay as they are.
pub fn directions<'a, const N: usize>(
    a: &Accessor<'_>,
    buffers: &'a [Cow<'_, [u8]>],
    skip: usize,
    count: usize,
) -> Result<Cow<'a, [[f32; N]]>>
where
    [f32; N]: Item + AnyBitPattern + NoUninit,
    [i8; N]: Item + AnyBitPattern + NoUninit,
    [u8; N]: Item + AnyBitPattern + NoUninit,
    [i16; N]: Item + AnyBitPattern + NoUninit,
    [u16; N]: Item + AnyBitPattern + NoUninit,
{
    let mut values = vectors(a, buffers, skip, count)?;
    if a.data_type() != D::F32 {
        for v in values.to_mut() {
            let length = v.iter().take(3).map(|c| c * c).sum::<f32>().sqrt();
            if length > 0. {
                v.iter_mut().take(3).for_each(|c| *c /= length);
            }
        }
    }
    Ok(values)
}
