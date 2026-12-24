//! Bulk reads of accessor elements. The gltf crate decodes one element per
//! iterator step; whole columns of plain numbers can be borrowed instead.
use anyhow::{Context, Result, ensure};
use bytemuck::{AnyBitPattern, NoUninit};
use gltf::accessor::{Accessor, Item, Iter};
use std::borrow::Cow;

/// Elements `skip..skip + count` of an accessor whose element type is `T`.
///
/// Borrows a packed, aligned column and copies the others. Sparse accessors and
/// big-endian hosts go through the gltf crate.
pub fn column<'a, T>(
    a: &Accessor<'_>,
    buffers: &'a [Cow<'_, [u8]>],
    skip: usize,
    count: usize,
) -> Result<Cow<'a, [T]>>
where
    T: Item + AnyBitPattern + NoUninit,
{
    ensure!(
        a.size() == size_of::<T>()
            && count != 0
            && skip.checked_add(count).is_some_and(|end| end <= a.count()),
        "invalid accessor range"
    );
    let view = a.view().filter(|_| a.sparse().is_none());
    let Some(view) = view.filter(|_| cfg!(target_endian = "little")) else {
        let items = Iter::<T>::new(a.clone(), |b| buffers.get(b.index()).map(AsRef::as_ref));
        let items = items.context("invalid accessor")?.skip(skip).take(count);
        return Ok(Cow::Owned(items.collect()));
    };
    let stride = view.stride().unwrap_or(a.size());
    let start = view.offset() + a.offset() + skip * stride;
    let bytes = buffers
        .get(view.buffer().index())
        .and_then(|b| b.get(start..start + (count - 1) * stride + a.size()))
        .context("invalid accessor extent")?;
    Ok(if stride != a.size() {
        let element = |row: &[u8]| bytemuck::pod_read_unaligned(&row[..size_of::<T>()]);
        Cow::Owned(bytes.chunks(stride).map(element).collect())
    } else if let Ok(packed) = bytemuck::try_cast_slice(bytes) {
        Cow::Borrowed(packed)
    } else {
        Cow::Owned(bytemuck::pod_collect_to_vec(bytes))
    })
}
