//! Bulk reads of accessor elements. The gltf crate decodes one element per
//! iterator step; whole columns of plain numbers can be borrowed instead.
use super::check_span;
use anyhow::{Context, Result, ensure};
use bytemuck::{AnyBitPattern, NoUninit};
use gltf::{
    accessor::{Accessor, Item, Iter},
    buffer::View,
};
use std::borrow::Cow;

/// Every element lies inside its buffer view, every view inside its buffer, and
/// no offset overflows.
///
/// The gltf crate and [`column`] do plain arithmetic on these numbers, so check
/// each accessor before reading it. Costs a few integer operations.
pub fn check(a: &Accessor<'_>, buffers: &[Cow<'_, [u8]>]) -> Result<()> {
    let span = |v: &View<'_>, offset, size, count| {
        let end = v.offset().checked_add(v.length());
        let data = buffers.get(v.buffer().index());
        ensure!(
            end.zip(data).is_some_and(|(end, data)| end <= data.len()),
            "invalid buffer view"
        );
        check_span(v, offset, size, count)
    };
    ensure!(
        (1..=u32::MAX as usize).contains(&a.count()),
        "invalid accessor count"
    );
    if let Some(v) = a.view() {
        span(&v, a.offset(), a.size(), a.count())?;
    }
    if let Some(s) = a.sparse() {
        ensure!((1..=a.count()).contains(&s.count()), "invalid sparse count");
        let (i, v) = (s.indices(), s.values());
        span(&i.view(), i.offset(), i.index_type().size(), s.count())?;
        span(&v.view(), v.offset(), a.size(), s.count())?;
    }
    Ok(())
}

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
    check(a, buffers)?;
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
