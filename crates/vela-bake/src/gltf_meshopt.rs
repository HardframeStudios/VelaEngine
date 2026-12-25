//! `KHR_meshopt_compression` and `EXT_meshopt_compression`: buffer views whose data is a compressed stream.
//!
//! Such a view points into a buffer for loaders without the extension. That one is
//! often a placeholder without any data, so it is not read at all. Every compressed
//! view moves into one new buffer, and the rest of the import sees a plain document.
use super::Buffers;
use crate::meshopt::{Filter, Layout, Mode, decode};
use anyhow::{Context, Result, ensure};
use gltf::json::{self, Index, Root, Value, validation::USize64};
use std::{borrow::Cow, ops::Range};

/// The newer one first: a view with both is read by it.
pub const NAMES: [&str; 2] = ["KHR_meshopt_compression", "EXT_meshopt_compression"];
/// Decoded views start at multiples of this, enough for every component type.
pub const ALIGNMENT: usize = 4;

/// A compressed view.
#[derive(Clone, Debug)]
pub struct Stream {
    /// One of [`NAMES`].
    pub extension: &'static str,
    /// Index of the buffer view.
    pub view: usize,
    pub layout: Layout,
    /// Where the compressed bytes are.
    pub buffer: usize,
    pub source: Range<usize>,
    /// Where the decoded bytes go in the new buffer.
    pub target: Range<usize>,
}

/// The compressed views of a document.
#[derive(Clone, Debug, Default)]
pub struct Streams {
    pub streams: Vec<Stream>,
    /// Bytes of the new buffer, the last of the document.
    pub size: usize,
    /// Buffers without data to load: the placeholders and the new one.
    pub empty: Vec<bool>,
}

pub fn field(value: &Value, name: &str) -> Result<Option<usize>> {
    let number = |v: &Value| v.as_u64().and_then(|v| usize::try_from(v).ok());
    value
        .get(name)
        .map(|v| number(v).with_context(|| format!("invalid {name}")))
        .transpose()
}

pub fn text<'a>(value: &'a Value, name: &str) -> Result<Option<&'a str>> {
    value
        .get(name)
        .map(|v| v.as_str().with_context(|| format!("invalid {name}")))
        .transpose()
}

impl Stream {
    /// Read the extension of a view. The decoded bytes go to `start`.
    pub fn new(
        root: &Root,
        view: usize,
        (name, extension): (&'static str, &Value),
        start: usize,
    ) -> Result<Self> {
        let required = |name| field(extension, name)?.with_context(|| format!("missing {name}"));
        let mode = text(extension, "mode")?.context("missing mode")?;
        let filter = text(extension, "filter")?.unwrap_or("NONE");
        let layout = Layout {
            mode: Mode::parse(mode).with_context(|| format!("unknown mode {mode}"))?,
            filter: Filter::parse(filter).with_context(|| format!("unknown filter {filter}"))?,
            stride: required("byteStride")?,
            count: required("count")?,
        };
        ensure!(
            layout.filter != Filter::Color || name == NAMES[0],
            "the filter COLOR is not in this extension"
        );
        let size = layout.size()?;
        let parent = &root.buffer_views[view];
        ensure!(
            parent.byte_length.0 == size as u64
                && parent.byte_stride.is_none_or(|s| s.0 == layout.stride),
            "the view does not match its compressed data"
        );
        let buffer = required("buffer")?;
        let from = field(extension, "byteOffset")?.unwrap_or(0);
        let to = from.checked_add(required("byteLength")?);
        let held = root.buffers.get(buffer).context("invalid buffer")?;
        let to = to.filter(|&end| end as u64 <= held.byte_length.0);
        let source = from..to.context("compressed data outside its buffer")?;
        ensure!(
            source.len() >= layout.smallest(),
            "truncated compressed data"
        );
        let end = start.checked_add(size).context("oversized data")?;
        Ok(Self {
            extension: name,
            view,
            layout,
            buffer,
            source,
            target: start..end,
        })
    }
}

impl Streams {
    /// Take the extension out of `root` and point its views to a new, last buffer.
    ///
    /// Fails before anything is allocated if the decoded data exceeds `limit` bytes.
    pub fn detach(root: &mut Root, limit: usize) -> Result<Self> {
        let mut streams = Vec::new();
        let mut size = 0usize;
        for i in 0..root.buffer_views.len() {
            let Some(extensions) = &mut root.buffer_views[i].extensions else {
                continue;
            };
            let mut found = NAMES.map(|name| extensions.others.remove(name).map(|e| (name, e)));
            let Some((name, extension)) = found.iter_mut().find_map(Option::take) else {
                continue;
            };
            let start = size.next_multiple_of(ALIGNMENT);
            let stream = Stream::new(root, i, (name, &extension), start)
                .with_context(|| format!("{name} of buffer view {i}"))?;
            size = stream.target.end;
            ensure!(
                size <= limit,
                "decompressed buffer views exceed the limit of {limit} bytes"
            );
            streams.push(stream);
        }
        let mut empty = vec![false; root.buffers.len()];
        if streams.is_empty() {
            return Ok(Self {
                streams,
                size,
                empty,
            });
        }
        let last = Index::new(u32::try_from(root.buffers.len())?);
        for stream in &streams {
            let view = &mut root.buffer_views[stream.view];
            view.buffer = last;
            view.byte_offset = Some(USize64(stream.target.start as u64));
        }
        for (empty, buffer) in empty.iter_mut().zip(&root.buffers) {
            let Some(extensions) = &buffer.extensions else {
                continue;
            };
            let fallback = |name| extensions.others.get(name)?.get("fallback")?.as_bool();
            *empty = NAMES.into_iter().filter_map(fallback).any(|f| f);
        }
        // Data that something still reads is no placeholder, whatever its flag says.
        let read = root.buffer_views.iter().map(|v| v.buffer.value());
        for buffer in read.chain(streams.iter().map(|s| s.buffer)) {
            if let Some(empty) = empty.get_mut(buffer) {
                *empty = false;
            }
        }
        root.buffers.push(json::Buffer {
            byte_length: USize64(size as u64),
            name: None,
            uri: None,
            extensions: None,
            extras: Default::default(),
        });
        empty.push(true);
        Ok(Self {
            streams,
            size,
            empty,
        })
    }

    /// Fill the new buffer. `buffers` are those of the document, in order.
    pub fn decode(&self, buffers: &mut Buffers<'_>) -> Result<()> {
        if self.streams.is_empty() {
            return Ok(());
        }
        let mut data = vec![0; self.size];
        for s in &self.streams {
            let source = buffers.get(s.buffer).and_then(|b| b.get(s.source.clone()));
            source
                .context("truncated buffer")
                .and_then(|source| decode(s.layout, source, &mut data[s.target.clone()]))
                .with_context(|| format!("{} of buffer view {}", s.extension, s.view))?;
        }
        *buffers.last_mut().context("missing buffer")? = Cow::Owned(data);
        Ok(())
    }
}
