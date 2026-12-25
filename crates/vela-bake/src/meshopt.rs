//! Decoder of the streams of `KHR_meshopt_compression` and `EXT_meshopt_compression`, in safe Rust.
//!
//! The formats: <https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_meshopt_compression/README.md>.
//! Every version of a stream is read: the glTF ones, and what meshoptimizer writes to files of other kinds.
//! A broken stream gives an error. Nothing here allocates: the caller brings the
//! target, and [`Layout::smallest`] tells beforehand whether a stream can fill it.
use anyhow::{Context, Result, bail, ensure};
use std::array::from_fn;

/// Elements whose bytes share one mode.
pub const GROUP: usize = 16;
/// Bytes of a decoded vertex block, and its largest number of elements.
pub const BLOCK_BYTES: usize = 8192;
pub const BLOCK_ELEMENTS: usize = 256;
/// Smallest tail of a vertex stream. It ends with the element before the first one.
pub const VERTEX_TAIL: usize = 32;
/// The codeaux table that ends a triangle stream.
pub const TRIANGLE_TAIL: usize = 16;
/// Zeros that end an index sequence.
pub const SEQUENCE_TAIL: usize = 4;
pub const VERTEX_HEADER: u8 = 0xa0;
/// Version 1 of the vertex stream, what current encoders write by default. Not in the older extension.
pub const VERTEX_HEADER_1: u8 = 0xa1;
/// Smallest tail of version 1: the element before the first one, then a [`Channel`] for every four bytes.
pub const VERTEX_TAIL_1: usize = 24;
pub const TRIANGLE_HEADER: u8 = 0xe1;
/// Version 0 of the triangle stream has two more recent vertices in place of the steps by one.
pub const TRIANGLE_HEADER_0: u8 = 0xe0;
pub const SEQUENCE_HEADER: u8 = 0xd1;
/// Version 0 of the index sequence. Only the number differs.
pub const SEQUENCE_HEADER_0: u8 = 0xd0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Vertex attributes, or any other elements of a multiple of four bytes.
    Attributes,
    /// An index buffer of a triangle list.
    Triangles,
    /// Any other index buffer.
    Indices,
}

impl Mode {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "ATTRIBUTES" => Self::Attributes,
            "TRIANGLES" => Self::Triangles,
            "INDICES" => Self::Indices,
            _ => return None,
        })
    }
}

/// What turns the decoded bytes of [`Mode::Attributes`] into the attribute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Filter {
    #[default]
    None,
    /// Unit vectors in signed normalized bytes or shorts; the fourth component is kept.
    Octahedral,
    /// Unit quaternions in signed normalized shorts.
    Quaternion,
    /// Floats out of a 24-bit mantissa and an 8-bit exponent.
    Exponential,
    /// Colours with alpha in unsigned normalized bytes or shorts, stored as YCoCg.
    Color,
}

impl Filter {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "NONE" => Self::None,
            "OCTAHEDRAL" => Self::Octahedral,
            "QUATERNION" => Self::Quaternion,
            "EXPONENTIAL" => Self::Exponential,
            "COLOR" => Self::Color,
            _ => return None,
        })
    }
}

/// How a stream is packed. The fields of the glTF extension, checked by [`Layout::size`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub mode: Mode,
    pub filter: Filter,
    /// Bytes of an element.
    pub stride: usize,
    pub count: usize,
}

impl Layout {
    /// Bytes of the decoded data, if the format allows this layout.
    pub fn size(&self) -> Result<usize> {
        let Self {
            mode,
            filter,
            stride,
            count,
        } = *self;
        let valid = match mode {
            Mode::Attributes => (4..=256).contains(&stride) && stride.is_multiple_of(4),
            Mode::Triangles => matches!(stride, 2 | 4) && count.is_multiple_of(3),
            Mode::Indices => matches!(stride, 2 | 4),
        };
        ensure!(valid, "invalid meshopt layout: {count} x {stride} bytes");
        let filtered = match filter {
            Filter::None => true,
            Filter::Octahedral | Filter::Color => {
                mode == Mode::Attributes && matches!(stride, 4 | 8)
            }
            Filter::Quaternion => mode == Mode::Attributes && stride == 8,
            Filter::Exponential => mode == Mode::Attributes,
        };
        ensure!(filtered, "invalid meshopt filter {filter:?} for {mode:?}");
        count.checked_mul(stride).context("oversized meshopt data")
    }

    /// Elements of a full vertex block.
    pub fn block(&self) -> usize {
        (BLOCK_BYTES / self.stride / GROUP * GROUP).min(BLOCK_ELEMENTS)
    }

    /// Bytes of the shortest stream of any version with this layout, which [`Layout::size`] accepted.
    ///
    /// A shorter one is broken, so no stream can ask for more than 1024 times its size.
    pub fn smallest(&self) -> usize {
        match self.mode {
            Mode::Attributes => {
                // Version 1 can leave out a block but for two bits of every byte of an element.
                let controls = self.count.div_ceil(self.block()) * (self.stride / 4);
                let tail = (self.stride + self.stride / 4).max(VERTEX_TAIL_1);
                // Without elements the tail of version 0 can be the shorter one.
                1 + (controls + tail).min(controls * 4 + self.stride.max(VERTEX_TAIL))
            }
            Mode::Triangles => 1 + self.count / 3 + TRIANGLE_TAIL,
            Mode::Indices => 1 + self.count + SEQUENCE_TAIL,
        }
    }
}

/// Decode a whole stream into `target`, whose size is [`Layout::size`].
pub fn decode(layout: Layout, source: &[u8], target: &mut [u8]) -> Result<()> {
    ensure!(target.len() == layout.size()?, "invalid meshopt target");
    ensure!(source.len() >= layout.smallest(), "truncated meshopt data");
    match layout.mode {
        Mode::Attributes if source.first() == Some(&VERTEX_HEADER_1) => {
            vertices_1(layout, source, target)?
        }
        Mode::Attributes => vertices(layout, source, target)?,
        Mode::Triangles => triangles(layout.stride, source, target)?,
        Mode::Indices => sequence(layout.stride, source, target)?,
    }
    match (layout.filter, layout.stride) {
        (Filter::None, _) => {}
        (Filter::Octahedral, 4) => {
            for v in target.as_chunks_mut::<4>().0 {
                let [x, y, z] = octahedral([v[0], v[1], v[2]].map(|c| c as i8 as f32), 127.);
                (v[0], v[1], v[2]) = (x as i8 as u8, y as i8 as u8, z as i8 as u8);
            }
        }
        (Filter::Octahedral, _) => {
            for v in target.as_chunks_mut::<8>().0 {
                let [x, y, z, w] = shorts(*v);
                let [x, y, z] = octahedral([x, y, z].map(f32::from), 32767.).map(|c| c as i16);
                *v = short_bytes([x, y, z, w]);
            }
        }
        (Filter::Quaternion, _) => {
            for v in target.as_chunks_mut::<8>().0 {
                *v = short_bytes(quaternion(shorts(*v)));
            }
        }
        (Filter::Exponential, _) => {
            for v in target.as_chunks_mut::<4>().0 {
                *v = exponential(i32::from_le_bytes(*v))?.to_le_bytes();
            }
        }
        (Filter::Color, 4) => {
            for v in target.as_chunks_mut::<4>().0 {
                let [y, co, cg, a] = *v;
                let v4 = [y.into(), (co as i8).into(), (cg as i8).into(), a.into()];
                *v = color(v4, 255.)?.map(|c| c as u8);
            }
        }
        (Filter::Color, _) => {
            for v in target.as_chunks_mut::<8>().0 {
                let [y, co, cg, a] = shorts(*v);
                let v4 = [(y as u16).into(), co.into(), cg.into(), (a as u16).into()];
                *v = short_bytes(color(v4, 65535.)?.map(|c| c as i16));
            }
        }
    }
    Ok(())
}

/// Take `n` bytes off the front of `data`.
pub fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    data.split_off(..n).context("truncated meshopt data")
}

/// The sign is in the lowest bit.
pub fn unzigzag(v: u32) -> u32 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// Each byte of an element is a difference to the element before it. A block
/// stores all first bytes, then all second bytes and so on.
pub fn vertices(layout: Layout, source: &[u8], target: &mut [u8]) -> Result<()> {
    let stride = layout.stride;
    let (&header, data) = source.split_first().context("empty meshopt data")?;
    ensure!(
        header == VERTEX_HEADER,
        "unsupported meshopt vertex format {header:#04x}"
    );
    let end = data.len().checked_sub(stride.max(VERTEX_TAIL));
    let (mut data, tail) = data.split_at(end.context("truncated meshopt data")?);
    let mut last = [0u8; 256];
    let last = &mut last[..stride];
    last.copy_from_slice(&tail[tail.len() - stride..]);
    let mut deltas = [0u8; BLOCK_ELEMENTS];
    for rows in target.chunks_mut(layout.block() * stride) {
        let groups = (rows.len() / stride).div_ceil(GROUP);
        for (byte, last) in last.iter_mut().enumerate() {
            let modes = take(&mut data, groups.div_ceil(4))?;
            for (i, group) in deltas.as_chunks_mut().0[..groups].iter_mut().enumerate() {
                match modes[i / 4] >> (i % 4 * 2) & 3 {
                    0 => group.fill(0),
                    1 => packed::<2>(&mut data, group)?,
                    2 => packed::<4>(&mut data, group)?,
                    _ => group.copy_from_slice(take(&mut data, GROUP)?),
                }
            }
            for (row, &delta) in rows.chunks_exact_mut(stride).zip(&deltas) {
                *last = last.wrapping_add((delta >> 1) ^ (delta & 1).wrapping_neg());
                row[byte] = *last;
            }
        }
    }
    ensure!(data.is_empty(), "meshopt data has a wrong length");
    Ok(())
}

/// How version 1 undoes the differences of four bytes of an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Bytes,
    Shorts,
    /// Exclusive or with the element before, turned by this many bits.
    Xor(u32),
}

impl Channel {
    pub fn parse(code: u8) -> Result<Self> {
        Ok(match code & 3 {
            0 => Self::Bytes,
            1 => Self::Shorts,
            2 => Self::Xor(u32::from(code >> 4)),
            _ => bail!("unsupported meshopt channel {code:#04x}"),
        })
    }

    /// The element after `last`.
    pub fn next(self, last: [u8; 4], delta: [u8; 4]) -> [u8; 4] {
        match self {
            Self::Bytes => std::array::from_fn(|i| {
                last[i].wrapping_add((delta[i] >> 1) ^ (delta[i] & 1).wrapping_neg())
            }),
            Self::Shorts => {
                let [a, b] = [0, 2].map(|i| {
                    let last = u16::from_le_bytes([last[i], last[i + 1]]);
                    let delta = u16::from_le_bytes([delta[i], delta[i + 1]]);
                    last.wrapping_add((delta >> 1) ^ (delta & 1).wrapping_neg())
                        .to_le_bytes()
                });
                [a[0], a[1], b[0], b[1]]
            }
            Self::Xor(turn) => {
                let delta = u32::from_le_bytes(delta).rotate_right(turn);
                (delta ^ u32::from_le_bytes(last)).to_le_bytes()
            }
        }
    }
}

/// [`vertices`] of version 1. Every four bytes of an element say how their differences are
/// taken, and in every block each byte says how it is stored: packed, as it is, or not at all.
pub fn vertices_1(layout: Layout, source: &[u8], target: &mut [u8]) -> Result<()> {
    let (stride, words) = (layout.stride, layout.stride / 4);
    let (_, data) = source.split_first().context("empty meshopt data")?;
    let end = data.len().checked_sub((stride + words).max(VERTEX_TAIL_1));
    let (mut data, tail) = data.split_at(end.context("truncated meshopt data")?);
    let (last, channels) = tail[tail.len() - stride - words..].split_at(stride);
    let mut state = [[0u8; 4]; 64];
    let state = &mut state[..words];
    state.copy_from_slice(last.as_chunks().0);
    let mut deltas = [[0u8; BLOCK_ELEMENTS]; 4];
    for rows in target.chunks_mut(layout.block() * stride) {
        let count = rows.len() / stride;
        let controls = take(&mut data, words)?;
        for (word, (last, &control)) in state.iter_mut().zip(controls).enumerate() {
            for (byte, deltas) in deltas.iter_mut().enumerate() {
                match control >> (byte * 2) & 3 {
                    3 => deltas[..count].copy_from_slice(take(&mut data, count)?),
                    2 => deltas[..count].fill(0),
                    wide => groups(&mut data, wide, count.div_ceil(GROUP), deltas)?,
                }
            }
            let channel = Channel::parse(channels[word])?;
            for (i, row) in rows.chunks_exact_mut(stride).enumerate() {
                *last = channel.next(*last, std::array::from_fn(|byte| deltas[byte][i]));
                row[word * 4..][..4].copy_from_slice(last);
            }
        }
    }
    ensure!(data.is_empty(), "meshopt data has a wrong length");
    Ok(())
}

/// The groups of one byte in version 1: of 0, 1, 2 or 4 bits, `wide` of 1, 2, 4 or 8.
pub fn groups(
    data: &mut &[u8],
    wide: u8,
    count: usize,
    deltas: &mut [u8; BLOCK_ELEMENTS],
) -> Result<()> {
    let modes = take(data, count.div_ceil(4))?;
    for (i, group) in deltas.as_chunks_mut().0[..count].iter_mut().enumerate() {
        match (modes[i / 4] >> (i % 4 * 2) & 3) + wide {
            0 => group.fill(0),
            1 => {
                // The only ones with the lowest bit first.
                let bits = take(data, GROUP / 8)?;
                for (i, value) in group.iter_mut().enumerate() {
                    *value = bits[i / 8] >> (i % 8) & 1;
                    if *value == 1 {
                        *value = take(data, 1)?[0];
                    }
                }
            }
            2 => packed::<2>(data, group)?,
            3 => packed::<4>(data, group)?,
            _ => group.copy_from_slice(take(data, GROUP)?),
        }
    }
    Ok(())
}

/// Sixteen numbers of `BITS` bits, the highest first. The largest one says that
/// the number follows as a byte of its own.
pub fn packed<const BITS: usize>(data: &mut &[u8], group: &mut [u8; GROUP]) -> Result<()> {
    let escape = (1u8 << BITS) - 1;
    let short = take(data, GROUP * BITS / 8)?;
    for (&byte, values) in short.iter().zip(group.chunks_exact_mut(8 / BITS)) {
        for (i, value) in values.iter_mut().enumerate() {
            *value = byte >> (8 - BITS * (i + 1)) & escape;
            if *value == escape {
                *value = take(data, 1)?[0];
            }
        }
    }
    Ok(())
}

/// A variable-length number, seven bits per byte, the lowest first.
pub fn number(data: &mut &[u8]) -> Result<u32> {
    let mut value = 0;
    for shift in (0..32).step_by(7) {
        let byte = take(data, 1)?[0];
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    bail!("oversized number in meshopt data")
}

/// Write an index of two or four bytes. One that does not fit is an error.
pub fn store(target: &mut [u8], index: u32) -> Result<()> {
    if target.len() == 2 {
        let short = u16::try_from(index);
        let short = short.with_context(|| format!("index {index} does not fit 16 bits"))?;
        target.copy_from_slice(&short.to_le_bytes());
    } else {
        target.copy_from_slice(&index.to_le_bytes());
    }
    Ok(())
}

/// The last `N` values, `N` a power of two.
#[derive(Clone, Copy, Debug)]
pub struct Recent<T, const N: usize> {
    pub values: [T; N],
    pub next: usize,
}

impl<T: Copy, const N: usize> Recent<T, N> {
    pub fn filled(value: T) -> Self {
        Self {
            values: [value; N],
            next: 0,
        }
    }
    pub fn push(&mut self, value: T) {
        self.values[self.next % N] = value;
        self.next += 1;
    }
    /// The value pushed `age` pushes before the last one.
    pub fn get(&self, age: usize) -> T {
        self.values[self.next.wrapping_sub(1 + age) % N]
    }
}

/// One code byte per triangle: an edge of a recent triangle and a vertex, or three vertices.
pub fn triangles(stride: usize, source: &[u8], target: &mut [u8]) -> Result<()> {
    let (&header, data) = source.split_first().context("empty meshopt data")?;
    // The last code for a recent vertex; 13 and 14 are steps by one since version 1.
    let oldest = match header {
        TRIANGLE_HEADER => 12,
        TRIANGLE_HEADER_0 => 14,
        _ => bail!("unsupported meshopt index format {header:#04x}"),
    };
    let count = target.len() / (stride * 3);
    let end = data.len().checked_sub(TRIANGLE_TAIL);
    let (mut data, table) = data.split_at(end.context("truncated meshopt data")?);
    let codes = take(&mut data, count)?;
    // Only a broken stream reads an entry before it is written: no vertex has this number.
    let mut edges = Recent::<_, 16>::filled([u32::MAX; 2]);
    let mut recent = Recent::<_, 16>::filled(u32::MAX);
    // The next vertex nobody used yet, and the last one stored as a difference.
    let (mut next, mut last) = (0u32, 0u32);
    let fresh = |next: &mut u32| {
        let index = *next;
        *next = next.wrapping_add(1);
        index
    };
    for (&code, out) in codes.iter().zip(target.chunks_exact_mut(stride * 3)) {
        let (edge, vertex) = (usize::from(code >> 4), usize::from(code & 15));
        let triangle = if edge < 15 {
            let [a, b] = edges.get(edge);
            let c = match vertex {
                0 => fresh(&mut next),
                _ if vertex <= oldest => recent.get(vertex),
                _ => {
                    last = last.wrapping_add(match vertex {
                        13 => u32::MAX,
                        14 => 1,
                        _ => unzigzag(number(&mut data)?),
                    });
                    last
                }
            };
            if !(1..=oldest).contains(&vertex) {
                recent.push(c);
            }
            edges.push([c, b]);
            edges.push([a, c]);
            [a, b, c]
        } else {
            // Vertices B and C: 0 is a new one, 15 a stored one, others are recent.
            let pair = if vertex < 14 {
                table[vertex]
            } else {
                take(&mut data, 1)?[0]
            };
            let explicit = vertex >= 14;
            if explicit && pair == 0 {
                next = 0;
            }
            let mut stored = |data: &mut &[u8]| -> Result<u32> {
                last = last.wrapping_add(unzigzag(number(data)?));
                Ok(last)
            };
            let a = if vertex == 15 {
                stored(&mut data)?
            } else {
                fresh(&mut next)
            };
            let mut other = |code: u8| {
                Ok::<_, anyhow::Error>(match code {
                    0 => (fresh(&mut next), true),
                    15 if explicit => (stored(&mut data)?, true),
                    _ => (recent.get(usize::from(code) - 1), false),
                })
            };
            let (b, new_b) = other(pair >> 4)?;
            let (c, new_c) = other(pair & 15)?;
            recent.push(a);
            if new_b {
                recent.push(b);
            }
            if new_c {
                recent.push(c);
            }
            edges.push([b, a]);
            edges.push([c, b]);
            edges.push([a, c]);
            [a, b, c]
        };
        for (out, index) in out.chunks_exact_mut(stride).zip(triangle) {
            store(out, index)?;
        }
    }
    ensure!(data.is_empty(), "meshopt data has a wrong length");
    Ok(())
}

/// Each index is a difference to one of two earlier ones.
pub fn sequence(stride: usize, source: &[u8], target: &mut [u8]) -> Result<()> {
    let (&header, data) = source.split_first().context("empty meshopt data")?;
    ensure!(
        matches!(header, SEQUENCE_HEADER | SEQUENCE_HEADER_0),
        "unsupported meshopt sequence format {header:#04x}"
    );
    let end = data.len().checked_sub(SEQUENCE_TAIL);
    let mut data = &data[..end.context("truncated meshopt data")?];
    let mut last = [0u32; 2];
    for out in target.chunks_exact_mut(stride) {
        let value = number(&mut data)?;
        let last = &mut last[(value & 1) as usize];
        *last = last.wrapping_add(unzigzag(value >> 1));
        store(out, *last)?;
    }
    ensure!(data.is_empty(), "meshopt data has a wrong length");
    Ok(())
}

pub fn shorts(v: [u8; 8]) -> [i16; 4] {
    from_fn(|i| i16::from_le_bytes([v[2 * i], v[2 * i + 1]]))
}

pub fn short_bytes(v: [i16; 4]) -> [u8; 8] {
    from_fn(|i| v[i / 2].to_le_bytes()[i % 2])
}

/// A unit vector times `max` out of two octahedral coordinates and their scale.
pub fn octahedral([x, y, one]: [f32; 3], max: f32) -> [f32; 3] {
    let z = one - x.abs() - y.abs();
    // The lower half is folded over the diagonals.
    let fold = z.min(0.);
    let unfold = |c: f32| if c >= 0. { c + fold } else { c - fold };
    let (x, y) = (unfold(x), unfold(y));
    let scale = max / (x * x + y * y + z * z).sqrt();
    [x, y, z].map(|c| (c * scale).round())
}

/// Three smaller components, and in the fourth short their scale and the place of the largest.
pub fn quaternion([x, y, z, last]: [i16; 4]) -> [i16; 4] {
    let scale = std::f32::consts::FRAC_1_SQRT_2 / f32::from(last | 3);
    let [x, y, z] = [x, y, z].map(|c| f32::from(c) * scale);
    let w = (1. - x * x - y * y - z * z).max(0.).sqrt();
    let mut out = [0; 4];
    for (i, c) in [w, x, y, z].into_iter().enumerate() {
        out[((last & 3) as usize + i) % 4] = (c * 32767.).round() as i16;
    }
    out
}

/// RGBA out of YCoCg and an alpha one bit shorter. The highest bit of the alpha tells the scale of all four.
pub fn color([y, co, cg, a]: [i32; 4], max: f32) -> Result<[i32; 4]> {
    ensure!(a > 0, "a colour without a scale in meshopt data");
    let one = (1 << (i32::BITS - a.leading_zeros())) - 1;
    let a = (a << 1 & one) | (a & 1);
    let scale = max / one as f32;
    Ok([y + co - cg, y + cg, y - co - cg, a].map(|c| (c as f32 * scale + 0.5) as i32))
}

/// `mantissa * 2^exponent` with a finite result.
pub fn exponential(v: i32) -> Result<f32> {
    let (exponent, mantissa) = (v >> 24, v << 8 >> 8);
    ensure!(
        (-126..=127).contains(&exponent),
        "invalid exponent in meshopt data"
    );
    let value = f32::from_bits(((exponent + 127) as u32) << 23) * mantissa as f32;
    ensure!(value.is_finite(), "number out of range in meshopt data");
    Ok(value)
}
