//! Vela UI painter for packed 0x00RRGGBB software surfaces and captures.
use super::BASIC_LEGACY;
use crate::ui::{Color, Painter, Point, Rect, intersect_rect};

pub struct SoftwareHud<'a, const WIDTH: usize>(pub &'a mut [[u32; WIDTH]]);

impl<'a, const WIDTH: usize> SoftwareHud<'a, WIDTH> {
    /// Wrap the framebuffer with mutable scissor clipping support.
    #[inline]
    pub fn clipped(&mut self) -> ClippedSoftwareHud<'_, WIDTH> {
        ClippedSoftwareHud {
            rows: self.0,
            clip: None,
        }
    }
}

/// Scissor-capable software painter sharing the same SIMD alpha-blend kernel as [`SoftwareHud`].
pub struct ClippedSoftwareHud<'a, const WIDTH: usize> {
    pub rows: &'a mut [[u32; WIDTH]],
    pub clip: Option<Rect>,
}

/// Bit-exact `(src * a + dst * (255 - a) + 127) / 255` over packed `0x00RRGGBB` spans.
/// Uses the exact identity `(x + 127) / 255 == ((x + 128) + ((x + 128) >> 8)) >> 8` for `x <= 65025`.
#[inline]
pub fn blend_span(span: &mut [u32], [r, g, b, a]: Color) {
    if span.is_empty() || a == 0 {
        return;
    }
    if a == 255 {
        span.fill(u32::from_be_bytes([0, r, g, b]));
        return;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    // SAFETY: `aarch64` with `neon` enabled; `blend_span_neon` only reads/writes within `span`.
    unsafe {
        blend_span_neon(span, r, g, b, a);
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    // SAFETY: `x86_64` with `sse2` enabled; `blend_span_sse2` only reads/writes within `span`.
    unsafe {
        blend_span_sse2(span, r, g, b, a);
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(
            target_arch = "x86_64",
            target_feature = "sse2",
            target_endian = "little"
        ),
    )))]
    blend_span_scalar(span, r, g, b, a);
}

#[inline]
fn blend_span_scalar(span: &mut [u32], r: u8, g: u8, b: u8, a: u8) {
    let a16 = u16::from(a);
    let inv = 255 - a16;
    let sr = u16::from(r) * a16 + 128;
    let sg = u16::from(g) * a16 + 128;
    let sb = u16::from(b) * a16 + 128;
    for pixel in span {
        let [_, dr, dg, db] = pixel.to_be_bytes();
        let tr = sr + u16::from(dr) * inv;
        let tg = sg + u16::from(dg) * inv;
        let tb = sb + u16::from(db) * inv;
        *pixel = u32::from_be_bytes([
            0,
            ((tr + (tr >> 8)) >> 8) as u8,
            ((tg + (tg >> 8)) >> 8) as u8,
            ((tb + (tb >> 8)) >> 8) as u8,
        ]);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn blend_span_neon(span: &mut [u32], r: u8, g: u8, b: u8, a: u8) {
    use core::arch::aarch64::*;
    let a16 = u16::from(a);
    let inv = 255 - a;
    // Little-endian memory layout of `0x00RRGGBB` is `[b, g, r, 0]`.
    let src_lanes: [u16; 8] = [
        u16::from(b) * a16 + 128,
        u16::from(g) * a16 + 128,
        u16::from(r) * a16 + 128,
        0,
        u16::from(b) * a16 + 128,
        u16::from(g) * a16 + 128,
        u16::from(r) * a16 + 128,
        0,
    ];
    let inv_lanes: [u8; 8] = [inv, inv, inv, 0, inv, inv, inv, 0];
    // SAFETY: Fixed-size stack arrays matching NEON vector widths.
    let src_v = unsafe { vld1q_u16(src_lanes.as_ptr()) };
    let inv_v = unsafe { vld1_u8(inv_lanes.as_ptr()) };
    let mut ptr = span.as_mut_ptr().cast::<u8>();
    let chunks = span.len() / 4;
    for _ in 0..chunks {
        // SAFETY: `chunks == span.len() / 4`, so `ptr..ptr+16` lies strictly within `span`.
        unsafe {
            let dst = vld1q_u8(ptr);
            let lo = vmlal_u8(src_v, vget_low_u8(dst), inv_v);
            let hi = vmlal_u8(src_v, vget_high_u8(dst), inv_v);
            let lo = vsraq_n_u16::<8>(lo, lo);
            let hi = vsraq_n_u16::<8>(hi, hi);
            let out = vcombine_u8(vshrn_n_u16::<8>(lo), vshrn_n_u16::<8>(hi));
            vst1q_u8(ptr, out);
            ptr = ptr.add(16);
        }
    }
    let rem = chunks * 4;
    if rem < span.len() {
        blend_span_scalar(&mut span[rem..], r, g, b, a);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    target_endian = "little"
))]
#[inline]
unsafe fn blend_span_sse2(span: &mut [u32], r: u8, g: u8, b: u8, a: u8) {
    use core::arch::x86_64::*;
    let a16 = u16::from(a);
    let inv = i16::from(255 - a);
    let sb = (u16::from(b) * a16 + 128) as i16;
    let sg = (u16::from(g) * a16 + 128) as i16;
    let sr = (u16::from(r) * a16 + 128) as i16;
    // SAFETY: SSE2 is enabled for the whole build by this function's `cfg`.
    let (zero, src_v, inv_v) = unsafe {
        (
            _mm_setzero_si128(),
            _mm_set_epi16(0, sr, sg, sb, 0, sr, sg, sb),
            _mm_set_epi16(0, inv, inv, inv, 0, inv, inv, inv),
        )
    };
    let mut ptr = span.as_mut_ptr().cast::<__m128i>();
    let chunks = span.len() / 4;
    for _ in 0..chunks {
        // SAFETY: `chunks == span.len() / 4`, unaligned load/store of 16 bytes within `span`.
        unsafe {
            let dst = _mm_loadu_si128(ptr);
            let lo = _mm_add_epi16(src_v, _mm_mullo_epi16(_mm_unpacklo_epi8(dst, zero), inv_v));
            let hi = _mm_add_epi16(src_v, _mm_mullo_epi16(_mm_unpackhi_epi8(dst, zero), inv_v));
            let lo = _mm_srli_epi16::<8>(_mm_add_epi16(lo, _mm_srli_epi16::<8>(lo)));
            let hi = _mm_srli_epi16::<8>(_mm_add_epi16(hi, _mm_srli_epi16::<8>(hi)));
            _mm_storeu_si128(ptr, _mm_packus_epi16(lo, hi));
            ptr = ptr.add(1);
        }
    }
    let rem = chunks * 4;
    if rem < span.len() {
        blend_span_scalar(&mut span[rem..], r, g, b, a);
    }
}

#[inline]
fn fill_rect<const WIDTH: usize>(
    rows: &mut [[u32; WIDTH]],
    rect: Rect,
    clip: Option<Rect>,
    color: Color,
) {
    let [x, y, w, h] = match clip {
        Some(c) => intersect_rect(rect, c),
        None => rect,
    };
    if w <= 0. || h <= 0. || color[3] == 0 {
        return;
    }
    let left = x.round().max(0.) as usize;
    let top = y.round().max(0.) as usize;
    let right = WIDTH.min((x + w).round().max(0.) as usize);
    let bottom = rows.len().min((y + h).round().max(0.) as usize);
    if left >= right || top >= bottom {
        return;
    }
    for row in &mut rows[top..bottom] {
        blend_span(&mut row[left..right], color);
    }
}

fn draw_text(painter: &mut impl Painter, origin: Point, scale: f32, color: Color, label: &str) {
    let [mut x, mut y] = origin;
    for ch in label.chars() {
        if ch == '\n' {
            x = origin[0];
            y += 11. * scale;
            continue;
        }
        let glyph = BASIC_LEGACY
            .get(ch as usize)
            .unwrap_or(&BASIC_LEGACY[b'?' as usize]);
        for (j, &row) in glyph.iter().enumerate() {
            let mut bits = row;
            while bits != 0 {
                let start = bits.trailing_zeros();
                let length = (bits >> start).trailing_ones();
                bits &= !(((1u16 << length) - 1) << start) as u8;
                painter.rect(
                    [
                        x + start as f32 * scale,
                        y + j as f32 * scale,
                        length as f32 * scale,
                        scale,
                    ],
                    color,
                );
            }
        }
        x += 8. * scale;
    }
}

impl<const WIDTH: usize> Painter for SoftwareHud<'_, WIDTH> {
    fn rect(&mut self, rect: Rect, color: Color) {
        fill_rect(self.0, rect, None, color);
    }

    fn text(&mut self, origin: Point, scale: f32, color: Color, label: &str) {
        draw_text(self, origin, scale, color, label);
    }
}

impl<const WIDTH: usize> Painter for ClippedSoftwareHud<'_, WIDTH> {
    fn rect(&mut self, rect: Rect, color: Color) {
        fill_rect(self.rows, rect, self.clip, color);
    }

    fn text(&mut self, origin: Point, scale: f32, color: Color, label: &str) {
        draw_text(self, origin, scale, color, label);
    }

    fn set_clip(&mut self, rect: Option<Rect>) {
        self.clip = rect;
    }
}
