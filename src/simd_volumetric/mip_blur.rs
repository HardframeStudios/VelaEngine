//! Distance filtering of display-linear color, matching the visibility resolve.
//! Vec4 packs RGB and coverage into one SIMD register (NEON/SSE2, scalar on
//! targets without vector support). No allocation when the filter is disabled.
use super::{PixelSlicePtr, frame::smoothstep};
use crate::{software::srgb, workers};
use glam::{Vec2, Vec4};

#[derive(Default)]
pub struct Pyramid {
    pub base: Vec<Vec4>,
    pub half: Vec<Vec4>,
    pub quarter: Vec<Vec4>,
}

pub struct TileWriter(pub *mut Vec4);
// SAFETY: writes require the caller to own a disjoint tile until the join.
unsafe impl Sync for TileWriter {}

impl TileWriter {
    /// # Safety
    /// `i` must be an exclusive pixel in the live, fixed-size base level.
    #[inline]
    pub unsafe fn write(&self, i: usize, value: Vec4) {
        // SAFETY: required by this method's contract.
        unsafe { self.0.add(i).write(value) };
    }
}

/// First reduction masks *before* averaging. Later reductions average the
/// premultiplied values directly. Fold odd edges into the last footprint.
pub fn reduce<const FIRST: bool>(src: &[Vec4], width: usize, dst: &mut Vec<Vec4>) {
    if width < 2 || src.len() / width < 2 || !src.len().is_multiple_of(width) {
        dst.clear();
        return;
    }
    let height = src.len() / width;
    let (w, h) = (width / 2, height / 2);
    dst.resize(w * h, Vec4::ZERO);
    let weight = |c: Vec4| if FIRST { c.with_w(1.) * c.w.min(1.) } else { c };
    for (y, row) in dst.chunks_exact_mut(w).enumerate() {
        let start = 2 * y * width;
        let end = if y + 1 == h {
            src.len()
        } else {
            start + 2 * width
        };
        let rows = &src[start..end];
        for (x, out) in row.iter_mut().enumerate() {
            let a = 2 * x;
            let b = if x + 1 == w { width } else { a + 2 };
            let mut sum = Vec4::ZERO;
            for line in rows.chunks_exact(width) {
                sum += weight(line[a]) + weight(line[a + 1]);
                if b - a == 3 {
                    sum += weight(line[a + 2]);
                }
            }
            *out = sum / ((b - a) * (rows.len() / width)) as f32;
        }
    }
}

#[inline]
pub fn bilinear(level: &[Vec4], w: usize, h: usize, uv: Vec2) -> Vec4 {
    if w == 0 || h == 0 || level.len() < w * h {
        return Vec4::ZERO;
    }
    let max_p = Vec2::new((w - 1) as f32, (h - 1) as f32);
    let p = (uv * Vec2::new(w as f32, h as f32) - Vec2::splat(0.5)).clamp(Vec2::ZERO, max_p);
    let (x, y) = ((p.x as usize).min(w - 1), (p.y as usize).min(h - 1));
    let sample = |j: usize| {
        let row = &level[j * w..][..w];
        row[x].lerp(row[(x + 1).min(w - 1)], p.x - x as f32)
    };
    sample(y).lerp(sample((y + 1).min(h - 1)), p.y - y as f32)
}

impl Pyramid {
    #[inline]
    pub fn sample(&self, w: usize, h: usize, x: usize, y: usize) -> Vec4 {
        let sharp = self.base[y * w + x];
        if sharp.w <= 0. {
            return sharp;
        }
        let uv = Vec2::new((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
        let mut mip = bilinear(&self.half, w / 2, h / 2, uv);
        if sharp.w > 1. {
            mip = mip.lerp(
                bilinear(&self.quarter, w / 4, h / 4, uv),
                smoothstep(1., 2., sharp.w),
            );
        }
        let blend = smoothstep(0., 1., sharp.w) * smoothstep(0., 0.1, mip.w);
        sharp.lerp(mip / mip.w.max(1e-5), blend)
    }

    pub fn resolve(&mut self, pixels: &mut [u8], w: usize, h: usize) {
        if w.min(h) < 4
            || w.checked_mul(h) != Some(self.base.len())
            || self.base.len().checked_mul(3) != Some(pixels.len())
        {
            return;
        }
        reduce::<true>(&self.base, w, &mut self.half);
        reduce::<false>(&self.half, w / 2, &mut self.quarter);
        let out = PixelSlicePtr {
            ptr: pixels.as_mut_ptr(),
            len: pixels.len(),
        };
        workers::parallel_for(h, workers::cpu_count(), |y| {
            // SAFETY: the dimensions were checked above; parallel_for assigns
            // each row once and joins before the output slice is reused.
            let row =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().add(3 * y * w), 3 * w) };
            for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *pixel = srgb(self.sample(w, h, x, y).truncate());
            }
        });
    }
}
