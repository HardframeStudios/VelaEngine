//! SIMD-accelerated oriented capsule segment packing for [`crate::hud::Hud::polyline`].

use super::Glyph;

/// Pack connected polyline points into oriented NDC capsule [`Glyph`] records
/// (`rect[3] >= 0.0`) using 4-segment NEON / SSE2 SIMD with scalar tail handling.
pub fn pack_polyline_segments(
    glyphs: &mut Vec<Glyph>,
    points: &[[f32; 2]],
    pixel: [f32; 2],
    viewport: [u32; 2],
    thickness: f32,
    color: [u8; 4],
) {
    let segs = points.len().saturating_sub(1);
    if segs == 0 {
        return;
    }
    let [dx, dy] = pixel;
    let half_r_bits = (thickness * 0.5).to_bits();
    let vp_bits = viewport[0].clamp(1, 65535) | (viewport[1].clamp(1, 65535) << 16);
    let rows = [half_r_bits, vp_bits];
    glyphs.reserve(segs);

    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vaddq_f32, vbslq_f32, vcltq_f32, vdupq_n_f32, vld2q_f32, vmaxq_f32, vmulq_f32,
            vst1q_f32, vsubq_f32,
        };
        // SAFETY: NEON is mandatory on `aarch64`; `i + 4 <= segs` guarantees both
        // `points[i..i+4]` (8 `f32`s) and `points[i+1..i+5]` (8 `f32`s) are in-bounds.
        unsafe {
            let vdx = vdupq_n_f32(dx);
            let vdy = vdupq_n_f32(dy);
            let vneg1 = vdupq_n_f32(-1.0);
            let vpos1 = vdupq_n_f32(1.0);
            let vzero = vdupq_n_f32(0.0);
            let ptr = points.as_ptr().cast::<f32>();
            while i + 4 <= segs {
                let p0 = vld2q_f32(ptr.add(i * 2));
                let p1 = vld2q_f32(ptr.add((i + 1) * 2));
                // Orient each segment so `ay >= by`, making `(by - ay) * dy >= 0.0`.
                let swap = vcltq_f32(p0.1, p1.1);
                let ax = vbslq_f32(swap, p1.0, p0.0);
                let ay = vbslq_f32(swap, p1.1, p0.1);
                let bx = vbslq_f32(swap, p0.0, p1.0);
                let by = vbslq_f32(swap, p0.1, p1.1);
                let rx = vaddq_f32(vmulq_f32(ax, vdx), vneg1);
                let ry = vaddq_f32(vmulq_f32(ay, vdy), vpos1);
                let rw = vmulq_f32(vsubq_f32(bx, ax), vdx);
                let rh = vmaxq_f32(vmulq_f32(vsubq_f32(by, ay), vdy), vzero);
                let mut x_a = [0.0f32; 4];
                let mut y_a = [0.0f32; 4];
                let mut w_a = [0.0f32; 4];
                let mut h_a = [0.0f32; 4];
                vst1q_f32(x_a.as_mut_ptr(), rx);
                vst1q_f32(y_a.as_mut_ptr(), ry);
                vst1q_f32(w_a.as_mut_ptr(), rw);
                vst1q_f32(h_a.as_mut_ptr(), rh);
                for lane in 0..4 {
                    if x_a[lane].is_finite()
                        && y_a[lane].is_finite()
                        && w_a[lane].is_finite()
                        && h_a[lane].is_finite()
                    {
                        glyphs.push(Glyph {
                            rect: [x_a[lane], y_a[lane], w_a[lane], h_a[lane]],
                            color,
                            rows,
                        });
                    }
                }
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_cmplt_ps, _mm_loadu_ps, _mm_max_ps,
            _mm_mul_ps, _mm_or_ps, _mm_set1_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_sub_ps,
        };
        // SAFETY: SSE2 is mandatory on `x86_64`; `i + 4 <= segs` keeps 5 points in-bounds.
        unsafe {
            let vdx = _mm_set1_ps(dx);
            let vdy = _mm_set1_ps(dy);
            let vneg1 = _mm_set1_ps(-1.0);
            let vpos1 = _mm_set1_ps(1.0);
            let vzero = _mm_set1_ps(0.0);
            let ptr = points.as_ptr().cast::<f32>();
            while i + 4 <= segs {
                let a01 = _mm_loadu_ps(ptr.add(i * 2));
                let a23 = _mm_loadu_ps(ptr.add(i * 2 + 4));
                let b01 = _mm_loadu_ps(ptr.add(i * 2 + 2));
                let b23 = _mm_loadu_ps(ptr.add(i * 2 + 6));
                let p0x = _mm_shuffle_ps::<0x88>(a01, a23);
                let p0y = _mm_shuffle_ps::<0xdd>(a01, a23);
                let p1x = _mm_shuffle_ps::<0x88>(b01, b23);
                let p1y = _mm_shuffle_ps::<0xdd>(b01, b23);
                let swap = _mm_cmplt_ps(p0y, p1y);
                let ax = _mm_or_ps(_mm_and_ps(swap, p1x), _mm_andnot_ps(swap, p0x));
                let ay = _mm_or_ps(_mm_and_ps(swap, p1y), _mm_andnot_ps(swap, p0y));
                let bx = _mm_or_ps(_mm_and_ps(swap, p0x), _mm_andnot_ps(swap, p1x));
                let by = _mm_or_ps(_mm_and_ps(swap, p0y), _mm_andnot_ps(swap, p1y));
                let rx = _mm_add_ps(_mm_mul_ps(ax, vdx), vneg1);
                let ry = _mm_add_ps(_mm_mul_ps(ay, vdy), vpos1);
                let rw = _mm_mul_ps(_mm_sub_ps(bx, ax), vdx);
                let rh = _mm_max_ps(_mm_mul_ps(_mm_sub_ps(by, ay), vdy), vzero);
                let mut x_a = [0.0f32; 4];
                let mut y_a = [0.0f32; 4];
                let mut w_a = [0.0f32; 4];
                let mut h_a = [0.0f32; 4];
                _mm_storeu_ps(x_a.as_mut_ptr(), rx);
                _mm_storeu_ps(y_a.as_mut_ptr(), ry);
                _mm_storeu_ps(w_a.as_mut_ptr(), rw);
                _mm_storeu_ps(h_a.as_mut_ptr(), rh);
                for lane in 0..4 {
                    if x_a[lane].is_finite()
                        && y_a[lane].is_finite()
                        && w_a[lane].is_finite()
                        && h_a[lane].is_finite()
                    {
                        glyphs.push(Glyph {
                            rect: [x_a[lane], y_a[lane], w_a[lane], h_a[lane]],
                            color,
                            rows,
                        });
                    }
                }
                i += 4;
            }
        }
    }
    while i < segs {
        let [mut ax, mut ay] = points[i];
        let [mut bx, mut by] = points[i + 1];
        if ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite() {
            if ay < by {
                std::mem::swap(&mut ax, &mut bx);
                std::mem::swap(&mut ay, &mut by);
            }
            glyphs.push(Glyph {
                rect: [
                    ax * dx - 1.,
                    ay * dy + 1.,
                    (bx - ax) * dx,
                    ((by - ay) * dy).max(0.0),
                ],
                color,
                rows,
            });
        }
        i += 1;
    }
}
