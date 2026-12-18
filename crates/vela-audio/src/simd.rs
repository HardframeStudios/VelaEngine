//! Stereo accumulation and two-channel FIR. Native targets use baseline
//! instructions only; no feature detection or lazy initialization in render.
use crate::Frame;

/// Keep earlier voices intact if a source lane or its scaled sum overflows.
#[inline]
pub fn add_frame(dst: &mut Frame, src: Frame, gain: Frame) {
    for ((d, s), g) in dst.iter_mut().zip(src).zip(gain) {
        let sum = *d + s * g;
        if sum.is_finite() {
            *d = sum;
        }
    }
}

pub fn add_scalar(dst: &mut [Frame], src: &[Frame], gain: Frame) {
    if gain == [0.; 2] {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        add_frame(d, s, gain);
    }
}
pub fn dot_scalar(pairs: &[Frame], weights: &[f32]) -> Frame {
    let mut sum = [0.; 2];
    for (p, &w) in pairs.iter().zip(weights) {
        sum[0] += p[0] * w;
        sum[1] += p[1] * w;
    }
    sum
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
pub mod native {
    use super::*;
    use std::arch::aarch64::*;
    #[inline]
    pub fn add(dst: &mut [Frame], src: &[Frame], gain: Frame) {
        if gain == [0.; 2] {
            return;
        }
        let n = dst.len().min(src.len());
        let (out, tail) = dst[..n].as_chunks_mut::<2>();
        let (input, rest) = src[..n].as_chunks::<2>();
        let unity = gain == [1.; 2];
        // SAFETY: NEON enabled at compile time. Each chunk is four contiguous
        // floats, the gains are two floats. Unaligned loads/stores are supported;
        // the exclusive destination borrow precludes aliasing either input.
        unsafe {
            let g = vld1_f32(gain.as_ptr());
            let g = vcombine_f32(g, g);
            let mix = |a, v| {
                // Match SSE2 and the scalar tail: an overflowing product
                // must not be rescued by cancellation in a fused add.
                let sum = vaddq_f32(a, if unity { v } else { vmulq_f32(v, g) });
                vbslq_f32(vcaleq_f32(sum, vdupq_n_f32(f32::MAX)), sum, a)
            };
            let (groups, leftover) = out.as_chunks_mut::<4>();
            let (sources, remaining) = input.as_chunks::<4>();
            // Four independent vectors per group; x4 loads/stores cover
            // exactly the eight stereo frames in each non-overlapping group.
            for (d, s) in groups.iter_mut().zip(sources) {
                let p = d.as_mut_ptr().cast();
                let v = vld1q_f32_x4(s.as_ptr().cast());
                let a = vld1q_f32_x4(p);
                vst1q_f32_x4(
                    p,
                    float32x4x4_t(mix(a.0, v.0), mix(a.1, v.1), mix(a.2, v.2), mix(a.3, v.3)),
                );
            }
            for (d, s) in leftover.iter_mut().zip(remaining) {
                let p = d.as_mut_ptr().cast();
                let v = vld1q_f32(s.as_ptr().cast());
                vst1q_f32(p, mix(vld1q_f32(p), v));
            }
        }
        add_scalar(tail, rest, gain);
    }
    /// Fuse the two phase reads with the stereo FIR, keeping only eight
    /// interpolated taps live at once. Preserve `dot`'s reduction order.
    #[inline]
    pub fn phase_dot(
        frames: &[Frame; crate::resample::TAPS],
        a: &crate::resample::Kernel,
        b: &crate::resample::Kernel,
        t: f32,
    ) -> Frame {
        const { assert!(crate::resample::TAPS.is_multiple_of(8)) };
        let samples = frames.as_chunks::<8>().0;
        let phases = a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0);
        // SAFETY: each input is a full eight-element chunk. The two vld2
        // loads each consume four consecutive stereo frames; coefficient
        // loads consume four f32s at offsets zero and four. NEON as above.
        unsafe {
            let mut l = vdupq_n_f32(0.);
            let mut r = l;
            let mut l2 = l;
            let mut r2 = l;
            for (p, (a, b)) in samples.iter().zip(phases) {
                let x = vld2q_f32(p.as_ptr().cast());
                let y = vld2q_f32(p.as_ptr().add(4).cast());
                let a = vld1q_f32_x2(a.as_ptr());
                let b = vld1q_f32_x2(b.as_ptr());
                // Match the dynamic filter's separate multiply and add.
                let u = vaddq_f32(a.0, vmulq_n_f32(vsubq_f32(b.0, a.0), t));
                let v = vaddq_f32(a.1, vmulq_n_f32(vsubq_f32(b.1, a.1), t));
                l = vfmaq_f32(l, x.0, u);
                r = vfmaq_f32(r, x.1, u);
                l2 = vfmaq_f32(l2, y.0, v);
                r2 = vfmaq_f32(r2, y.1, v);
            }
            [vaddvq_f32(vaddq_f32(l, l2)), vaddvq_f32(vaddq_f32(r, r2))]
        }
    }
    #[inline]
    pub fn dot(pairs: &[Frame], weights: &[f32]) -> Frame {
        let n = pairs.len().min(weights.len());
        let (input, tail) = pairs[..n].as_chunks::<4>();
        let (gains, rest) = weights[..n].as_chunks::<4>();
        // SAFETY: vld2 reads exactly four stereo frames and vld1 exactly
        // four coefficients. Both arrays are fixed-size chunks. NEON as above.
        let mut sum = unsafe {
            let mut l = vdupq_n_f32(0.);
            let mut r = l;
            let mut l2 = l;
            let mut r2 = r;
            // Independent partial sums hide FMA latency on long FIRs.
            // Each unrolled load has its own complete four-frame chunk.
            let (pairs, single) = input.as_chunks::<2>();
            let (weights, last) = gains.as_chunks::<2>();
            for ([p, q], [a, b]) in pairs.iter().zip(weights) {
                let x = vld2q_f32(p.as_ptr().cast());
                let y = vld2q_f32(q.as_ptr().cast());
                let u = vld1q_f32(a.as_ptr());
                let v = vld1q_f32(b.as_ptr());
                l = vfmaq_f32(l, x.0, u);
                r = vfmaq_f32(r, x.1, u);
                l2 = vfmaq_f32(l2, y.0, v);
                r2 = vfmaq_f32(r2, y.1, v);
            }
            for (p, w) in single.iter().zip(last) {
                let pair = vld2q_f32(p.as_ptr().cast());
                let g = vld1q_f32(w.as_ptr());
                l = vfmaq_f32(l, pair.0, g);
                r = vfmaq_f32(r, pair.1, g);
            }
            [vaddvq_f32(vaddq_f32(l, l2)), vaddvq_f32(vaddq_f32(r, r2))]
        };
        let extra = dot_scalar(tail, rest);
        sum[0] += extra[0];
        sum[1] += extra[1];
        sum
    }
}
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
pub mod native {
    use super::*;
    use std::arch::x86_64::*;
    #[inline]
    pub fn add(dst: &mut [Frame], src: &[Frame], gain: Frame) {
        if gain == [0.; 2] {
            return;
        }
        let n = dst.len().min(src.len());
        let (out, tail) = dst[..n].as_chunks_mut::<2>();
        let (input, rest) = src[..n].as_chunks::<2>();
        // SAFETY: SSE2 is enabled; paired frames hold exactly four adjacent
        // floats. Unaligned intrinsics and distinct input/output borrows.
        unsafe {
            let g = _mm_setr_ps(gain[0], gain[1], gain[0], gain[1]);
            for (d, s) in out.iter_mut().zip(input) {
                let p = d.as_mut_ptr().cast();
                let v = _mm_loadu_ps(s.as_ptr().cast());
                let old = _mm_loadu_ps(p);
                let sum = _mm_add_ps(old, _mm_mul_ps(v, g));
                let abs = _mm_andnot_ps(_mm_set1_ps(-0.), sum);
                let valid = _mm_cmple_ps(abs, _mm_set1_ps(f32::MAX));
                _mm_storeu_ps(
                    p,
                    _mm_or_ps(_mm_and_ps(valid, sum), _mm_andnot_ps(valid, old)),
                );
            }
        }
        add_scalar(tail, rest, gain);
    }
    #[inline]
    pub fn dot(pairs: &[Frame], weights: &[f32]) -> Frame {
        let n = pairs.len().min(weights.len());
        let (input, tail) = pairs[..n].as_chunks::<4>();
        let (gains, rest) = weights[..n].as_chunks::<4>();
        let mut lanes = [0.; 4];
        // SAFETY: SSE2 enabled. Two unaligned 4-float loads cover exactly
        // the eight floats per chunk; w and lanes each hold four floats.
        unsafe {
            let mut a = _mm_setzero_ps();
            let mut b = a;
            for (p, w) in input.iter().zip(gains) {
                let ptr = p.as_ptr().cast::<f32>();
                let g = _mm_loadu_ps(w.as_ptr());
                a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(ptr), _mm_unpacklo_ps(g, g)));
                b = _mm_add_ps(
                    b,
                    _mm_mul_ps(_mm_loadu_ps(ptr.add(4)), _mm_unpackhi_ps(g, g)),
                );
            }
            _mm_storeu_ps(lanes.as_mut_ptr(), _mm_add_ps(a, b));
        }
        let extra = dot_scalar(tail, rest);
        [
            lanes[0] + lanes[2] + extra[0],
            lanes[1] + lanes[3] + extra[1],
        ]
    }
    /// [`dot`] of `window` with the kernel `a + t * (b - a)`, without writing that
    /// kernel to the stack and loading it back: the same operations in the same
    /// order as `Sinc::interpolate` followed by [`dot`], so the same bits.
    #[inline]
    pub fn phase_dot(
        window: &[Frame; crate::resample::TAPS],
        a: &crate::resample::Kernel,
        b: &crate::resample::Kernel,
        t: f32,
    ) -> Frame {
        let (input, _) = window.as_chunks::<4>();
        let (from, _) = a.as_chunks::<4>();
        let (to, _) = b.as_chunks::<4>();
        let mut lanes = [0.; 4];
        // SAFETY: SSE2 enabled. Every chunk holds four frames (eight floats, read by
        // two unaligned loads) or four coefficients; `lanes` holds four floats.
        unsafe {
            let blend = _mm_set1_ps(t);
            let mut even = _mm_setzero_ps();
            let mut odd = even;
            for ((p, x), y) in input.iter().zip(from).zip(to) {
                let ptr = p.as_ptr().cast::<f32>();
                let x = _mm_loadu_ps(x.as_ptr());
                let y = _mm_loadu_ps(y.as_ptr());
                let g = _mm_add_ps(x, _mm_mul_ps(blend, _mm_sub_ps(y, x)));
                even = _mm_add_ps(even, _mm_mul_ps(_mm_loadu_ps(ptr), _mm_unpacklo_ps(g, g)));
                odd = _mm_add_ps(
                    odd,
                    _mm_mul_ps(_mm_loadu_ps(ptr.add(4)), _mm_unpackhi_ps(g, g)),
                );
            }
            _mm_storeu_ps(lanes.as_mut_ptr(), _mm_add_ps(even, odd));
        }
        // `dot` adds its empty scalar tail; adding zero keeps the sign of a zero sum.
        [lanes[0] + lanes[2] + 0., lanes[1] + lanes[3] + 0.]
    }
}
#[cfg(not(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )
)))]
pub mod native {
    pub use super::{add_scalar as add, dot_scalar as dot};
}
pub use native::{add, dot};
