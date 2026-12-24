//! Stereo accumulation and two-channel FIR. Baseline kernels are portable;
//! x86_64 adds runtime-dispatched AVX2 for block mixing, phase interpolation
//! and long FIRs.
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
    /// Keep long windows interleaved. Duplicate the coefficients instead
    /// of deinterleaving two channels on every load. Fold the same pairs
    /// as `dot`, including the odd group of four and scalar remainder.
    #[inline]
    pub fn dot_large(pairs: &[Frame], weights: &[f32]) -> Frame {
        let n = pairs.len().min(weights.len());
        let (input, tail) = pairs[..n].as_chunks::<8>();
        let (gains, rest) = weights[..n].as_chunks::<8>();
        // SAFETY: NEON is a compile-time requirement for this module. Each
        // unaligned x4 load consumes 8 stereo frames, x2 consumes 8 gains.
        // The optional half iteration checks both four-element prefixes.
        let mut sum = unsafe {
            let mut a = vdupq_n_f32(0.);
            let mut b = a;
            let mut c = a;
            let mut d = a;
            for (p, w) in input.iter().zip(gains) {
                let x = vld1q_f32_x4(p.as_ptr().cast());
                let g = vld1q_f32_x2(w.as_ptr());
                a = vfmaq_f32(a, x.0, vzip1q_f32(g.0, g.0));
                b = vfmaq_f32(b, x.1, vzip2q_f32(g.0, g.0));
                c = vfmaq_f32(c, x.2, vzip1q_f32(g.1, g.1));
                d = vfmaq_f32(d, x.3, vzip2q_f32(g.1, g.1));
            }
            if let (Some(p), Some(w)) = (tail.first_chunk::<4>(), rest.first_chunk::<4>()) {
                let x = vld1q_f32_x2(p.as_ptr().cast());
                let g = vld1q_f32(w.as_ptr());
                a = vfmaq_f32(a, x.0, vzip1q_f32(g, g));
                b = vfmaq_f32(b, x.1, vzip2q_f32(g, g));
            }
            let fold = |v| vadd_f32(vget_low_f32(v), vget_high_f32(v));
            let result = vadd_f32(fold(vaddq_f32(a, c)), fold(vaddq_f32(b, d)));
            [vget_lane_f32::<0>(result), vget_lane_f32::<1>(result)]
        };
        let extra = dot_scalar(tail.as_chunks::<4>().1, rest.as_chunks::<4>().1);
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
        if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at runtime.
            unsafe { add_avx2(dst, src, gain) };
            return;
        }
        add_sse2(dst, src, gain)
    }
    #[inline]
    pub fn add_sse2(dst: &mut [Frame], src: &[Frame], gain: Frame) {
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
    /// Four independent vectors per iteration; matches `add_sse2` lane for lane.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub fn add_avx2(dst: &mut [Frame], src: &[Frame], gain: Frame) {
        let n = dst.len().min(src.len());
        let (out, tail) = dst[..n].as_chunks_mut::<4>();
        let (input, rest) = src[..n].as_chunks::<4>();
        let (out, out_tail) = out.as_chunks_mut::<4>();
        let (input, in_tail) = input.as_chunks::<4>();
        // SAFETY: AVX2 is enabled by the target feature; every group holds four
        // 32-byte chunks and the input/output slices are distinct borrows.
        unsafe {
            let g = _mm256_setr_ps(
                gain[0], gain[1], gain[0], gain[1], gain[0], gain[1], gain[0], gain[1],
            );
            let sign = _mm256_set1_ps(-0.);
            let max = _mm256_set1_ps(f32::MAX);
            for (d, s) in out.iter_mut().zip(input) {
                let dp = d.as_mut_ptr().cast::<f32>();
                let sp = s.as_ptr().cast::<f32>();
                for k in 0..4 {
                    let p = dp.add(k * 8);
                    let v = _mm256_loadu_ps(sp.add(k * 8));
                    let old = _mm256_loadu_ps(p);
                    let sum = _mm256_add_ps(old, _mm256_mul_ps(v, g));
                    let abs = _mm256_andnot_ps(sign, sum);
                    let valid = _mm256_cmp_ps::<_CMP_LE_OQ>(abs, max);
                    _mm256_storeu_ps(
                        p,
                        _mm256_or_ps(_mm256_and_ps(valid, sum), _mm256_andnot_ps(valid, old)),
                    );
                }
            }
        }
        add_sse2(out_tail.as_flattened_mut(), in_tail.as_flattened(), gain);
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
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn phases_from4(a: __m128) -> __m256 {
        // SAFETY: AVX2 enabled; the input is a live 128-bit vector.
        let dup = _mm256_broadcastsi128_si256(_mm_castps_si128(a));
        let index = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        _mm256_permutevar8x32_ps(_mm256_castsi256_ps(dup), index)
    }
    /// Accumulate the first and second stereo pairs in separate halves,
    /// keeping the SSE2 reduction order bit for bit.
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn dot_avx2(pairs: &[Frame], weights: &[f32]) -> Frame {
        let n = pairs.len().min(weights.len());
        let (input, tail) = pairs[..n].as_chunks::<4>();
        let (gains, rest) = weights[..n].as_chunks::<4>();
        let mut lanes = [0.; 4];
        // SAFETY: every chunk holds four frames and four coefficients.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for (p, w) in input.iter().zip(gains) {
                let g = phases_from4(_mm_loadu_ps(w.as_ptr()));
                let v = _mm256_loadu_ps(p.as_ptr().cast::<f32>());
                acc = _mm256_add_ps(acc, _mm256_mul_ps(v, g));
            }
            let sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            _mm_storeu_ps(lanes.as_mut_ptr(), sum);
        }
        let extra = dot_scalar(tail, rest);
        [
            lanes[0] + lanes[2] + extra[0],
            lanes[1] + lanes[3] + extra[1],
        ]
    }
    /// Large FIRs amortize the wider loads; short windows stay in SSE2.
    #[inline]
    pub fn dot_large(pairs: &[Frame], weights: &[f32]) -> Frame {
        if pairs.len().min(weights.len()) >= 1024 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at runtime.
            return unsafe { dot_avx2(pairs, weights) };
        }
        dot(pairs, weights)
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
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at runtime.
            return unsafe { phase_dot_avx2(window, a, b, t) };
        }
        phase_dot_sse2(window, a, b, t)
    }
    #[inline]
    pub fn phase_dot_sse2(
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
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn phase_dot_avx2(
        window: &[Frame; crate::resample::TAPS],
        a: &crate::resample::Kernel,
        b: &crate::resample::Kernel,
        t: f32,
    ) -> Frame {
        let (input, _) = window.as_chunks::<4>();
        let (from, _) = a.as_chunks::<4>();
        let (to, _) = b.as_chunks::<4>();
        let mut lanes = [0.; 4];
        // SAFETY: every chunk holds four frames and four coefficients.
        unsafe {
            let blend = _mm_set1_ps(t);
            let mut acc = _mm256_setzero_ps();
            for ((p, x), y) in input.iter().zip(from).zip(to) {
                let x = _mm_loadu_ps(x.as_ptr());
                let y = _mm_loadu_ps(y.as_ptr());
                let g = phases_from4(_mm_add_ps(x, _mm_mul_ps(blend, _mm_sub_ps(y, x))));
                let v = _mm256_loadu_ps(p.as_ptr().cast::<f32>());
                acc = _mm256_add_ps(acc, _mm256_mul_ps(v, g));
            }
            let sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            _mm_storeu_ps(lanes.as_mut_ptr(), sum);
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
    pub use super::{add_scalar as add, dot_scalar as dot, dot_scalar as dot_large};
}
pub use native::{add, dot, dot_large};

/// Downmix native-rate spatial clips before applying per-ear speaker gains.
pub fn add_mono_scalar(dst: &mut [Frame], src: &[Frame], gain: Frame) {
    for (d, &[left, right]) in dst.iter_mut().zip(src) {
        add_frame(d, [left.midpoint(right); 2], gain);
    }
}

pub fn add_mono(dst: &mut [Frame], src: &[Frame], gain: Frame) {
    if gain == [0.; 2] {
        return;
    }
    let n = src.len().min(dst.len());
    let (dst, src) = (&mut dst[..n], &src[..n]);
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    let (dst, src) = {
        use std::arch::aarch64::*;
        let (out, tail) = dst.as_chunks_mut::<8>();
        let (input, rest) = src.as_chunks::<8>();
        // SAFETY: NEON is enabled. Each x4 load/store spans exactly eight
        // stereo frames. Unaligned access is supported, and the exclusive
        // destination borrow rules out aliasing the input.
        unsafe {
            let g = vld1_f32(gain.as_ptr());
            let g = vcombine_f32(g, g);
            for (d, s) in out.iter_mut().zip(input) {
                let x = vld1q_f32_x4(s.as_ptr().cast());
                let p = d.as_mut_ptr().cast();
                let y = vld1q_f32_x4(p);
                let a = vmulq_n_f32(vpaddq_f32(x.0, x.1), 0.5);
                let b = vmulq_n_f32(vpaddq_f32(x.2, x.3), 0.5);
                let mix = |old, mono| vaddq_f32(old, vmulq_f32(mono, g));
                let u = mix(y.0, vzip1q_f32(a, a));
                let v = mix(y.1, vzip2q_f32(a, a));
                let w = mix(y.2, vzip1q_f32(b, b));
                let z = mix(y.3, vzip2q_f32(b, b));
                // A single horizontal test per group. FMAX propagates NaN.
                // Overflow, including L+R, retries with the widened midpoint.
                let peak = |l, r| vmaxq_f32(vabsq_f32(l), vabsq_f32(r));
                if vmaxvq_f32(vmaxq_f32(peak(u, v), peak(w, z))).is_finite() {
                    vst1q_f32_x4(p, float32x4x4_t(u, v, w, z));
                } else {
                    add_mono_scalar(d, s, gain);
                }
            }
        }
        (tail, rest)
    };
    let (out, tail) = dst.as_chunks_mut::<2>();
    let (input, rest) = src.as_chunks::<2>();
    for (d, s) in out.iter_mut().zip(input) {
        // SAFETY: paired chunks contain four contiguous floats; unaligned
        // loads/stores are supported and SSE2 is enabled at compile time.
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            use std::arch::x86_64::*;
            let x = _mm_loadu_ps(s.as_ptr().cast());
            let mono = _mm_mul_ps(
                _mm_add_ps(x, _mm_shuffle_ps::<0xb1>(x, x)),
                _mm_set1_ps(0.5),
            );
            let g = _mm_setr_ps(gain[0], gain[1], gain[0], gain[1]);
            let p = d.as_mut_ptr().cast();
            let sum = _mm_add_ps(_mm_loadu_ps(p), _mm_mul_ps(mono, g));
            let abs = _mm_andnot_ps(_mm_set1_ps(-0.), sum);
            if _mm_movemask_ps(_mm_cmple_ps(abs, _mm_set1_ps(f32::MAX))) == 15 {
                _mm_storeu_ps(p, sum);
                continue;
            }
        }
        add_mono_scalar(d, s, gain);
    }
    add_mono_scalar(tail, rest, gain);
}

/// Add compact 1-channel mono `f32` samples scaled by stereo `gain` directly into `dst: &mut [Frame]`
/// using 4-wide NEON / SSE2 SIMD (zero stereo expansion!).
#[inline]
pub fn add_mono_samples(dst: &mut [Frame], src: &[f32], gain: Frame) {
    if !gain[0].is_finite() || !gain[1].is_finite() || (gain[0] == 0. && gain[1] == 0.) {
        return;
    }
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` keeps 4 mono reads and 8 dst f32 writes in bounds.
        unsafe {
            let gl = vdupq_n_f32(gain[0]);
            let gr = vdupq_n_f32(gain[1]);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr().cast::<f32>();
            while i + 4 <= n {
                let m = vld1q_f32(sp.add(i));
                let l = vmulq_f32(m, gl);
                let r = vmulq_f32(m, gr);
                let p0 = vzip1q_f32(l, r);
                let p1 = vzip2q_f32(l, r);
                let d0 = vld1q_f32(dp.add(i * 2));
                let d1 = vld1q_f32(dp.add(i * 2 + 4));
                vst1q_f32(dp.add(i * 2), vaddq_f32(d0, p0));
                vst1q_f32(dp.add(i * 2 + 4), vaddq_f32(d1, p1));
                i += 4;
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled; `i + 4 <= n` keeps 4 mono reads and 8 dst f32 writes in bounds.
        unsafe {
            let gl = _mm_set1_ps(gain[0]);
            let gr = _mm_set1_ps(gain[1]);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr().cast::<f32>();
            while i + 4 <= n {
                let m = _mm_loadu_ps(sp.add(i));
                let l = _mm_mul_ps(m, gl);
                let r = _mm_mul_ps(m, gr);
                let p0 = _mm_unpacklo_ps(l, r);
                let p1 = _mm_unpackhi_ps(l, r);
                let d0 = _mm_loadu_ps(dp.add(i * 2));
                let d1 = _mm_loadu_ps(dp.add(i * 2 + 4));
                _mm_storeu_ps(dp.add(i * 2), _mm_add_ps(d0, p0));
                _mm_storeu_ps(dp.add(i * 2 + 4), _mm_add_ps(d1, p1));
                i += 4;
            }
        }
    }
    while i < n {
        let s = if src[i].is_finite() { src[i] } else { 0. };
        let l = dst[i][0] + s * gain[0];
        let r = dst[i][1] + s * gain[1];
        dst[i][0] = if l.is_finite() { l } else { 0. };
        dst[i][1] = if r.is_finite() { r } else { 0. };
        i += 1;
    }
}
