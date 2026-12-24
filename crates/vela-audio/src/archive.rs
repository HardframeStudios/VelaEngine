//! VAUD audio archive format (v1 & v2).
//!
//! - **VAUD v1**: 16-byte header (`"VAUD\x01\0\0\0"`, `rate: u32`, `frames: u32`), raw LE stereo `f32`.
//! - **VAUD v2**: 16-byte header (`"VAUD"`, `version=2`, `channels=1|2`, `encoding=0|1|2`, `flags=0`,
//!   `rate: u32`, `frames: u32`), supporting `F32` (`0`), `I16` (`1`), and feature-gated `Qoa` (`2`).
//!   SIMD-accelerated `i16 -> f32` decode (NEON / SSE2) with portable scalar fallback.
use crate::{
    Clip, Frame,
    resample::{Prototype, Sinc},
};
use std::io::{self, ErrorKind, Write};

pub const MAGIC: &[u8; 8] = b"VAUD\x01\0\0\0";
pub const MAGIC_PREFIX: &[u8; 4] = b"VAUD";
pub const VERSION_V1: u8 = 1;
pub const VERSION_V2: u8 = 2;

pub const ENCODING_F32: u8 = 0;
pub const ENCODING_I16: u8 = 1;
pub const ENCODING_QOA: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaudEncoding {
    F32,
    I16,
    #[cfg(feature = "archive-qoa")]
    Qoa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaudChannels {
    /// Emit mono (`1`) when all frames have identical left and right samples, otherwise stereo (`2`).
    Auto,
    /// Downmix `(L + R) * 0.5` and store 1 channel.
    Mono,
    /// Always store 2 stereo channels.
    Stereo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaudOptions {
    pub encoding: VaudEncoding,
    pub channels: VaudChannels,
}

impl Default for VaudOptions {
    fn default() -> Self {
        Self {
            encoding: VaudEncoding::I16,
            channels: VaudChannels::Auto,
        }
    }
}

/// Returns true when every stereo frame has bit-identical left and right channels.
pub fn is_mono_frames(frames: &[Frame]) -> bool {
    frames.iter().all(|&[l, r]| l.to_bits() == r.to_bits())
}

/// Scalar reference `i16 -> Frame` expansion (`channels`: 1 mono -> `[s, s]`, 2 stereo -> `[l, r]`).
pub fn decode_i16_to_frames_scalar(src: &[i16], channels: usize, out: &mut [Frame]) {
    let scale = 1.0f32 / 32768.0f32;
    if channels == 1 {
        for (dst, &s) in out.iter_mut().zip(src) {
            let v = f32::from(s) * scale;
            *dst = [v, v];
        }
    } else {
        let (pairs, _) = src.as_chunks::<2>();
        for (dst, &[l, r]) in out.iter_mut().zip(pairs) {
            *dst = [f32::from(l) * scale, f32::from(r) * scale];
        }
    }
}

/// SIMD-accelerated `i16 -> f32` mono conversion (NEON / SSE2 / scalar) for compact mono clips.
pub fn decode_i16_to_mono(src: &[i16], out: &mut [f32]) {
    let n = out.len().min(src.len());
    let scale = 1.0f32 / 32768.0f32;
    let mut i = 0usize;
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `i + 8 <= n` stays in bounds.
        unsafe {
            let vscale = vdupq_n_f32(scale);
            let sp = src.as_ptr();
            let dp = out.as_mut_ptr();
            while i + 8 <= n {
                let s16 = vld1q_s16(sp.add(i));
                let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale);
                let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale);
                vst1q_f32(dp.add(i), lo);
                vst1q_f32(dp.add(i + 4), hi);
                i += 8;
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled; `i + 4 <= n` stays in bounds.
        unsafe {
            let vscale = _mm_set1_ps(scale);
            let sp = src.as_ptr();
            let dp = out.as_mut_ptr();
            while i + 4 <= n {
                let raw = _mm_loadl_epi64(sp.add(i).cast());
                let s32 = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(raw, raw));
                _mm_storeu_ps(dp.add(i), _mm_mul_ps(_mm_cvtepi32_ps(s32), vscale));
                i += 4;
            }
        }
    }
    while i < n {
        out[i] = f32::from(src[i]) * scale;
        i += 1;
    }
}

/// SIMD-accelerated `i16 -> Frame` expansion (NEON on aarch64, SSE2 on x86_64, scalar fallback).
pub fn decode_i16_to_frames(src: &[i16], channels: usize, out: &mut [Frame]) {
    if channels == 0 || channels > 2 {
        return;
    }
    let n = out.len().min(src.len() / channels);
    let out = &mut out[..n];

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let scale = 1.0f32 / 32768.0f32;
        if channels == 1 {
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n`, so `src[i..i+8]` and `out[i..i+8]` (16 f32s) are in-bounds.
            unsafe {
                let vscale = vdupq_n_f32(scale);
                let sp = src.as_ptr();
                let dp = out.as_mut_ptr().cast::<f32>();
                while i + 8 <= n {
                    let s16 = vld1q_s16(sp.add(i));
                    let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale);
                    let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale);
                    let dst = dp.add(i * 2);
                    vst1q_f32(dst, vzip1q_f32(lo, lo));
                    vst1q_f32(dst.add(4), vzip2q_f32(lo, lo));
                    vst1q_f32(dst.add(8), vzip1q_f32(hi, hi));
                    vst1q_f32(dst.add(12), vzip2q_f32(hi, hi));
                    i += 8;
                }
            }
            if i < n {
                decode_i16_to_frames_scalar(&src[i..n], 1, &mut out[i..]);
            }
        } else {
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`, so `src[i*2..i*2+8]` and `out[i..i+4]` (8 f32s) are in-bounds.
            unsafe {
                let vscale = vdupq_n_f32(scale);
                let sp = src.as_ptr();
                let dp = out.as_mut_ptr().cast::<f32>();
                while i + 4 <= n {
                    let s16 = vld1q_s16(sp.add(i * 2));
                    let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale);
                    let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale);
                    let dst = dp.add(i * 2);
                    vst1q_f32(dst, lo);
                    vst1q_f32(dst.add(4), hi);
                    i += 4;
                }
            }
            if i < n {
                decode_i16_to_frames_scalar(&src[i * 2..n * 2], 2, &mut out[i..]);
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        let scale = 1.0f32 / 32768.0f32;
        if channels == 1 {
            let mut i = 0usize;
            // SAFETY: SSE2 is guaranteed on x86_64; `i + 8 <= n` ensures all reads/writes are in-bounds.
            unsafe {
                let zero = _mm_setzero_si128();
                let vscale = _mm_set1_ps(scale);
                let sp = src.as_ptr();
                let dp = out.as_mut_ptr().cast::<f32>();
                while i + 8 <= n {
                    let s16 = _mm_loadu_si128(sp.add(i).cast::<__m128i>());
                    let lo_i32 = _mm_srai_epi32(_mm_unpacklo_epi16(zero, s16), 16);
                    let hi_i32 = _mm_srai_epi32(_mm_unpackhi_epi16(zero, s16), 16);
                    let lo = _mm_mul_ps(_mm_cvtepi32_ps(lo_i32), vscale);
                    let hi = _mm_mul_ps(_mm_cvtepi32_ps(hi_i32), vscale);
                    let dst = dp.add(i * 2);
                    _mm_storeu_ps(dst, _mm_unpacklo_ps(lo, lo));
                    _mm_storeu_ps(dst.add(4), _mm_unpackhi_ps(lo, lo));
                    _mm_storeu_ps(dst.add(8), _mm_unpacklo_ps(hi, hi));
                    _mm_storeu_ps(dst.add(12), _mm_unpackhi_ps(hi, hi));
                    i += 8;
                }
            }
            if i < n {
                decode_i16_to_frames_scalar(&src[i..n], 1, &mut out[i..]);
            }
        } else {
            let mut i = 0usize;
            // SAFETY: SSE2 is guaranteed on x86_64; `i + 4 <= n` ensures all reads/writes are in-bounds.
            unsafe {
                let zero = _mm_setzero_si128();
                let vscale = _mm_set1_ps(scale);
                let sp = src.as_ptr();
                let dp = out.as_mut_ptr().cast::<f32>();
                while i + 4 <= n {
                    let s16 = _mm_loadu_si128(sp.add(i * 2).cast::<__m128i>());
                    let lo_i32 = _mm_srai_epi32(_mm_unpacklo_epi16(zero, s16), 16);
                    let hi_i32 = _mm_srai_epi32(_mm_unpackhi_epi16(zero, s16), 16);
                    let lo = _mm_mul_ps(_mm_cvtepi32_ps(lo_i32), vscale);
                    let hi = _mm_mul_ps(_mm_cvtepi32_ps(hi_i32), vscale);
                    let dst = dp.add(i * 2);
                    _mm_storeu_ps(dst, lo);
                    _mm_storeu_ps(dst.add(4), hi);
                    i += 4;
                }
            }
            if i < n {
                decode_i16_to_frames_scalar(&src[i * 2..n * 2], 2, &mut out[i..]);
            }
        }
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    decode_i16_to_frames_scalar(src, channels, out);
}

/// Decode raw little-endian `i16` byte payload directly into `out` frames using SIMD.
pub fn decode_i16_le_bytes_to_frames(payload: &[u8], channels: usize, out: &mut [Frame]) {
    if channels == 0 || channels > 2 {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let n = out.len().min(payload.len() / (channels * 2));
        let out = &mut out[..n];
        // Fast zero-copy path on little-endian CPUs with unaligned SIMD loads (`vld1q_s16` / `_mm_loadu_si128`).
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            let scale = 1.0f32 / 32768.0f32;
            let sp = payload.as_ptr();
            let dp = out.as_mut_ptr().cast::<f32>();
            if channels == 1 {
                let mut i = 0usize;
                // SAFETY: `i + 8 <= n`, little-endian byte order, `vld1q_u8` permits byte alignment.
                unsafe {
                    let vscale = vdupq_n_f32(scale);
                    while i + 8 <= n {
                        let s16 = vreinterpretq_s16_u8(vld1q_u8(sp.add(i * 2)));
                        let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale);
                        let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale);
                        let dst = dp.add(i * 2);
                        vst1q_f32(dst, vzip1q_f32(lo, lo));
                        vst1q_f32(dst.add(4), vzip2q_f32(lo, lo));
                        vst1q_f32(dst.add(8), vzip1q_f32(hi, hi));
                        vst1q_f32(dst.add(12), vzip2q_f32(hi, hi));
                        i += 8;
                    }
                }
                let (chunks, _) = payload[i * 2..].as_chunks::<2>();
                for (dst, &b) in out[i..].iter_mut().zip(chunks) {
                    let v = f32::from(i16::from_le_bytes(b)) * scale;
                    *dst = [v, v];
                }
            } else {
                let mut i = 0usize;
                // SAFETY: `i + 4 <= n`, little-endian byte order, `vld1q_u8` permits byte alignment.
                unsafe {
                    let vscale = vdupq_n_f32(scale);
                    while i + 4 <= n {
                        let s16 = vreinterpretq_s16_u8(vld1q_u8(sp.add(i * 4)));
                        let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale);
                        let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale);
                        let dst = dp.add(i * 2);
                        vst1q_f32(dst, lo);
                        vst1q_f32(dst.add(4), hi);
                        i += 4;
                    }
                }
                let (chunks, _) = payload[i * 4..].as_chunks::<4>();
                for (dst, &[a, b, c, d]) in out[i..].iter_mut().zip(chunks) {
                    *dst = [
                        f32::from(i16::from_le_bytes([a, b])) * scale,
                        f32::from(i16::from_le_bytes([c, d])) * scale,
                    ];
                }
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            let scale = 1.0f32 / 32768.0f32;
            let sp = payload.as_ptr();
            let dp = out.as_mut_ptr().cast::<f32>();
            if channels == 1 {
                let mut i = 0usize;
                // SAFETY: SSE2 `_mm_loadu_si128` supports arbitrary byte alignment; bounds checked.
                unsafe {
                    let zero = _mm_setzero_si128();
                    let vscale = _mm_set1_ps(scale);
                    while i + 8 <= n {
                        let s16 = _mm_loadu_si128(sp.add(i * 2).cast::<__m128i>());
                        let lo_i32 = _mm_srai_epi32(_mm_unpacklo_epi16(zero, s16), 16);
                        let hi_i32 = _mm_srai_epi32(_mm_unpackhi_epi16(zero, s16), 16);
                        let lo = _mm_mul_ps(_mm_cvtepi32_ps(lo_i32), vscale);
                        let hi = _mm_mul_ps(_mm_cvtepi32_ps(hi_i32), vscale);
                        let dst = dp.add(i * 2);
                        _mm_storeu_ps(dst, _mm_unpacklo_ps(lo, lo));
                        _mm_storeu_ps(dst.add(4), _mm_unpackhi_ps(lo, lo));
                        _mm_storeu_ps(dst.add(8), _mm_unpacklo_ps(hi, hi));
                        _mm_storeu_ps(dst.add(12), _mm_unpackhi_ps(hi, hi));
                        i += 8;
                    }
                }
                let (chunks, _) = payload[i * 2..].as_chunks::<2>();
                for (dst, &b) in out[i..].iter_mut().zip(chunks) {
                    let v = f32::from(i16::from_le_bytes(b)) * scale;
                    *dst = [v, v];
                }
            } else {
                let mut i = 0usize;
                // SAFETY: SSE2 `_mm_loadu_si128` supports arbitrary byte alignment; bounds checked.
                unsafe {
                    let zero = _mm_setzero_si128();
                    let vscale = _mm_set1_ps(scale);
                    while i + 4 <= n {
                        let s16 = _mm_loadu_si128(sp.add(i * 4).cast::<__m128i>());
                        let lo_i32 = _mm_srai_epi32(_mm_unpacklo_epi16(zero, s16), 16);
                        let hi_i32 = _mm_srai_epi32(_mm_unpackhi_epi16(zero, s16), 16);
                        let lo = _mm_mul_ps(_mm_cvtepi32_ps(lo_i32), vscale);
                        let hi = _mm_mul_ps(_mm_cvtepi32_ps(hi_i32), vscale);
                        let dst = dp.add(i * 2);
                        _mm_storeu_ps(dst, lo);
                        _mm_storeu_ps(dst.add(4), hi);
                        i += 4;
                    }
                }
                let (chunks, _) = payload[i * 4..].as_chunks::<4>();
                for (dst, &[a, b, c, d]) in out[i..].iter_mut().zip(chunks) {
                    *dst = [
                        f32::from(i16::from_le_bytes([a, b])) * scale,
                        f32::from(i16::from_le_bytes([c, d])) * scale,
                    ];
                }
            }
        }
    }
    #[cfg(not(all(
        target_endian = "little",
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        let scale = 1.0f32 / 32768.0f32;
        if channels == 1 {
            let (chunks, _) = payload.as_chunks::<2>();
            for (dst, &b) in out.iter_mut().zip(chunks) {
                let v = f32::from(i16::from_le_bytes(b)) * scale;
                *dst = [v, v];
            }
        } else {
            let (chunks, _) = payload.as_chunks::<4>();
            for (dst, &[a, b, c, d]) in out.iter_mut().zip(chunks) {
                *dst = [
                    f32::from(i16::from_le_bytes([a, b])) * scale,
                    f32::from(i16::from_le_bytes([c, d])) * scale,
                ];
            }
        }
    }
}

/// Convert finite stereo `Frame`s to quantized `i16` samples (`channels`: 1 downmixed mono or 2 stereo).
pub fn encode_f32_to_i16(frames: &[Frame], channels: usize, dst: &mut [i16]) {
    debug_assert!(dst.len() >= frames.len() * channels);
    let quant = |s: f32| -> i16 {
        (s.clamp(-1.0, 1.0) * 32768.0)
            .round()
            .clamp(-32768.0, 32767.0) as i16
    };
    if channels == 1 {
        for (out, &[l, r]) in dst.iter_mut().zip(frames) {
            let m = if l.to_bits() == r.to_bits() {
                l
            } else {
                (l + r) * 0.5
            };
            *out = quant(m);
        }
    } else {
        for (out, &[l, r]) in dst.as_chunks_mut::<2>().0.iter_mut().zip(frames) {
            out[0] = quant(l);
            out[1] = quant(r);
        }
    }
}

pub fn check_frame_layout(count: u32) -> io::Result<usize> {
    let n = count as usize;
    let payload = std::alloc::Layout::array::<Frame>(n).map_err(|_| ErrorKind::InvalidData)?;
    std::alloc::Layout::new::<[usize; 2]>()
        .extend(payload)
        .map_err(|_| ErrorKind::InvalidData)?;
    Ok(n)
}

impl Clip {
    /// Offline conversion for VAUD assets. Cascade 2:1 stages before the
    /// fractional stage, retaining the original clock for odd source lengths.
    /// The 128-tap-per-output-period filter has a narrower transition than
    /// the real-time filter. Intermediate buffers never enter the mixer.
    pub fn resampled(&self, rate: u32) -> io::Result<Self> {
        if let Some(mono) = &self.mono {
            if self.rate == 0 || !(1..=768000).contains(&rate) || mono.is_empty() {
                return Err(ErrorKind::InvalidInput.into());
            }
            if !mono.iter().all(|x| x.is_finite()) {
                return Err(ErrorKind::InvalidData.into());
            }
            if self.rate == rate {
                return Ok(self.clone());
            }
            let count = (mono.len() as u128 * u128::from(rate)).div_ceil(u128::from(self.rate));
            let count = u32::try_from(count).map_err(|_| ErrorKind::InvalidInput)?;
            let _ = check_frame_layout(count).map_err(|_| ErrorKind::InvalidInput)?;
            let filter = Prototype::new(64, 0.955, 1024);
            let mut samples = std::borrow::Cow::Borrowed(&**mono);
            let mut denominator = u64::from(rate);
            let mut kernel = [0.; 256];
            filter.fill(&mut kernel, 2., 0.);
            while u64::from(self.rate) > 2 * denominator {
                samples = std::borrow::Cow::Owned(
                    (0..samples.len())
                        .step_by(2)
                        .map(|i| Sinc::apply_mono(&kernel, &samples, i, false))
                        .collect(),
                );
                denominator *= 2;
            }
            let step = f64::from(self.rate) / denominator as f64;
            let weights = &mut kernel[..filter.taps(step)];
            let mut last = None;
            let output = (0..count)
                .map(|i| {
                    let phase = u64::from(i) * u64::from(self.rate);
                    let fraction = phase % denominator;
                    if last != Some(fraction) {
                        filter.fill(weights, step, fraction as f64 / denominator as f64);
                        last = Some(fraction);
                    }
                    Sinc::apply_mono(weights, &samples, (phase / denominator) as usize, false)
                })
                .collect::<Vec<_>>();
            if !output.iter().all(|x| x.is_finite()) {
                return Err(ErrorKind::InvalidData.into());
            }
            return Ok(Self::mono_compact(rate, output));
        }
        if self.rate == 0 || !(1..=768000).contains(&rate) || self.frames.is_empty() {
            return Err(ErrorKind::InvalidInput.into());
        }
        if !self.frames.as_flattened().iter().all(|x| x.is_finite()) {
            return Err(ErrorKind::InvalidData.into());
        }
        if self.rate == rate {
            return Ok(self.clone());
        }
        let count = (self.frames.len() as u128 * u128::from(rate)).div_ceil(u128::from(self.rate));
        let count = u32::try_from(count).map_err(|_| ErrorKind::InvalidInput)?;
        let _ = check_frame_layout(count).map_err(|_| ErrorKind::InvalidInput)?;
        let filter = Prototype::new(64, 0.955, 1024);
        let mut frames = std::borrow::Cow::Borrowed(&*self.frames);
        let mut denominator = u64::from(rate);
        let mut kernel = [0.; 256];
        filter.fill(&mut kernel, 2., 0.);
        while u64::from(self.rate) > 2 * denominator {
            frames = std::borrow::Cow::Owned(
                (0..frames.len())
                    .step_by(2)
                    .map(|i| Sinc::apply(&kernel, &frames, i, false))
                    .collect(),
            );
            denominator *= 2;
        }
        let step = f64::from(self.rate) / denominator as f64;
        let weights = &mut kernel[..filter.taps(step)];
        let mut last = None;
        let output = (0..count)
            .map(|i| {
                let phase = u64::from(i) * u64::from(self.rate);
                let fraction = phase % denominator;
                if last != Some(fraction) {
                    filter.fill(weights, step, fraction as f64 / denominator as f64);
                    last = Some(fraction);
                }
                Sinc::apply(weights, &frames, (phase / denominator) as usize, false)
            })
            .collect::<Vec<_>>();
        if !output.as_flattened().iter().all(|x| x.is_finite()) {
            return Err(ErrorKind::InvalidData.into());
        }
        Ok(Self::new(rate, output))
    }

    /// Write a VAUD v1 archive (uncompressed stereo little-endian `f32`), supporting both
    /// stereo and compact mono [`Clip`]s.
    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        let count = self.frame_count();
        let n = u32::try_from(count).map_err(|_| ErrorKind::InvalidInput)?;
        if self.rate == 0 || n == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        if let Some(mono) = self.mono.as_deref() {
            if !mono.iter().all(|x| x.is_finite()) {
                return Err(ErrorKind::InvalidInput.into());
            }
            out.write_all(MAGIC)?;
            out.write_all(&self.rate.to_le_bytes())?;
            out.write_all(&n.to_le_bytes())?;
            for &m in mono {
                let b = m.to_le_bytes();
                out.write_all(&b)?;
                out.write_all(&b)?;
            }
            return Ok(());
        }
        if !self.frames.as_flattened().iter().all(|x| x.is_finite()) {
            return Err(ErrorKind::InvalidInput.into());
        }
        out.write_all(MAGIC)?;
        out.write_all(&self.rate.to_le_bytes())?;
        out.write_all(&n.to_le_bytes())?;
        for sample in self.frames.as_flattened() {
            out.write_all(&sample.to_le_bytes())?;
        }
        Ok(())
    }

    /// Write a compact VAUD v2 archive supporting mono/stereo channels (including compact mono
    /// [`Clip`]s) and `F32`, `I16`, or `Qoa` payload.
    pub fn write_v2(&self, mut out: impl Write, options: VaudOptions) -> io::Result<()> {
        let count = self.frame_count();
        let n = u32::try_from(count).map_err(|_| ErrorKind::InvalidInput)?;
        if self.rate == 0 || n == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let expanded: Vec<Frame>;
        let frames: &[Frame] = if let Some(mono) = self.mono.as_deref() {
            if !mono.iter().all(|x| x.is_finite()) {
                return Err(ErrorKind::InvalidInput.into());
            }
            expanded = mono.iter().map(|&m| [m, m]).collect();
            &expanded
        } else {
            if !self.frames.as_flattened().iter().all(|x| x.is_finite()) {
                return Err(ErrorKind::InvalidInput.into());
            }
            &self.frames
        };
        let channels: u8 = match options.channels {
            VaudChannels::Auto => {
                if self.mono.is_some() || is_mono_frames(frames) {
                    1
                } else {
                    2
                }
            }
            VaudChannels::Mono => 1,
            VaudChannels::Stereo => 2,
        };
        let encoding = match options.encoding {
            VaudEncoding::F32 => ENCODING_F32,
            VaudEncoding::I16 => ENCODING_I16,
            #[cfg(feature = "archive-qoa")]
            VaudEncoding::Qoa => ENCODING_QOA,
        };
        let header = [b'V', b'A', b'U', b'D', VERSION_V2, channels, encoding, 0];
        out.write_all(&header)?;
        out.write_all(&self.rate.to_le_bytes())?;
        out.write_all(&n.to_le_bytes())?;

        match options.encoding {
            VaudEncoding::F32 => {
                if channels == 1 {
                    for &[l, r] in frames {
                        let m = if l.to_bits() == r.to_bits() {
                            l
                        } else {
                            (l + r) * 0.5
                        };
                        out.write_all(&m.to_le_bytes())?;
                    }
                } else {
                    for sample in frames.as_flattened() {
                        out.write_all(&sample.to_le_bytes())?;
                    }
                }
            }
            VaudEncoding::I16 => {
                let ch = usize::from(channels);
                let mut pcm = vec![0i16; 2048 * ch];
                let mut bytes = vec![0u8; 2048 * ch * 2];
                for chunk in frames.chunks(2048) {
                    let count = chunk.len() * ch;
                    encode_f32_to_i16(chunk, ch, &mut pcm[..count]);
                    for (dst, &sample) in bytes[..count * 2]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&pcm[..count])
                    {
                        dst.copy_from_slice(&sample.to_le_bytes());
                    }
                    out.write_all(&bytes[..count * 2])?;
                }
            }
            #[cfg(feature = "archive-qoa")]
            VaudEncoding::Qoa => {
                crate::qoa::write_qoa_payload(frames, usize::from(channels), out)?;
            }
        }
        Ok(())
    }

    /// Decode a VAUD v1 or VAUD v2 archive into a resident stereo `f32` [`Clip`].
    pub fn from_archive(bytes: &[u8]) -> io::Result<Self> {
        let Some((header, payload)) = bytes.split_first_chunk::<16>() else {
            return Err(ErrorKind::UnexpectedEof.into());
        };
        if !header.starts_with(MAGIC_PREFIX) {
            return Err(ErrorKind::InvalidData.into());
        }
        let version = header[4];
        let [_, _, hz, len] = *header.as_chunks::<4>().0 else {
            return Err(ErrorKind::InvalidData.into());
        };
        let rate = u32::from_le_bytes(hz);
        let frame_count_u32 = u32::from_le_bytes(len);
        if rate == 0 || frame_count_u32 == 0 {
            return Err(ErrorKind::InvalidData.into());
        }
        let frame_count = check_frame_layout(frame_count_u32)?;

        match version {
            VERSION_V1 => {
                if header[5..8] != [0, 0, 0] {
                    return Err(ErrorKind::InvalidData.into());
                }
                let (chunks, rest) = payload.as_chunks::<8>();
                if !rest.is_empty() || chunks.len() != frame_count {
                    return Err(ErrorKind::InvalidData.into());
                }
                let mut frames = Vec::with_capacity(frame_count);
                for &[a, b, c, d, e, f, g, h] in chunks {
                    let l = f32::from_le_bytes([a, b, c, d]);
                    let r = f32::from_le_bytes([e, f, g, h]);
                    if !l.is_finite() || !r.is_finite() {
                        return Err(ErrorKind::InvalidData.into());
                    }
                    frames.push([l, r]);
                }
                Ok(Self::new(rate, frames))
            }
            VERSION_V2 => {
                let channels = usize::from(header[5]);
                let encoding = header[6];
                let flags = header[7];
                if !matches!(channels, 1 | 2) || flags != 0 {
                    return Err(ErrorKind::InvalidData.into());
                }
                let mut frames = vec![[0.0f32; 2]; frame_count];
                match encoding {
                    ENCODING_F32 => {
                        let stride = channels * 4;
                        let expected = frame_count
                            .checked_mul(stride)
                            .ok_or(ErrorKind::InvalidData)?;
                        if payload.len() != expected {
                            return Err(ErrorKind::InvalidData.into());
                        }
                        if channels == 1 {
                            let (chunks, _) = payload.as_chunks::<4>();
                            for (dst, &b) in frames.iter_mut().zip(chunks) {
                                let v = f32::from_le_bytes(b);
                                if !v.is_finite() {
                                    return Err(ErrorKind::InvalidData.into());
                                }
                                *dst = [v, v];
                            }
                        } else {
                            let (chunks, _) = payload.as_chunks::<8>();
                            for (dst, &[a, b, c, d, e, f, g, h]) in frames.iter_mut().zip(chunks) {
                                let l = f32::from_le_bytes([a, b, c, d]);
                                let r = f32::from_le_bytes([e, f, g, h]);
                                if !l.is_finite() || !r.is_finite() {
                                    return Err(ErrorKind::InvalidData.into());
                                }
                                *dst = [l, r];
                            }
                        }
                    }
                    ENCODING_I16 => {
                        let expected = frame_count
                            .checked_mul(channels * 2)
                            .ok_or(ErrorKind::InvalidData)?;
                        if payload.len() != expected {
                            return Err(ErrorKind::InvalidData.into());
                        }
                        decode_i16_le_bytes_to_frames(payload, channels, &mut frames);
                    }
                    ENCODING_QOA => {
                        #[cfg(feature = "archive-qoa")]
                        {
                            crate::qoa::decode_qoa_payload(
                                payload,
                                frame_count,
                                channels,
                                &mut frames,
                            )?;
                        }
                        #[cfg(not(feature = "archive-qoa"))]
                        {
                            return Err(io::Error::new(
                                ErrorKind::Unsupported,
                                "VAUD v2 QOA requires vela-audio/archive-qoa",
                            ));
                        }
                    }
                    _ => return Err(ErrorKind::InvalidData.into()),
                }
                Ok(Self::new(rate, frames))
            }
            _ => Err(ErrorKind::InvalidData.into()),
        }
    }

    /// Decode a VAUD v1 or v2 archive, keeping mono VAUD v2 clips in compact 1-channel storage
    /// (`Clip::mono = Some(...)`, saving 50% RAM for mono 3D spatialized SFX).
    pub fn from_archive_compact(bytes: &[u8]) -> io::Result<Self> {
        let Some((header, payload)) = bytes.split_first_chunk::<16>() else {
            return Err(ErrorKind::UnexpectedEof.into());
        };
        if !header.starts_with(MAGIC_PREFIX) {
            return Err(ErrorKind::InvalidData.into());
        }
        let version = header[4];
        if version != VERSION_V2 || header[5] != 1 {
            return Self::from_archive(bytes);
        }
        let [_, _, hz, len] = *header.as_chunks::<4>().0 else {
            return Err(ErrorKind::InvalidData.into());
        };
        let rate = u32::from_le_bytes(hz);
        let frame_count_u32 = u32::from_le_bytes(len);
        let encoding = header[6];
        let flags = header[7];
        if rate == 0 || frame_count_u32 == 0 || flags != 0 {
            return Err(ErrorKind::InvalidData.into());
        }
        let frame_count = check_frame_layout(frame_count_u32)?;
        let mut mono = vec![0.0f32; frame_count];
        match encoding {
            ENCODING_F32 => {
                if payload.len() != frame_count * 4 {
                    return Err(ErrorKind::InvalidData.into());
                }
                for (dst, &b) in mono.iter_mut().zip(payload.as_chunks::<4>().0) {
                    let v = f32::from_le_bytes(b);
                    if !v.is_finite() {
                        return Err(ErrorKind::InvalidData.into());
                    }
                    *dst = v;
                }
            }
            ENCODING_I16 => {
                if payload.len() != frame_count * 2 {
                    return Err(ErrorKind::InvalidData.into());
                }
                let mut tmp = [0i16; 256];
                let chunks = payload.as_chunks::<2>().0;
                let mut off = 0;
                while off < frame_count {
                    let n = (frame_count - off).min(tmp.len());
                    for (dst, &b) in tmp[..n].iter_mut().zip(&chunks[off..off + n]) {
                        *dst = i16::from_le_bytes(b);
                    }
                    decode_i16_to_mono(&tmp[..n], &mut mono[off..off + n]);
                    off += n;
                }
            }
            ENCODING_QOA => {
                #[cfg(feature = "archive-qoa")]
                {
                    crate::qoa::decode_qoa_payload_mono(payload, frame_count, &mut mono)?;
                }
                #[cfg(not(feature = "archive-qoa"))]
                {
                    return Err(io::Error::new(
                        ErrorKind::Unsupported,
                        "VAUD v2 QOA requires vela-audio/archive-qoa",
                    ));
                }
            }
            _ => return Err(ErrorKind::InvalidData.into()),
        }
        Ok(Self::mono_compact(rate, mono))
    }
}
