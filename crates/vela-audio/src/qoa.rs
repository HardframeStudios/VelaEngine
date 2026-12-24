//! Quite OK Audio (QOA) 3.2-bit/sample 4-tap LMS codec for VAUD v2 archives.
//! Zero external dependencies; exact QOA lookup tables with NEON/SSE2 accelerated
//! 4-tap LMS prediction and batch `i16 -> f32` expansion.
use crate::Frame;
use std::io::{self, ErrorKind, Write};

pub const QOA_SLICE_LEN: usize = 20;
pub const QOA_SLICES_PER_FRAME: usize = 256;
pub const QOA_FRAME_LEN: usize = QOA_SLICES_PER_FRAME * QOA_SLICE_LEN;
pub const QOA_LMS_LEN: usize = 4;

pub const QUANT_TAB: [u8; 17] = [7, 7, 7, 5, 5, 3, 3, 1, 0, 0, 2, 2, 4, 4, 6, 6, 6];
pub const RECIPROCAL_TAB: [i32; 16] = [
    65536, 9363, 3121, 1457, 781, 475, 311, 216, 156, 117, 90, 71, 57, 47, 39, 32,
];
pub const DEQUANT_TAB: [[i32; 8]; 16] = [
    [1, -1, 3, -3, 5, -5, 7, -7],
    [5, -5, 18, -18, 32, -32, 49, -49],
    [16, -16, 53, -53, 95, -95, 144, -144],
    [34, -34, 113, -113, 203, -203, 308, -308],
    [63, -63, 210, -210, 378, -378, 573, -573],
    [104, -104, 347, -347, 624, -624, 946, -946],
    [158, -158, 528, -528, 950, -950, 1442, -1442],
    [228, -228, 760, -760, 1368, -1368, 2075, -2075],
    [316, -316, 1053, -1053, 1895, -1895, 2874, -2874],
    [422, -422, 1406, -1406, 2531, -2531, 3838, -3838],
    [548, -548, 1828, -1828, 3290, -3290, 4993, -4993],
    [696, -696, 2320, -2320, 4176, -4176, 6336, -6336],
    [868, -868, 2893, -2893, 5207, -5207, 7898, -7898],
    [1064, -1064, 3548, -3548, 6386, -6386, 9687, -9687],
    [1286, -1286, 4288, -4288, 7718, -7718, 11709, -11709],
    [1536, -1536, 5120, -5120, 9216, -9216, 13984, -13984],
];

#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct LmsState {
    pub history: [i32; QOA_LMS_LEN],
    pub weights: [i32; QOA_LMS_LEN],
}

impl Default for LmsState {
    fn default() -> Self {
        Self {
            history: [0; QOA_LMS_LEN],
            weights: [0, 0, -(1 << 13), 1 << 14],
        }
    }
}

impl LmsState {
    #[inline(always)]
    pub fn predict_scalar(&self) -> i32 {
        let p = self.weights[0]
            .wrapping_mul(self.history[0])
            .wrapping_add(self.weights[1].wrapping_mul(self.history[1]))
            .wrapping_add(self.weights[2].wrapping_mul(self.history[2]))
            .wrapping_add(self.weights[3].wrapping_mul(self.history[3]));
        p >> 13
    }

    #[inline(always)]
    pub fn predict(&self) -> i32 {
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: `history` and `weights` are 16-byte aligned `[i32; 4]` arrays.
            unsafe {
                let w = vld1q_s32(self.weights.as_ptr());
                let h = vld1q_s32(self.history.as_ptr());
                vaddvq_s32(vmulq_s32(w, h)) >> 13
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; `weights` and `history` are 16-byte aligned `[i32; 4]`
            // and QOA values fit in signed 16-bit except occasional clamping handled via SSE2 packs
            // or exact 32-bit multiply-accumulate when SSE4.1 is available.
            unsafe {
                let w = _mm_load_si128(self.weights.as_ptr().cast());
                let h = _mm_load_si128(self.history.as_ptr().cast());
                let lo = _mm_mul_epu32(w, h);
                let w_hi = _mm_srli_epi64::<32>(w);
                let h_hi = _mm_srli_epi64::<32>(h);
                let hi = _mm_mul_epu32(w_hi, h_hi);
                // Extract low 32-bit lanes of each 64-bit product (identical mod 2^32 for signed & unsigned)
                let p02 = _mm_shuffle_epi32::<0x08>(lo);
                let p13 = _mm_shuffle_epi32::<0x08>(hi);
                let prod = _mm_unpacklo_epi32(p02, p13);
                let sum2 = _mm_add_epi32(prod, _mm_shuffle_epi32::<0x4E>(prod));
                let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0xB1>(sum2));
                _mm_cvtsi128_si32(sum1) >> 13
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            self.predict_scalar()
        }
    }

    #[inline(always)]
    pub fn update_scalar(&mut self, sample: i32, residual: i32) {
        let delta = residual >> 4;
        for i in 0..QOA_LMS_LEN {
            self.weights[i] =
                self.weights[i].wrapping_add(if self.history[i] < 0 { -delta } else { delta });
        }
        self.history[0] = self.history[1];
        self.history[1] = self.history[2];
        self.history[2] = self.history[3];
        self.history[3] = sample;
    }

    #[inline(always)]
    pub fn update(&mut self, sample: i32, residual: i32) {
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: `history` and `weights` are 16-byte aligned `[i32; 4]` arrays.
            unsafe {
                let delta = residual >> 4;
                let w = vld1q_s32(self.weights.as_ptr());
                let h = vld1q_s32(self.history.as_ptr());
                let neg = vcltzq_s32(h);
                let step = vbslq_s32(neg, vdupq_n_s32(-delta), vdupq_n_s32(delta));
                vst1q_s32(self.weights.as_mut_ptr(), vaddq_s32(w, step));
                let next_h = vextq_s32::<1>(h, vdupq_n_s32(sample));
                vst1q_s32(self.history.as_mut_ptr(), next_h);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; `weights` and `history` are 16-byte aligned `[i32; 4]`.
            unsafe {
                let delta = residual >> 4;
                let w = _mm_load_si128(self.weights.as_ptr().cast());
                let h = _mm_load_si128(self.history.as_ptr().cast());
                let neg = _mm_srai_epi32::<31>(h);
                let pos_d = _mm_set1_epi32(delta);
                let neg_d = _mm_set1_epi32(-delta);
                let step = _mm_or_si128(_mm_and_si128(neg, neg_d), _mm_andnot_si128(neg, pos_d));
                _mm_store_si128(self.weights.as_mut_ptr().cast(), _mm_add_epi32(w, step));
                let shifted = _mm_srli_si128::<4>(h);
                let s_top = _mm_slli_si128::<12>(_mm_cvtsi32_si128(sample));
                _mm_store_si128(
                    self.history.as_mut_ptr().cast(),
                    _mm_or_si128(shifted, s_top),
                );
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            self.update_scalar(sample, residual);
        }
    }
}

#[inline(always)]
pub fn qoa_div(v: i32, scalefactor: usize) -> i32 {
    let reciprocal = RECIPROCAL_TAB[scalefactor];
    let n = ((i64::from(v) * i64::from(reciprocal) + (1 << 15)) >> 16) as i32;
    let sv = i32::from(v > 0) - i32::from(v < 0);
    let sn = i32::from(n > 0) - i32::from(n < 0);
    n + sv - sn
}

#[inline(always)]
pub fn qoa_clamp_s16(v: i32) -> i32 {
    if (v.wrapping_add(32768) as u32) > 65535 {
        if v < -32768 { -32768 } else { 32767 }
    } else {
        v
    }
}

/// Exact payload byte length for a VAUD v2 QOA stream of `frame_count` frames and `channels` (1 or 2).
pub fn encoded_payload_len(frame_count: usize, channels: usize) -> Option<usize> {
    if frame_count == 0 || !matches!(channels, 1 | 2) {
        return None;
    }
    let full_frames = frame_count / QOA_FRAME_LEN;
    let rem = frame_count % QOA_FRAME_LEN;
    let full_frame_bytes = channels.checked_mul(16 + QOA_SLICES_PER_FRAME * 8)?;
    let mut total = full_frames.checked_mul(full_frame_bytes)?;
    if rem > 0 {
        let slices = rem.div_ceil(QOA_SLICE_LEN);
        let tail_bytes = channels.checked_mul(16 + slices * 8)?;
        total = total.checked_add(tail_bytes)?;
    }
    Some(total)
}

/// Encode `frames` (finite stereo `f32`) as a VAUD v2 QOA payload (`channels`: 1 mono or 2 stereo).
pub fn write_qoa_payload(frames: &[Frame], channels: usize, mut out: impl Write) -> io::Result<()> {
    if frames.is_empty() || !matches!(channels, 1 | 2) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut lms = [LmsState::default(); 2];
    let mut prev_sf = [0usize; 2];
    let mut pcm_frame = vec![0i16; QOA_FRAME_LEN * channels];
    let mut offset = 0usize;

    while offset < frames.len() {
        let frame_len = (frames.len() - offset).min(QOA_FRAME_LEN);
        let src = &frames[offset..offset + frame_len];
        let dst = &mut pcm_frame[..frame_len * channels];
        crate::archive::encode_f32_to_i16(src, channels, dst);

        // Emit per-channel LMS state (4x i16 history, 4x i16 weights, little-endian).
        for state in lms.iter_mut().take(channels) {
            for h in &mut state.history {
                let c = qoa_clamp_s16(*h);
                *h = c;
                out.write_all(&(c as i16).to_le_bytes())?;
            }
            for w in &mut state.weights {
                let c = qoa_clamp_s16(*w);
                *w = c;
                out.write_all(&(c as i16).to_le_bytes())?;
            }
        }

        let mut slice_start = 0usize;
        while slice_start < frame_len {
            let slice_len = (frame_len - slice_start).min(QOA_SLICE_LEN);
            for ch in 0..channels {
                let mut best_rank = u64::MAX;
                let mut best_slice = 0u64;
                let mut best_lms = lms[ch];
                let mut best_sf = prev_sf[ch];

                for sfi in 0..16usize {
                    let sf = (prev_sf[ch] + sfi) & 15;
                    let mut cand = lms[ch];
                    let mut slice = (sf as u64) << 60;
                    let mut current_rank = 0u64;
                    let dequant = &DEQUANT_TAB[sf];

                    for i in 0..slice_len {
                        let sample = i32::from(dst[(slice_start + i) * channels + ch]);
                        let predicted = cand.predict();
                        let residual = sample - predicted;
                        let scaled = qoa_div(residual, sf);
                        let clamped = scaled.clamp(-8, 8);
                        let quantized = QUANT_TAB[(clamped + 8) as usize];
                        let dequantized = dequant[quantized as usize];
                        let reconstructed = qoa_clamp_s16(predicted + dequantized);

                        let w_sq: i64 = cand
                            .weights
                            .iter()
                            .map(|&w| i64::from(w) * i64::from(w))
                            .sum();
                        let penalty = ((w_sq >> 18) - 0x8ff).max(0) as u64;
                        let err = i64::from(sample - reconstructed);
                        let err_sq = (err * err) as u64;
                        current_rank = current_rank
                            .saturating_add(err_sq)
                            .saturating_add(penalty.saturating_mul(penalty));
                        if current_rank >= best_rank {
                            break;
                        }
                        cand.update(reconstructed, dequantized);
                        slice |= u64::from(quantized) << (57 - i * 3);
                    }

                    if current_rank < best_rank {
                        best_rank = current_rank;
                        best_slice = slice;
                        best_lms = cand;
                        best_sf = sf;
                    }
                }

                prev_sf[ch] = best_sf;
                lms[ch] = best_lms;
                out.write_all(&best_slice.to_le_bytes())?;
            }
            slice_start += slice_len;
        }
        offset += frame_len;
    }
    Ok(())
}

/// Decode one QOA slice (up to 20 samples) keeping LMS `weights`/`history` in SIMD registers.
#[inline(always)]
pub fn decode_slice_ch(
    state: &mut LmsState,
    slice: u64,
    slice_len: usize,
    dequant: &[i32; 8],
    dst: &mut [i16],
    stride: usize,
) {
    if slice_len == 0 {
        return;
    }
    let last_idx = (slice_len - 1).checked_mul(stride);
    assert!(
        last_idx.is_some_and(|idx| idx < dst.len()),
        "decode_slice_ch destination slice too small"
    );
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: `weights`/`history` are 16-byte aligned `[i32; 4]`; assert above proves
        // `(slice_len - 1) * stride < dst.len()`, and `quantized = (s >> 61) < 8`.
        unsafe {
            let mut w = vld1q_s32(state.weights.as_ptr());
            let mut h = vld1q_s32(state.history.as_ptr());
            let mut s = slice << 4;
            let dp = dst.as_mut_ptr();
            for i in 0..slice_len {
                let predicted = vaddvq_s32(vmulq_s32(w, h)) >> 13;
                let quantized = (s >> 61) as usize;
                s <<= 3;
                let dequantized = *dequant.get_unchecked(quantized);
                let reconstructed = qoa_clamp_s16(predicted + dequantized);
                let delta = dequantized >> 4;
                let neg = vcltzq_s32(h);
                let step = vbslq_s32(neg, vdupq_n_s32(-delta), vdupq_n_s32(delta));
                w = vaddq_s32(w, step);
                h = vextq_s32::<1>(h, vdupq_n_s32(reconstructed));
                *dp.add(i * stride) = reconstructed as i16;
            }
            vst1q_s32(state.weights.as_mut_ptr(), w);
            vst1q_s32(state.history.as_mut_ptr(), h);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 enabled; `weights`/`history` are 16-byte aligned `[i32; 4]`,
        // assert above proves `(slice_len - 1) * stride < dst.len()`, and `quantized < 8`.
        unsafe {
            let mut w = _mm_load_si128(state.weights.as_ptr().cast());
            let mut h = _mm_load_si128(state.history.as_ptr().cast());
            let zero = _mm_setzero_si128();
            let mut s = slice << 4;
            let dp = dst.as_mut_ptr();
            for i in 0..slice_len {
                let w_lo = _mm_cvtepi32_pd(w);
                let h_lo = _mm_cvtepi32_pd(h);
                let w_hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(w));
                let h_hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(h));
                let sum2 = _mm_add_pd(_mm_mul_pd(w_lo, h_lo), _mm_mul_pd(w_hi, h_hi));
                let sum = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
                let predicted = (_mm_cvtsd_f64(sum) as i64 >> 13) as i32;
                let quantized = (s >> 61) as usize;
                s <<= 3;
                let dequantized = *dequant.get_unchecked(quantized);
                let reconstructed = qoa_clamp_s16(predicted + dequantized);
                let delta = dequantized >> 4;
                let neg = _mm_cmplt_epi32(h, zero);
                let vd = _mm_set1_epi32(delta);
                let vnd = _mm_set1_epi32(-delta);
                let step = _mm_or_si128(_mm_and_si128(neg, vnd), _mm_andnot_si128(neg, vd));
                w = _mm_add_epi32(w, step);
                h = _mm_or_si128(
                    _mm_srli_si128::<4>(h),
                    _mm_slli_si128::<12>(_mm_cvtsi32_si128(reconstructed)),
                );
                *dp.add(i * stride) = reconstructed as i16;
            }
            _mm_store_si128(state.weights.as_mut_ptr().cast(), w);
            _mm_store_si128(state.history.as_mut_ptr().cast(), h);
        }
    }
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        let mut s = slice << 4;
        for i in 0..slice_len {
            let predicted = state.predict_scalar();
            let quantized = (s >> 61) as usize;
            s <<= 3;
            let dequantized = dequant[quantized];
            let reconstructed = qoa_clamp_s16(predicted + dequantized);
            state.update_scalar(reconstructed, dequantized);
            dst[i * stride] = reconstructed as i16;
        }
    }
}

/// Decode a VAUD v2 QOA payload directly into stereo `Frame`s using SIMD LMS + `i16 -> f32`.
pub fn decode_qoa_payload(
    payload: &[u8],
    frame_count: usize,
    channels: usize,
    out: &mut [Frame],
) -> io::Result<()> {
    let expected = encoded_payload_len(frame_count, channels).ok_or(ErrorKind::InvalidData)?;
    if payload.len() != expected || out.len() != frame_count {
        return Err(ErrorKind::InvalidData.into());
    }
    // Tiny 80-byte slice buffer on stack (256x smaller than a full 20 KiB QOA frame).
    let mut pcm_slice = [0i16; QOA_SLICE_LEN * 2];
    let mut pos = 0usize;
    let mut out_offset = 0usize;

    while out_offset < frame_count {
        let frame_len = (frame_count - out_offset).min(QOA_FRAME_LEN);
        let mut lms = [LmsState::default(); 2];
        for state in lms.iter_mut().take(channels) {
            let state_bytes = payload.get(pos..pos + 16).ok_or(ErrorKind::UnexpectedEof)?;
            pos += 16;
            let (chunks, _) = state_bytes.as_chunks::<2>();
            for i in 0..QOA_LMS_LEN {
                state.history[i] = i32::from(i16::from_le_bytes(chunks[i]));
                state.weights[i] = i32::from(i16::from_le_bytes(chunks[i + QOA_LMS_LEN]));
            }
        }

        let mut slice_start = 0usize;
        while slice_start < frame_len {
            let slice_len = (frame_len - slice_start).min(QOA_SLICE_LEN);
            let slice_buf = &mut pcm_slice[..slice_len * channels];
            for (ch, state) in lms.iter_mut().enumerate().take(channels) {
                let slice_bytes: [u8; 8] = payload
                    .get(pos..pos + 8)
                    .ok_or(ErrorKind::UnexpectedEof)?
                    .try_into()
                    .map_err(|_| ErrorKind::UnexpectedEof)?;
                pos += 8;
                let slice = u64::from_le_bytes(slice_bytes);
                let sf = ((slice >> 60) & 0xf) as usize;
                let dequant = &DEQUANT_TAB[sf];
                decode_slice_ch(
                    state,
                    slice,
                    slice_len,
                    dequant,
                    &mut slice_buf[ch..],
                    channels,
                );
            }
            crate::archive::decode_i16_to_frames(
                slice_buf,
                channels,
                &mut out[out_offset + slice_start..out_offset + slice_start + slice_len],
            );
            slice_start += slice_len;
        }
        out_offset += frame_len;
    }
    Ok(())
}

/// Scalar reference QOA decode (for SIMD parity tests and benchmarks).
pub fn decode_qoa_payload_scalar(
    payload: &[u8],
    frame_count: usize,
    channels: usize,
    out: &mut [Frame],
) -> io::Result<()> {
    let expected = encoded_payload_len(frame_count, channels).ok_or(ErrorKind::InvalidData)?;
    if payload.len() != expected || out.len() != frame_count {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut pos = 0usize;
    let mut out_offset = 0usize;
    let scale = 1.0f32 / 32768.0f32;

    while out_offset < frame_count {
        let frame_len = (frame_count - out_offset).min(QOA_FRAME_LEN);
        let mut lms = [LmsState::default(); 2];
        for state in lms.iter_mut().take(channels) {
            let state_bytes = payload.get(pos..pos + 16).ok_or(ErrorKind::UnexpectedEof)?;
            pos += 16;
            let (chunks, _) = state_bytes.as_chunks::<2>();
            for i in 0..QOA_LMS_LEN {
                state.history[i] = i32::from(i16::from_le_bytes(chunks[i]));
                state.weights[i] = i32::from(i16::from_le_bytes(chunks[i + QOA_LMS_LEN]));
            }
        }
        let mut slice_start = 0usize;
        while slice_start < frame_len {
            let slice_len = (frame_len - slice_start).min(QOA_SLICE_LEN);
            for ch in 0..channels {
                let slice_bytes: [u8; 8] = payload
                    .get(pos..pos + 8)
                    .ok_or(ErrorKind::UnexpectedEof)?
                    .try_into()
                    .map_err(|_| ErrorKind::UnexpectedEof)?;
                pos += 8;
                let slice = u64::from_le_bytes(slice_bytes);
                let sf = ((slice >> 60) & 0xf) as usize;
                let dequant = &DEQUANT_TAB[sf];
                let state = &mut lms[ch];
                for i in 0..slice_len {
                    let predicted = state.predict_scalar();
                    let quantized = ((slice >> (57 - i * 3)) & 0x7) as usize;
                    let dequantized = dequant[quantized];
                    let reconstructed = qoa_clamp_s16(predicted + dequantized);
                    state.update_scalar(reconstructed, dequantized);
                    let f = reconstructed as f32 * scale;
                    if channels == 1 {
                        out[out_offset + slice_start + i] = [f, f];
                    } else {
                        out[out_offset + slice_start + i][ch] = f;
                    }
                }
            }
            slice_start += slice_len;
        }
        out_offset += frame_len;
    }
    Ok(())
}

/// Decode a mono VAUD v2 QOA payload directly into `f32` samples (50% RAM vs stereo `Frame`s)
/// using a 40-byte stack slice buffer.
pub fn decode_qoa_payload_mono(
    payload: &[u8],
    frame_count: usize,
    out: &mut [f32],
) -> io::Result<()> {
    let expected = encoded_payload_len(frame_count, 1).ok_or(ErrorKind::InvalidData)?;
    if payload.len() != expected || out.len() != frame_count {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut pcm_slice = [0i16; QOA_SLICE_LEN];
    let mut pos = 0usize;
    let mut out_offset = 0usize;

    while out_offset < frame_count {
        let frame_len = (frame_count - out_offset).min(QOA_FRAME_LEN);
        let mut lms = LmsState::default();
        let state_bytes = payload.get(pos..pos + 16).ok_or(ErrorKind::UnexpectedEof)?;
        pos += 16;
        let (chunks, _) = state_bytes.as_chunks::<2>();
        for i in 0..QOA_LMS_LEN {
            lms.history[i] = i32::from(i16::from_le_bytes(chunks[i]));
            lms.weights[i] = i32::from(i16::from_le_bytes(chunks[i + QOA_LMS_LEN]));
        }
        let mut slice_start = 0usize;
        while slice_start < frame_len {
            let slice_len = (frame_len - slice_start).min(QOA_SLICE_LEN);
            let slice_bytes: [u8; 8] = payload
                .get(pos..pos + 8)
                .ok_or(ErrorKind::UnexpectedEof)?
                .try_into()
                .map_err(|_| ErrorKind::UnexpectedEof)?;
            pos += 8;
            let slice = u64::from_le_bytes(slice_bytes);
            let sf = ((slice >> 60) & 0xf) as usize;
            decode_slice_ch(
                &mut lms,
                slice,
                slice_len,
                &DEQUANT_TAB[sf],
                &mut pcm_slice[..slice_len],
                1,
            );
            crate::archive::decode_i16_to_mono(
                &pcm_slice[..slice_len],
                &mut out[out_offset + slice_start..out_offset + slice_start + slice_len],
            );
            slice_start += slice_len;
        }
        out_offset += frame_len;
    }
    Ok(())
}

/// Incremental streaming decoder for VAUD v2 QOA archives (`< 1 KiB` fixed memory footprint),
/// allowing large ambient loops to stream without decoding the entire file into RAM at startup.
pub struct QoaStream<R: io::Read> {
    pub reader: R,
    pub rate: u32,
    pub channels: usize,
    pub total_frames: usize,
    pub decoded_frames: usize,
    pub frame_remaining: usize,
    pub lms: [LmsState; 2],
    pub buffered: [Frame; QOA_SLICE_LEN],
    pub buf_pos: usize,
    pub buf_len: usize,
}

impl<R: io::Read> QoaStream<R> {
    /// Parse the 16-byte VAUD v2 QOA header and prepare incremental slice decoding.
    pub fn open(mut reader: R) -> io::Result<Self> {
        let mut header = [0u8; 16];
        reader.read_exact(&mut header)?;
        if &header[0..4] != b"VAUD" || header[4] != 2 || header[6] != 2 || header[7] != 0 {
            return Err(ErrorKind::InvalidData.into());
        }
        let channels = usize::from(header[5]);
        if !matches!(channels, 1 | 2) {
            return Err(ErrorKind::InvalidData.into());
        }
        let rate = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let total = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        if rate == 0 || total == 0 {
            return Err(ErrorKind::InvalidData.into());
        }
        Ok(Self {
            reader,
            rate,
            channels,
            total_frames: total as usize,
            decoded_frames: 0,
            frame_remaining: 0,
            lms: [LmsState::default(); 2],
            buffered: [[0.0; 2]; QOA_SLICE_LEN],
            buf_pos: 0,
            buf_len: 0,
        })
    }

    /// Decode up to `out.len()` stereo [`Frame`]s incrementally; returns `0` at EOF.
    pub fn read_frames(&mut self, out: &mut [Frame]) -> io::Result<usize> {
        let mut written = 0usize;
        let mut pcm_slice = [0i16; QOA_SLICE_LEN * 2];
        while written < out.len() {
            if self.buf_pos < self.buf_len {
                let avail = (self.buf_len - self.buf_pos).min(out.len() - written);
                out[written..written + avail]
                    .copy_from_slice(&self.buffered[self.buf_pos..self.buf_pos + avail]);
                self.buf_pos += avail;
                written += avail;
                continue;
            }
            if self.decoded_frames >= self.total_frames {
                break;
            }
            if self.frame_remaining == 0 {
                self.frame_remaining = (self.total_frames - self.decoded_frames).min(QOA_FRAME_LEN);
                for state in self.lms.iter_mut().take(self.channels) {
                    let mut raw = [0u8; 16];
                    self.reader.read_exact(&mut raw)?;
                    let (chunks, _) = raw.as_chunks::<2>();
                    for i in 0..QOA_LMS_LEN {
                        state.history[i] = i32::from(i16::from_le_bytes(chunks[i]));
                        state.weights[i] = i32::from(i16::from_le_bytes(chunks[i + QOA_LMS_LEN]));
                    }
                }
            }
            let slice_len = self.frame_remaining.min(QOA_SLICE_LEN);
            let slice_buf = &mut pcm_slice[..slice_len * self.channels];
            for (ch, state) in self.lms.iter_mut().enumerate().take(self.channels) {
                let mut sb = [0u8; 8];
                self.reader.read_exact(&mut sb)?;
                let slice = u64::from_le_bytes(sb);
                let sf = ((slice >> 60) & 0xf) as usize;
                decode_slice_ch(
                    state,
                    slice,
                    slice_len,
                    &DEQUANT_TAB[sf],
                    &mut slice_buf[ch..],
                    self.channels,
                );
            }
            crate::archive::decode_i16_to_frames(
                slice_buf,
                self.channels,
                &mut self.buffered[..slice_len],
            );
            self.buf_pos = 0;
            self.buf_len = slice_len;
            self.frame_remaining -= slice_len;
            self.decoded_frames += slice_len;
        }
        Ok(written)
    }
}

impl<R: io::Read + io::Seek> QoaStream<R> {
    /// Rewind back to sample `0` for seamless looping streams.
    pub fn rewind_stream(&mut self) -> io::Result<()> {
        self.reader.seek(io::SeekFrom::Start(16))?;
        self.decoded_frames = 0;
        self.frame_remaining = 0;
        self.buf_pos = 0;
        self.buf_len = 0;
        Ok(())
    }
}

#[cfg(feature = "stream")]
impl<R: io::Read + io::Seek + Send + 'static> QoaStream<R> {
    /// Spawn a lightweight background thread decoding this QOA stream into a [`crate::stream::Music`]
    /// ring buffer, optionally looping endlessly without holding decoded PCM in RAM.
    pub fn spawn_music(
        mut self,
        output_rate: u32,
        capacity: usize,
        looping: bool,
    ) -> io::Result<(
        crate::stream::Music,
        std::thread::JoinHandle<io::Result<()>>,
    )> {
        if !(1..=768000).contains(&output_rate) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let (mut tx, music) = crate::stream::Music::channel(capacity.max(256));
        let handle = std::thread::Builder::new()
            .name("vela-qoa-stream".into())
            .spawn(move || {
                let mut raw = [[0.0f32; 2]; 513];
                let mut has_carry = false;
                let step = f64::from(self.rate) / f64::from(output_rate);
                let mut phase = 0.0f64;
                loop {
                    if tx.is_abandoned() {
                        break;
                    }
                    let start = usize::from(has_carry);
                    let n = self.read_frames(&mut raw[start..])?;
                    if n == 0 {
                        if looping {
                            self.rewind_stream()?;
                            continue;
                        }
                        if has_carry && self.rate != output_rate && phase < 1.0 {
                            while tx.slots() == 0 {
                                if tx.is_abandoned() {
                                    return Ok(());
                                }
                                std::thread::park_timeout(std::time::Duration::from_millis(2));
                            }
                            let _ = tx.push(raw[0]);
                        }
                        break;
                    }
                    if self.rate == output_rate {
                        let mut off = start;
                        let end = start + n;
                        while off < end {
                            if tx.is_abandoned() {
                                return Ok(());
                            }
                            let avail = tx.slots().min(end - off);
                            if avail == 0 {
                                std::thread::park_timeout(std::time::Duration::from_millis(2));
                                continue;
                            }
                            for &f in &raw[off..off + avail] {
                                let _ = tx.push(f);
                            }
                            off += avail;
                        }
                        has_carry = false;
                    } else {
                        let total = start + n;
                        let limit = (total - 1) as f64;
                        while phase < limit {
                            if tx.is_abandoned() {
                                return Ok(());
                            }
                            if tx.slots() == 0 {
                                std::thread::park_timeout(std::time::Duration::from_millis(2));
                                continue;
                            }
                            let idx = phase as usize;
                            let frac = (phase - idx as f64) as f32;
                            let a = raw[idx];
                            let b = raw[idx + 1];
                            let _ =
                                tx.push([a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]);
                            phase += step;
                        }
                        raw[0] = raw[total - 1];
                        phase -= limit;
                        has_carry = true;
                    }
                }
                Ok(())
            })?;
        Ok((music, handle))
    }
}
