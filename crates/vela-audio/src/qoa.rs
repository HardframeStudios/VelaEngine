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
        #[cfg(not(all(feature = "simd", target_arch = "aarch64", target_feature = "neon")))]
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
        #[cfg(not(all(feature = "simd", target_arch = "aarch64", target_feature = "neon")))]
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
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: `weights`/`history` are 16-byte aligned `[i32; 4]`; `dst.len() >= (slice_len - 1) * stride + 1`.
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
    #[cfg(not(all(feature = "simd", target_arch = "aarch64", target_feature = "neon")))]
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
    let mut pcm_frame = [0i16; QOA_FRAME_LEN * 2];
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

        let pcm = &mut pcm_frame[..frame_len * channels];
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

                if channels == 1 {
                    decode_slice_ch(
                        state,
                        slice,
                        slice_len,
                        dequant,
                        &mut pcm[slice_start..slice_start + slice_len],
                        1,
                    );
                } else {
                    decode_slice_ch(
                        state,
                        slice,
                        slice_len,
                        dequant,
                        &mut pcm[slice_start * 2 + ch..],
                        2,
                    );
                }
            }
            slice_start += slice_len;
        }

        crate::archive::decode_i16_to_frames(
            pcm,
            channels,
            &mut out[out_offset..out_offset + frame_len],
        );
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
