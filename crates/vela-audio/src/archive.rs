//! VAUD v1: 16 byte header (magic/version, Hz, frame count), little-endian
//! stereo float32 payload. Made for resident effects; no decoder at runtime.
use crate::{
    Clip, Frame,
    resample::{Prototype, Sinc},
};
use std::io::{self, ErrorKind, Write};
pub const MAGIC: &[u8; 8] = b"VAUD\x01\0\0\0";
impl Clip {
    /// Offline conversion for VAUD assets. Cascade 2:1 stages before the
    /// fractional stage, retaining the original clock for odd source lengths.
    /// The 128-tap-per-output-period filter has a narrower transition than
    /// the real-time filter. Intermediate buffers never enter the mixer.
    pub fn resampled(&self, rate: u32) -> io::Result<Self> {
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
        // Check both the temporary Vec and the final Arc slice, including
        // its strong and weak counters. A VAUD u32 length may not fit on 32-bit.
        let payload = std::alloc::Layout::array::<Frame>(count as usize)
            .map_err(|_| ErrorKind::InvalidInput)?;
        std::alloc::Layout::new::<[usize; 2]>()
            .extend(payload)
            .map_err(|_| ErrorKind::InvalidInput)?;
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
    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        let n = u32::try_from(self.frames.len()).map_err(|_| ErrorKind::InvalidInput)?;
        if self.rate == 0 || n == 0 || !self.frames.as_flattened().iter().all(|x| x.is_finite()) {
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
    pub fn from_archive(bytes: &[u8]) -> io::Result<Self> {
        let Some((header, payload)) = bytes.split_first_chunk::<16>() else {
            return Err(ErrorKind::UnexpectedEof.into());
        };
        let [_, _, hz, len] = *header.as_chunks::<4>().0 else {
            return Err(ErrorKind::InvalidData.into());
        };
        let rate = u32::from_le_bytes(hz);
        let (chunks, rest) = payload.as_chunks::<8>();
        if !header.starts_with(MAGIC)
            || rate == 0
            || !rest.is_empty()
            || chunks.is_empty()
            || chunks.len() != u32::from_le_bytes(len) as usize
        {
            return Err(ErrorKind::InvalidData.into());
        }
        let frames = chunks
            .iter()
            .map(|&[a, b, c, d, e, f, g, h]| {
                [
                    f32::from_le_bytes([a, b, c, d]),
                    f32::from_le_bytes([e, f, g, h]),
                ]
            })
            .collect();
        let result = Self { rate, frames };
        if !result.frames.as_flattened().iter().all(|x| x.is_finite()) {
            return Err(ErrorKind::InvalidData.into());
        }
        Ok(result)
    }
}
