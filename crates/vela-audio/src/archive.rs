//! VAUD v1: 16 byte header (magic/version, Hz, frame count), little-endian
//! stereo float32 payload. Made for resident effects; no decoder at runtime.
use crate::Clip;
use std::io::{self, ErrorKind, Write};
pub const MAGIC: &[u8; 8] = b"VAUD\x01\0\0\0";
impl Clip {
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
