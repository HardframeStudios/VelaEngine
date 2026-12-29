//! Serializes integer codes and predictor choices supplied by the offline tool.
use super::*;
pub struct BitWriter {
    pub output: Output,
    pub word: u64,
    pub used: usize,
}
impl BitWriter {
    pub fn write(&mut self, v: u32, n: usize) -> Result<()> {
        self.output
            .at()
            .ensure(n <= 24 && self.used < 8, "bit width")?;
        self.word |= u64::from(v & ((1 << n) - 1)) << self.used;
        self.used += n;
        while self.used >= 8 {
            self.output.push(&[self.word as u8])?;
            self.word >>= 8;
            self.used -= 8;
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct EncodedTrack<'a> {
    /// One integer tuple per frame, in stored component order. Unused lanes must be zero.
    pub codes: &'a [[i32; 4]],
    pub coding: [Coding; 4],
}
impl EncodedTrack<'_> {
    pub fn write(&self, t: Descriptor, n: usize, w: &mut BitWriter) -> Result<()> {
        let at = w.output.at();
        t.check(at)?;
        let literal = t.exponent as usize + 2;
        let (first, rest) = self.codes.split_first().ok_or(at.error("empty codes"))?;
        at.ensure(
            n == self.codes.len()
                && self.codes.iter().all(|q| {
                    q.iter().enumerate().all(|(i, x)| {
                        if i >= t.lanes() {
                            *x == 0
                        } else {
                            x.unsigned_abs() < (1 << (literal - 1))
                        }
                    })
                }),
            "integer code",
        )?;
        let constant = rest.iter().all(|v| v == first);
        w.write(constant as u32, 1)?;
        for (l, &base) in first.iter().enumerate().take(t.lanes()) {
            w.write(base as u32, literal)?;
            if constant {
                continue;
            }
            let coding = self.coding[l];
            w.write(coding.tag(literal, at)?, 7)?;
            let width = coding.width as usize;
            let escape = (1 << width) - 1;
            let (mut p, mut pp) = (base, base);
            for v in rest {
                let d = v[l] - coding.predictor.estimate(base, p, pp);
                let z = ((d << 1) ^ (d >> 31)) as u32;
                w.write(z.min(escape), width)?;
                if z >= escape {
                    w.write(v[l] as u32, literal)?;
                }
                pp = p;
                p = v[l];
            }
        }
        Ok(())
    }
}
pub fn write_block(
    clip: &Clip,
    id: u32,
    tracks: &[EncodedTrack<'_>],
    limits: Limits,
) -> Result<Section> {
    let grid = clip.grid()?;
    let key = Key::new(BLOCK, clip.id, id);
    let at = key.at(0);
    grid.check(at)?;
    at.ensure(
        id < grid.count() && grid.tracks.len() == tracks.len(),
        "block tracks",
    )?;
    let first = id * grid.intervals;
    let n = (grid.frames - first).min(grid.intervals + 1);
    let mut output = Output::new(key, limits.section_limit(BLOCK));
    output.word(first)?;
    output.word(n)?;
    output.push(&[0; 8])?;
    let mut writer = BitWriter {
        output,
        word: 0,
        used: 0,
    };
    for (&t, v) in grid.tracks.iter().zip(tracks) {
        v.write(t, n as usize, &mut writer)?;
    }
    let mut w = writer.output;
    if writer.used != 0 {
        w.push(&[writer.word as u8])?;
    }
    let size = (w.data.len() - 16) as u32;
    w.data[8..12].copy_from_slice(&size.to_le_bytes());
    w.push(&[0; 3])?;
    w.finish()
}
