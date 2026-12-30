use super::*;
pub struct Input<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
    pub start: Location,
}
impl<'a> Input<'a> {
    pub fn new(bytes: &'a [u8], start: Location) -> Self {
        Self {
            bytes,
            start,
            pos: 0,
        }
    }
    pub fn at(&self) -> Location {
        self.start.plus(self.pos)
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(self.at().error("length overflow"))?;
        let out = self
            .bytes
            .get(self.pos..end)
            .ok_or(self.at().error("truncated"))?;
        self.pos = end;
        Ok(out)
    }
    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?
            .try_into()
            .map_err(|_| self.at().error("array"))
    }
    pub fn byte(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub fn short(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    pub fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub fn long(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub fn float(&mut self) -> Result<f32> {
        let at = self.at();
        let v = f32::from_le_bytes(self.array()?);
        at.ensure(v.is_finite(), "non-finite float")?;
        if at.key.tag == RIG {
            at.ensure(
                v.to_bits() != (-0.0f32).to_bits(),
                "noncanonical negative zero",
            )?;
        }
        Ok(v)
    }
    pub fn floats<const N: usize>(&mut self) -> Result<[f32; N]> {
        let mut a = [0.; N];
        for x in &mut a {
            *x = self.float()?
        }
        Ok(a)
    }
    pub fn flag(&mut self) -> Result<bool> {
        let at = self.at();
        match self.word()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(at.error("boolean")),
        }
    }
    pub fn count(&mut self, max: usize, stride: usize, field: &'static str) -> Result<usize> {
        let at = self.at();
        let n = self.word()? as usize;
        at.ensure(
            n <= max && n <= self.bytes.len().saturating_sub(self.pos) / stride.max(1),
            field,
        )?;
        Ok(n)
    }
    pub fn text(&mut self, n: usize, budget: &mut Budget) -> Result<String> {
        let at = self.at();
        at.ensure(n <= 4096 && n <= budget.strings, "string limit")?;
        let bytes = self.take(n)?;
        at.ensure(!bytes.contains(&0), "NUL")?;
        std::str::from_utf8(bytes).map_err(|_| at.error("UTF-8"))?;
        budget.strings -= n;
        let mut data = budget.vector(n, at)?;
        data.extend_from_slice(bytes);
        String::from_utf8(data).map_err(|_| at.error("UTF-8"))
    }
    pub fn name(&mut self, budget: &mut Budget) -> Result<String> {
        let n = self.word()? as usize;
        self.text(n, budget)
    }
    pub fn finish(&mut self) -> Result<()> {
        let at = self.at();
        let pad = (16 - self.pos % 16) % 16;
        at.ensure(
            self.take(pad)?.iter().all(|v| *v == 0) && self.pos == self.bytes.len(),
            "padding",
        )
    }
}
pub struct Output {
    pub data: Vec<u8>,
    pub key: Key,
    pub limit: usize,
}
impl Output {
    pub fn new(key: Key, limit: usize) -> Self {
        Self {
            data: Vec::with_capacity(0),
            key,
            limit,
        }
    }
    pub fn at(&self) -> Location {
        self.key.at(self.data.len() as u64)
    }
    pub fn push(&mut self, b: &[u8]) -> Result<()> {
        let at = self.at();
        at.ensure(
            b.len() <= self.limit.saturating_sub(self.data.len()),
            "output limit",
        )?;
        self.data
            .try_reserve(b.len())
            .map_err(|_| at.error("allocation"))?;
        self.data.extend_from_slice(b);
        Ok(())
    }
    pub fn word(&mut self, n: u32) -> Result<()> {
        self.push(&n.to_le_bytes())
    }
    pub fn count(&mut self, n: usize) -> Result<()> {
        self.word(n.try_into().map_err(|_| self.at().error("count"))?)
    }
    pub fn float(&mut self, x: f32) -> Result<()> {
        self.at().ensure(x.is_finite(), "float")?;
        self.word(x.to_bits())
    }
    pub fn floats(&mut self, v: &[f32]) -> Result<()> {
        for x in v {
            self.float(*x)?
        }
        Ok(())
    }
    pub fn name(&mut self, s: &str) -> Result<()> {
        self.count(s.len())?;
        self.push(s.as_bytes())
    }
    pub fn finish(mut self) -> Result<Section> {
        let pad = (16 - self.data.len() % 16) % 16;
        self.push(&[0; 16][..pad])?;
        Ok(Section {
            key: self.key,
            bytes: self.data,
        })
    }
}
