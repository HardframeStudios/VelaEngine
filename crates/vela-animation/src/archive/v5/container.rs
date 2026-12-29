use super::*;
use std::io::Write;
pub const HEAD: Key = Key::new(*b"HEAD", 0, 0);
pub const TOC: Key = Key::new(*b"TOC ", 0, 0);
#[derive(Debug, Clone)]
pub struct Header {
    pub length: u64,
    pub count: usize,
    pub toc_crc: u32,
    pub rig: Id,
    pub surface: Id,
}
impl Header {
    pub fn read(bytes: &[u8], length: u64, limits: Limits) -> Result<Self> {
        let mut r = Input::new(bytes, HEAD.at(0));
        HEAD.at(0).ensure(r.take(8)? == MAGIC, "version")?;
        HEAD.at(8).ensure(
            r.long()? == length && length <= limits.file.min(64 << 30),
            "file length",
        )?;
        let count = r.word()? as usize;
        HEAD.at(16).ensure(
            count > 0
                && count <= limits.sections.min(65536)
                && (HEADER + count * ENTRY) as u64 <= length,
            "directory count",
        )?;
        let header = Self {
            length,
            count,
            toc_crc: r.word()?,
            rig: r.array()?,
            surface: r.array()?,
        };
        HEAD.at(88).ensure(r.word()? == 0, "features")?;
        HEAD.at(92)
            .ensure(r.word()? == crc32fast::hash(&bytes[..92]), "header CRC")?;
        Ok(header)
    }
    pub fn toc_range(&self) -> std::ops::Range<u64> {
        HEADER as u64..(HEADER + self.count.min(65536) * ENTRY) as u64
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub key: Key,
    pub offset: u64,
    pub length: usize,
    pub crc: u32,
}
impl Entry {
    pub fn start(&self) -> Location {
        self.key.at(self.offset)
    }
    pub fn range(&self) -> std::ops::Range<u64> {
        self.offset..self.offset.saturating_add(self.length as u64)
    }
    pub fn bytes<'a>(&self, file: &'a [u8]) -> Result<&'a [u8]> {
        let i = usize::try_from(self.offset).map_err(|_| self.start().error("offset"))?;
        file.get(i..)
            .and_then(|b| b.get(..self.length))
            .ok_or(self.start().error("truncated section"))
    }
    pub fn input<'a>(&self, bytes: &'a [u8]) -> Result<Input<'a>> {
        let at = self.start();
        at.ensure(bytes.len() == self.length, "section length")?;
        at.ensure(crc32fast::hash(bytes) == self.crc, "section CRC")?;
        Ok(Input::new(bytes, at))
    }
}
#[derive(Debug)]
pub struct Index {
    pub header: Header,
    pub entries: Vec<Entry>,
    pub clips: Vec<usize>,
    pub embedded: bool,
    pub limits: Limits,
}
impl Index {
    pub fn read(file: &[u8], limits: Limits) -> Result<Self> {
        let header = Header::read(file, file.len() as u64, limits)?;
        let toc = file
            .get(HEADER..HEADER + header.count * ENTRY)
            .ok_or(TOC.at(HEADER as u64).error("truncated"))?;
        Self::from_toc(header, toc, limits)
    }
    pub fn from_toc(header: Header, bytes: &[u8], limits: Limits) -> Result<Self> {
        let start = TOC.at(HEADER as u64);
        start.ensure(
            header.count <= limits.sections.min(65536)
                && header.count > 0
                && bytes.len() == header.count * ENTRY
                && header.length <= limits.file.min(64 << 30),
            "TOC length",
        )?;
        start.ensure(crc32fast::hash(bytes) == header.toc_crc, "TOC CRC")?;
        let mut budget = Budget::new(limits);
        let mut entries = budget.vector(header.count, start)?;
        let mut clips = budget.vector(header.count.min(4096), start)?;
        let mut r = Input::new(bytes, start);
        let mut end = (HEADER + bytes.len()) as u64;
        let mut embedded = false;
        let mut skins = false;
        let mut meshes = 0;
        let mut data = None;
        let mut extension = None;
        for i in 0..header.count {
            let at = r.at();
            let tag = r.array()?;
            let id = r.word()?;
            let offset = r.long()?;
            let length = r.long()?;
            let crc = r.word()?;
            let owner = r.word()?;
            let key = Key::new(tag, owner, id);
            let at = key.at(at.offset);
            at.plus(8).ensure(offset == end, "noncontiguous offset")?;
            at.plus(16).ensure(
                length != 0
                    && length.is_multiple_of(16)
                    && length <= limits.section_limit(tag) as u64,
                "section size",
            )?;
            end = end
                .checked_add(length)
                .filter(|x| *x <= header.length)
                .ok_or(at.plus(16).error("section end"))?;
            let n = clips.len() as u32;
            let order = match tag {
                RIG => {
                    embedded = true;
                    i == 0 && id == 0 && owner == 0
                }
                SKIN => {
                    skins = true;
                    embedded && i == 1 && id == 0 && owner == 0
                }
                MESH => {
                    let ok = embedded && n == 0 && owner == 0 && id == meshes && meshes < 16384;
                    meshes += 1;
                    ok
                }
                CLIP => {
                    let ok =
                        (n == 0 || data.is_some()) && owner == n + 1 && id == owner && n < 4096;
                    if ok {
                        clips.push(i)
                    }
                    data = None;
                    ok
                }
                BLOCK => {
                    let ok = n > 0
                        && owner == n
                        && data.is_none_or(|(t, next)| t == BLOCK && next == id)
                        && id as usize == i.saturating_sub(clips.last().copied().unwrap_or(i) + 1);
                    data = Some((BLOCK, id.saturating_add(1)));
                    ok
                }
                RAW => {
                    let ok = n > 0 && owner == n && id == 0 && data.is_none();
                    data = Some((RAW, 1));
                    ok
                }
                _ if tag[0] & 128 != 0 => {
                    let tuple = (tag, owner, id);
                    let ok = extension.is_none_or(|prev| prev < tuple);
                    extension = Some(tuple);
                    ok
                }
                _ => false,
            };
            at.ensure(
                order && (extension.is_none() || tag[0] & 128 != 0),
                "section key/order",
            )?;
            entries.push(Entry {
                key,
                offset,
                length: length as usize,
                crc,
            });
        }
        start.ensure(
            end == header.length
                && (embedded || !clips.is_empty())
                && (clips.is_empty() || data.is_some()),
            "incomplete directory",
        )?;
        HEAD.at(24)
            .ensure(header.rig != [0; 32], "missing rig ID")?;
        if embedded {
            HEAD.at(56).ensure(
                (skins || meshes > 0) == (header.surface != [0; 32]),
                "surface ID",
            )?;
        }
        Ok(Self {
            header,
            entries,
            clips,
            embedded,
            limits,
        })
    }
    pub fn entry(&self, key: Key) -> Result<&Entry> {
        let candidate = match key.tag {
            CLIP | BLOCK | RAW => key
                .owner
                .checked_sub(1)
                .and_then(|n| self.clips.get(n as usize))
                .and_then(|i| {
                    let skip = if key.tag == CLIP {
                        0
                    } else {
                        (key.id as usize).checked_add(1)?
                    };
                    self.entries.get(i.checked_add(skip)?)
                }),
            _ => self.entries.iter().find(|e| e.key == key),
        };
        candidate
            .filter(|e| e.key == key)
            .ok_or(key.at(HEADER as u64).error("missing section"))
    }
}
#[derive(Debug)]
pub struct Section {
    pub key: Key,
    pub bytes: Vec<u8>,
}
#[derive(Debug, Default)]
pub struct Prepared {
    pub rig: Id,
    pub surface: Id,
    pub sections: Vec<Section>,
}
impl Prepared {
    /// Construct just the prefix; payloads are streamed without concatenating the file.
    pub fn prefix(&self, limits: Limits) -> Result<Vec<u8>> {
        let n = self.sections.len();
        let at = HEAD.at(16);
        at.ensure(n <= limits.sections.min(65536), "directory count")?;
        let mut w = Output::new(TOC, limits.memory);
        w.push(&[0; HEADER])?;
        let mut end = (HEADER + n * ENTRY) as u64;
        for s in &self.sections {
            w.push(&s.key.tag)?;
            w.word(s.key.id)?;
            w.push(&end.to_le_bytes())?;
            let len = s.bytes.len() as u64;
            w.push(&len.to_le_bytes())?;
            w.word(crc32fast::hash(&s.bytes))?;
            w.word(s.key.owner)?;
            end = end
                .checked_add(len)
                .filter(|v| *v <= limits.file)
                .ok_or(w.at().error("file size"))?;
        }
        let b = &mut w.data;
        b[..8].copy_from_slice(MAGIC);
        b[8..16].copy_from_slice(&end.to_le_bytes());
        b[16..20].copy_from_slice(&(n as u32).to_le_bytes());
        let crc = crc32fast::hash(&b[HEADER..]);
        b[20..24].copy_from_slice(&crc.to_le_bytes());
        b[24..56].copy_from_slice(&self.rig);
        b[56..88].copy_from_slice(&self.surface);
        let crc = crc32fast::hash(&b[..92]);
        b[92..96].copy_from_slice(&crc.to_le_bytes());
        Ok(w.data)
    }
    pub fn write_sections(&self, mut writer: impl Write, limits: Limits) -> Result<()> {
        let prefix = self.prefix(limits)?;
        let len = u64::from_le_bytes(
            prefix[8..16]
                .try_into()
                .map_err(|_| HEAD.at(8).error("length"))?,
        );
        let h = Header::read(&prefix, len, limits)?;
        let index = Index::from_toc(h, &prefix[HEADER..], limits)?;
        writer
            .write_all(&prefix)
            .map_err(|_| HEAD.at(0).error("write"))?;
        for (s, e) in self.sections.iter().zip(index.entries) {
            writer
                .write_all(&s.bytes)
                .map_err(|_| e.start().error("write"))?;
        }
        Ok(())
    }
}
