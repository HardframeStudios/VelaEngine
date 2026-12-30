//! Range requests are pure offsets. The host schedules I/O and publishes only successful decodes.
use super::*;
use crate::{
    Skin,
    archive::{AnimationAsset, Primitive},
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct BoundClip {
    pub clip: Arc<Clip>,
    pub rig: Rig,
    pub directory_crc: u32,
}
impl BoundClip {
    pub fn request<'a>(&self, index: &'a Index, time: f64, looping: bool) -> Result<&'a Entry> {
        self.check_index(index)?;
        let key = match &self.clip.layout {
            Layout::Grid(g) => Key::new(BLOCK, self.clip.id, g.position(time, looping)?.block),
            Layout::Raw { .. } => Key::new(RAW, self.clip.id, 0),
        };
        index.entry(key)
    }
    pub fn check_index(&self, index: &Index) -> Result<()> {
        self.rig.compatible(&index.header)?;
        HEAD.at(20)
            .ensure(self.directory_crc == index.header.toc_crc, "stale index")
    }
    pub fn page(&self, index: &Index, id: u32, bytes: &[u8]) -> Result<Page> {
        self.check_index(index)?;
        let entry = index.entry(Key::new(BLOCK, self.clip.id, id))?;
        let mut b = index.budget()?;
        b.charge(entry.length, entry.start())?;
        Page::read(entry.input(bytes)?, self.clip.clone(), &self.rig, &mut b)
    }
    pub fn raw(&self, index: &Index, bytes: &[u8], access: Access<'_>) -> Result<Raw> {
        self.check_index(index)?;
        let entry = index.entry(Key::new(RAW, self.clip.id, 0))?;
        let mut b = index.budget()?;
        b.charge(entry.length, entry.start())?;
        Raw::read(entry.input(bytes)?, &self.clip, &self.rig, access, &mut b)
    }
}
impl Index {
    pub fn budget(&self) -> Result<Budget> {
        let mut b = Budget::new(self.limits);
        b.charge(
            self.entries.capacity().saturating_mul(size_of::<Entry>()),
            HEAD.at(16),
        )?;
        b.charge(
            self.clips.capacity().saturating_mul(size_of::<usize>()),
            HEAD.at(16),
        )?;
        Ok(b)
    }
    pub fn rig(&self, bytes: &[u8]) -> Result<Rig> {
        let e = self.entry(Key::new(RIG, 0, 0))?;
        let mut b = self.budget()?;
        b.charge(e.length, e.start())?;
        Rig::read(e.input(bytes)?, &self.header, &mut b)
    }
    /// Byte range of CLIP only, with the supplied skeleton already loaded.
    pub fn clip(&self, id: u32, bytes: &[u8], rig: &Rig, access: Access<'_>) -> Result<BoundClip> {
        let mut b = self.budget()?;
        b.charge(bytes.len(), Key::clip(id).at(0))?;
        self.bind_clip(id, bytes, rig, access, &mut b)
    }
    pub fn bind_clip(
        &self,
        id: u32,
        bytes: &[u8],
        rig: &Rig,
        access: Access<'_>,
        b: &mut Budget,
    ) -> Result<BoundClip> {
        rig.compatible(&self.header)?;
        let e = self.entry(Key::clip(id))?;
        let clip = Clip::read(e.input(bytes)?, rig, access, b)?;
        e.start().plus(28).ensure(
            clip.metrics.is_none() || self.header.surface != [0; 32],
            "missing surface ID",
        )?;
        let first = self
            .clips
            .get(id.saturating_sub(1) as usize)
            .copied()
            .ok_or(e.start().error("clip index"))?;
        let (tag, count) = match &clip.layout {
            Layout::Grid(g) => (BLOCK, g.count() as usize),
            Layout::Raw { .. } => (RAW, 1),
        };
        let end = first
            .checked_add(count)
            .ok_or(e.start().error("block count"))?;
        e.start().plus(20).ensure(
            self.entries
                .get(end)
                .is_some_and(|last| last.key.tag == tag && last.key.owner == id)
                && self
                    .entries
                    .get(end.saturating_add(1))
                    .is_none_or(|next| next.key.tag[0] & 128 != 0 || next.key.owner != id),
            "clip data count",
        )?;
        b.charge(size_of::<Clip>() + 2 * size_of::<usize>(), e.start())?;
        Ok(BoundClip {
            clip: Arc::new(clip),
            rig: rig.clone(),
            directory_crc: self.header.toc_crc,
        })
    }
}
pub enum Payload {
    Grid(Vec<Page>),
    Raw(Raw),
}
pub struct LoadedClip {
    pub binding: BoundClip,
    pub data: Payload,
}
impl LoadedClip {
    pub fn sample_local(
        &self,
        seconds: f64,
        looping: bool,
        pose: &mut crate::Pose,
        scratch: &mut [glam::Vec4],
    ) -> Result<()> {
        let at = Key::clip(self.binding.clip.id).at(0);
        at.ensure(seconds.is_finite(), "time")?;
        match (&self.data, &self.binding.clip.layout) {
            (Payload::Grid(pages), Layout::Grid(g)) => {
                let pos = g.position(seconds, looping)?;
                pages
                    .get(pos.block as usize)
                    .ok_or(at.error("missing block"))?
                    .sample_local(seconds, looping, pose)
            }
            (Payload::Raw(raw), Layout::Raw { duration, .. }) => {
                let d = f64::from(*duration);
                let t = if looping && d > 0. {
                    seconds.rem_euclid(d)
                } else {
                    seconds
                };
                raw.sample_local(&self.binding.rig, t, pose, scratch)
            }
            _ => Err(at.error("layout mismatch")),
        }
    }
}
pub struct Asset {
    pub rig: Rig,
    pub skins: Vec<Skin>,
    pub meshes: Vec<Primitive>,
    pub clips: Vec<LoadedClip>,
}
pub enum Archive {
    Legacy(AnimationAsset),
    V5(Asset),
}
impl Archive {
    /// Keep the legacy in-memory representation and its interpolation behavior.
    pub fn read(
        bytes: &[u8],
        rig: Option<&Rig>,
        limits: Limits,
        access: Access<'_>,
    ) -> Result<Self> {
        if bytes.starts_with(MAGIC) {
            return Ok(Self::V5(Asset::read(bytes, rig, limits, access)?));
        }
        HEAD.at(0).ensure(
            bytes.len() as u64 <= limits.file && bytes.len() <= limits.memory / 8,
            "legacy limit",
        )?;
        AnimationAsset::read(bytes)
            .map(Self::Legacy)
            .map_err(|_| HEAD.at(0).error("legacy archive/version"))
    }
}
impl Asset {
    pub fn read(
        bytes: &[u8],
        rig: Option<&Rig>,
        limits: Limits,
        access: Access<'_>,
    ) -> Result<Self> {
        let index = Index::read(bytes, limits)?;
        Self::collect(&index, rig, access, |_, e| e.bytes(bytes))
    }
    pub fn collect<'a>(
        index: &Index,
        external: Option<&Rig>,
        access: Access<'_>,
        source: impl Fn(usize, &Entry) -> Result<&'a [u8]>,
    ) -> Result<Self> {
        let mut b = index.budget()?;
        // Reserve room for one incoming range. The caller owns any complete source buffer.
        let staging = index
            .entries
            .iter()
            .map(|e| e.length)
            .max()
            .unwrap_or_default();
        b.charge(staging, HEAD.at(16))?;
        let rig = if index.embedded {
            let entry = index.entry(Key::new(RIG, 0, 0))?;
            Rig::read(entry.input(source(0, entry)?)?, &index.header, &mut b)?
        } else {
            external
                .ok_or(HEAD.at(24).error("external rig required"))?
                .clone()
        };
        rig.compatible(&index.header)?;
        if let Some(other) = external {
            other.compatible(&index.header)?;
        }
        let mut skins = Vec::default();
        let meshes = index.entries.iter().filter(|e| e.key.tag == MESH).count();
        let mut meshes = b.vector(meshes, HEAD.at(16))?;
        let mut clips: Vec<LoadedClip> = b.vector(index.clips.len(), HEAD.at(16))?;
        let mut h = begin_surface(rig.id);
        for (i, e) in index.entries.iter().enumerate() {
            if e.key.tag == RIG {
                continue;
            }
            let bytes = source(i, e)?;
            let at = e.start();
            if e.key.tag == CLIP {
                let binding = index.bind_clip(e.key.id, bytes, &rig, access, &mut b)?;
                let data = match &binding.clip.layout {
                    Layout::Grid(g) => Payload::Grid(b.vector(g.count() as usize, at)?),
                    Layout::Raw { .. } => Payload::Raw(Raw::default()),
                };
                clips.push(LoadedClip { binding, data });
                continue;
            }
            let r = e.input(bytes)?;
            if matches!(e.key.tag, SKIN | MESH) {
                add_surface(&mut h, e.key, bytes);
            }
            match e.key.tag {
                SKIN => skins = read_skins(r, &rig, &mut b)?,
                MESH => meshes.push(read_mesh(r, &rig, &skins, &mut b)?),
                BLOCK | RAW => {
                    let loaded = clips.last_mut().ok_or(at.error("missing clip"))?;
                    let clip = &loaded.binding.clip;
                    match &mut loaded.data {
                        Payload::Raw(raw) => *raw = Raw::read(r, clip, &rig, access, &mut b)?,
                        Payload::Grid(pages) => {
                            let page = Page::read(r, clip.clone(), &rig, &mut b)?;
                            if let Some(prev) = pages.last() {
                                prev.check_next(&page).map_err(|_| at.error("block seam"))?;
                            }
                            pages.push(page);
                            if clip.seamless && pages.len() == clip.grid()?.count() as usize {
                                check_loop(pages, clip.grid()?, at)?;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if index.embedded && rig.surface != [0; 32] {
            HEAD.at(56)
                .ensure(h.finalize().as_bytes() == &rig.surface, "surface digest")?
        }
        Ok(Self {
            rig,
            skins,
            meshes,
            clips,
        })
    }
}
pub fn check_loop(pages: &[Page], grid: &Grid, at: Location) -> Result<()> {
    let first = pages.first().ok_or(at.error("loop start"))?;
    let last = pages.last().ok_or(at.error("loop end"))?;
    check_endpoints(first, last, grid, at)
}

pub fn check_endpoints(first: &Page, last: &Page, grid: &Grid, at: Location) -> Result<()> {
    let n = grid.tracks.len();
    let end = last
        .keys
        .len()
        .checked_sub(n)
        .ok_or(at.error("loop width"))?;
    let start = first.keys.get(..n).ok_or(at.error("loop width"))?;
    for ((a, b), d) in start.iter().zip(&last.keys[end..]).zip(&grid.tracks) {
        at.ensure(
            a == b || (d.target.channel == crate::Channel::Rotation && *a == -*b),
            "loop seam",
        )?;
    }
    Ok(())
}
impl Prepared {
    pub fn clips_only(rig: &Rig, sections: Vec<Section>) -> Self {
        Self {
            rig: rig.id,
            surface: rig.surface,
            sections,
        }
    }
    /// Validate every prepared section before writing a single byte. No quality search here.
    pub fn write_v5(
        &self,
        mut writer: impl std::io::Write,
        external: Option<&Rig>,
        limits: Limits,
        access: Access<'_>,
    ) -> Result<()> {
        let prefix = self.prefix(limits)?;
        let mut r = Input::new(&prefix, HEAD.at(0));
        r.take(8)?;
        let header = Header::read(&prefix, r.long()?, limits)?;
        let index = Index::from_toc(header, &prefix[HEADER..], limits)?;
        Asset::collect(&index, external, access, |i, e| {
            self.sections
                .get(i)
                .map(|s| s.bytes.as_slice())
                .ok_or(e.start().error("missing section"))
        })?;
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
