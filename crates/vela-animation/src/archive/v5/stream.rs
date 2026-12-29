//! Two resident pages. Run open and Ticket::load on the host's I/O worker.
//! Call plan and publish between frames. Only try_sample runs on the pose path.
use super::*;
use crate::Pose;
use glam::Vec4;
use std::sync::{Arc, atomic::Ordering};
pub mod range;
pub use range::*;

pub struct Reader {
    pub index: Index,
    pub binding: BoundClip,
    pub revision: Revision,
    pub protected: Vec<u16>,
    pub permit: Vec<Target>,
}
impl Reader {
    pub fn block(&self, seconds: f64, looping: bool) -> Result<u32> {
        match &self.binding.clip.layout {
            Layout::Grid(g) => Ok(g.position(seconds, looping)?.block),
            Layout::Raw { .. } => {
                Key::clip(self.binding.clip.id)
                    .at(0)
                    .ensure(seconds.is_finite(), "time")?;
                Ok(0)
            }
        }
    }
    pub fn neighbor(&self, id: u32, looping: bool, direction: Direction) -> Option<u32> {
        let count = self.binding.clip.grid().ok()?.count();
        if count <= 1 {
            return None;
        }
        match direction {
            Direction::Forward => id
                .checked_add(1)
                .filter(|&i| i < count)
                .or_else(|| looping.then_some(0)),
            Direction::Reverse => id.checked_sub(1).or_else(|| looping.then_some(count - 1)),
        }
    }
}

pub enum Decoded {
    Grid(Page),
    Raw {
        clip: LoadedClip,
        scratch: Vec<Vec4>,
    },
}
impl Decoded {
    pub fn page(&self) -> Option<&Page> {
        match self {
            Self::Grid(p) => Some(p),
            _ => None,
        }
    }
    pub fn sample(&mut self, seconds: f64, looping: bool, pose: &mut Pose) -> Result<()> {
        match self {
            Self::Grid(p) => p.sample_local(seconds, looping, pose),
            Self::Raw { clip, scratch } => clip.sample_local(seconds, looping, pose, scratch),
        }
    }
}

pub struct Ticket {
    pub reader: Arc<Reader>,
    pub request: Request,
}
pub struct Completion {
    pub ticket: Ticket,
    pub result: Result<Decoded>,
}
impl Ticket {
    pub async fn load(self, source: &mut impl RangeSource) -> Completion {
        let reply = if self.request.is_cancelled() {
            Err(self.request.at.error("cancelled"))
        } else {
            source.fetch(&self.request).await
        };
        self.finish(reply)
    }
    pub fn finish(self, reply: Result<Response>) -> Completion {
        let result = reply.and_then(|r| self.decode(r));
        Completion {
            ticket: self,
            result,
        }
    }
    pub fn decode(&self, response: Response) -> Result<Decoded> {
        self.request.check(&response)?;
        let r = &self.reader;
        let b = &r.binding;
        let key = self.request.at.key;
        let entry = r.index.entry(key)?;
        self.request.at.ensure(
            entry.start() == self.request.at && key.owner == b.clip.id,
            "request section",
        )?;
        if key.tag == RAW {
            let access = Access {
                protected: &r.protected,
                permit: &r.permit,
            };
            let raw = b.raw(&r.index, &response.bytes, access)?;
            let scratch = vec![Vec4::ZERO; raw.curves.len()];
            Ok(Decoded::Raw {
                clip: LoadedClip {
                    binding: b.clone(),
                    data: Payload::Raw(raw),
                },
                scratch,
            })
        } else {
            self.request.at.ensure(key.tag == BLOCK, "expected block")?;
            Ok(Decoded::Grid(b.page(&r.index, key.id, &response.bytes)?))
        }
    }
}

#[derive(Default)]
pub struct ReadPlan {
    pub required: Option<Ticket>,
    pub prefetch: Option<Ticket>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sample {
    Pending,
    Ready,
    Held,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub misses: u64,
    pub held_frames: u64,
    pub stale: u64,
    pub published: u64,
}

pub enum State {
    Missing,
    Requested(Request),
    Ready(Decoded),
    Failed(Error),
}
pub struct Slot {
    pub id: u32,
    pub state: State,
}
impl Drop for Slot {
    fn drop(&mut self) {
        if let State::Requested(request) = &self.state {
            request.cancelled.store(true, Ordering::Release);
        }
    }
}
impl Slot {
    pub fn accepts(&self, req: &Request) -> bool {
        self.id == req.at.key.id
            && matches!(&self.state, State::Requested(r) if Arc::ptr_eq(&r.cancelled, &req.cancelled))
    }
    pub fn ready(&self) -> bool {
        matches!(self.state, State::Ready(_))
    }
    pub fn page(&self) -> Option<&Page> {
        match &self.state {
            State::Ready(data) => data.page(),
            _ => None,
        }
    }
    pub fn request(&mut self, reader: &Arc<Reader>, generation: u64) -> Result<Option<Ticket>> {
        if !matches!(self.state, State::Missing) {
            return Ok(None);
        }
        let clip = &reader.binding.clip;
        let tag = match clip.layout {
            Layout::Grid(_) => BLOCK,
            Layout::Raw { .. } => RAW,
        };
        let entry = reader.index.entry(Key::new(tag, clip.id, self.id))?;
        let request = Request::section(entry, clip.id, generation, reader.revision.clone());
        self.state = State::Requested(request.clone());
        Ok(Some(Ticket {
            reader: reader.clone(),
            request,
        }))
    }
}

pub struct Stream {
    pub reader: Arc<Reader>,
    pub generation: u64,
    pub current: Option<Slot>,
    pub adjacent: Option<Slot>,
    /// Owned local pose, valid even while waiting. Compose worlds downstream.
    pub pose: Pose,
    pub sampled: bool,
    pub stats: Stats,
}
impl Stream {
    /// Bind an already loaded rig. No animation keys or static meshes are fetched here.
    pub async fn open(
        source: &mut impl RangeSource,
        clip: u32,
        rig: &Rig,
        access: Access<'_>,
        limits: Limits,
        generation: u64,
    ) -> Result<Self> {
        let head = Request {
            generation,
            clip,
            at: HEAD.at(0),
            length: HEADER,
            crc: None,
            revision: None,
            cancelled: Arc::default(),
        };
        let h = source.fetch(&head).await?;
        head.check(&h)?;
        let revision = h.revision;
        let header = Header::read(&h.bytes, revision.length, limits)?;
        rig.compatible(&header)?;
        let toc = Request {
            at: TOC.at(HEADER as u64),
            length: header.count * ENTRY,
            crc: Some(header.toc_crc),
            revision: Some(revision.clone()),
            ..head
        };
        let t = source.fetch(&toc).await?;
        toc.check(&t)?;
        let index = Index::from_toc(header, &t.bytes, limits)?;
        drop(t);
        let request = Request::section(
            index.entry(Key::clip(clip))?,
            clip,
            generation,
            revision.clone(),
        );
        let c = source.fetch(&request).await?;
        request.check(&c)?;
        let binding = index.clip(clip, &c.bytes, rig, access)?;
        // Grid coverage was checked during binding. RAW checks targets at decode time.
        let access = match binding.clip.layout {
            Layout::Grid(_) => Access::default(),
            Layout::Raw { .. } => access,
        };
        let reader = Arc::new(Reader {
            index,
            binding,
            revision,
            protected: access.protected.to_vec(),
            permit: access.permit.to_vec(),
        });
        Ok(Self {
            reader,
            generation,
            current: None,
            adjacent: None,
            pose: Pose::new(rig.skeleton.clone()),
            sampled: false,
            stats: Stats::default(),
        })
    }
    /// Invalidate outstanding transfers. Keep the last complete pose until the seek lands.
    pub fn seek(&mut self) -> Result<()> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(HEAD.at(0).error("generation exhausted"))?;
        self.current = None;
        self.adjacent = None;
        Ok(())
    }
    /// Demand first. Call again after publication to start directional lookahead.
    /// A failed slot is sticky until seek or eviction. Reopen on revision change.
    pub fn plan(&mut self, seconds: f64, looping: bool, direction: Direction) -> Result<ReadPlan> {
        let id = self.reader.block(seconds, looping)?;
        let next = self.reader.neighbor(id, looping, direction);
        if self.adjacent.as_ref().is_some_and(|s| s.id == id) {
            std::mem::swap(&mut self.current, &mut self.adjacent);
        }
        if self.current.as_ref().is_none_or(|s| s.id != id) {
            // Preserve a resident boundary for validation even if playback overtook prefetch.
            let previous = self.current.take();
            self.current = Some(Slot {
                id,
                state: State::Missing,
            });
            if self.adjacent.as_ref().is_none_or(|s| Some(s.id) != next) {
                self.adjacent = previous.filter(Slot::ready);
            }
        }
        let slot = self
            .current
            .as_mut()
            .ok_or(HEAD.at(0).error("missing slot"))?;
        let mut plan = ReadPlan {
            required: slot.request(&self.reader, self.generation)?,
            prefetch: None,
        };
        if slot.ready() {
            if self.adjacent.as_ref().map(|s| s.id) != next {
                self.adjacent = next.map(|id| Slot {
                    id,
                    state: State::Missing,
                });
            }
            if let Some(other) = &mut self.adjacent {
                plan.prefetch = other.request(&self.reader, self.generation)?;
            }
        } else if self
            .adjacent
            .as_ref()
            .is_some_and(|s| !s.ready() && Some(s.id) != next)
        {
            self.adjacent = None;
        }
        Ok(plan)
    }

    /// False for an obsolete transfer, including failures from an abandoned request.
    pub fn publish(&mut self, completed: Completion) -> Result<bool> {
        let Completion { ticket, result } = completed;
        let req = ticket.request;
        let id = req.at.key.id;
        let (target, other) = if self.current.as_ref().is_some_and(|s| s.id == id) {
            (&mut self.current, &self.adjacent)
        } else {
            (&mut self.adjacent, &self.current)
        };
        let live = Arc::ptr_eq(&self.reader, &ticket.reader) && req.generation == self.generation;
        let Some(slot) = target.as_mut().filter(|s| live && s.accepts(&req)) else {
            self.stats.stale = self.stats.stale.saturating_add(1);
            return Ok(false);
        };
        let checked = result.and_then(|data| {
            if let Some(page) = data.page() {
                req.at.ensure(
                    page.block == id && Arc::ptr_eq(&page.clip, &self.reader.binding.clip),
                    "page identity",
                )?;
                check_neighbors(page, other.as_ref().and_then(Slot::page), req.at)?;
            }
            Ok(data)
        });
        match checked {
            Ok(data) => {
                slot.state = State::Ready(data);
                self.stats.published = self.stats.published.saturating_add(1);
                Ok(true)
            }
            Err(e) => {
                slot.state = State::Failed(e.clone());
                Err(e)
            }
        }
    }

    /// No I/O, locks, allocation or eviction. Consume motion only on Ready.
    /// On failure the last complete local pose remains accessible in self.pose.
    pub fn try_sample(&mut self, seconds: f64, looping: bool) -> Result<Sample> {
        let id = self.reader.block(seconds, looping)?;
        let slot = self
            .current
            .iter_mut()
            .chain(&mut self.adjacent)
            .find(|s| s.id == id);
        match slot.map(|s| &mut s.state) {
            Some(State::Ready(data)) => {
                data.sample(seconds, looping, &mut self.pose)?;
                self.sampled = true;
                Ok(Sample::Ready)
            }
            Some(State::Failed(e)) => Err(e.clone()),
            _ => {
                self.stats.misses = self.stats.misses.saturating_add(1);
                if self.sampled {
                    self.stats.held_frames = self.stats.held_frames.saturating_add(1);
                    Ok(Sample::Held)
                } else {
                    Ok(Sample::Pending)
                }
            }
        }
    }
}

pub fn check_neighbors(page: &Page, other: Option<&Page>, at: Location) -> Result<()> {
    let grid = page.clip.grid()?;
    if grid.count() == 1 && page.clip.seamless {
        return check_endpoints(page, page, grid, at);
    }
    let Some(other) = other else { return Ok(()) };
    let (a, b) = if page.block < other.block {
        (page, other)
    } else {
        (other, page)
    };
    if a.block.checked_add(1) == Some(b.block) {
        a.check_next(b)?;
    }
    if page.clip.seamless && a.block == 0 && b.block.checked_add(1) == Some(grid.count()) {
        check_endpoints(a, b, grid, at)?;
    }
    Ok(())
}
