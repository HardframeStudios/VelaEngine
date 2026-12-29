//! Baked light by vertex and light UVs on the GPU: one buffer for all [`Plane`]s in use.
use super::BakedLightOptions;
use crate::{
    gpu::{BufferTooLarge, GeometryPool, RangeFreeList, wgpu as w},
    store::KeyMap,
};
use std::{ops::Range, sync::Arc};

/// One word for every vertex of a geometry, or of a group of its clusters.
#[derive(Clone)]
pub enum Plane {
    LightUvs(Arc<[[u16; 2]]>),
    /// A part of a plane of the asset. No two parts of one plane start at the same value.
    Light(Arc<[u32]>, Range<usize>),
}
impl Plane {
    /// Unique while the plane is held.
    pub fn key(&self) -> usize {
        self.bytes().as_ptr() as usize
    }
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::LightUvs(uvs) => bytemuck::cast_slice(uvs),
            Self::Light(light, part) => bytemuck::cast_slice(&light[part.clone()]),
        }
    }
    pub fn words(&self) -> u64 {
        self.bytes().len() as u64 / 4
    }
}

pub struct HeldPlane {
    pub plane: Plane,
    pub start: u32,
    /// How many levels need it.
    pub uses: u32,
}

/// Light UVs and light by vertex in one buffer. A plane that is not used any more stays
/// until its room is needed, so changing back is free.
#[derive(Default)]
pub struct PlanePool {
    pub buffer: Option<w::Buffer>,
    /// In words, as the lengths below.
    pub capacity: u64,
    pub len: u64,
    pub free: RangeFreeList,
    pub held: KeyMap<HeldPlane>,
    pub missing: Vec<Plane>,
    /// Since creation.
    pub written_bytes: u64,
    pub buffers_created: u32,
}

impl PlanePool {
    /// Start naming all planes that the scene uses now.
    pub fn begin(&mut self) {
        self.held.values_mut().for_each(|held| held.uses = 0);
        self.missing.clear();
    }

    pub fn require(&mut self, plane: Plane) {
        match self.held.get_mut(&plane.key()) {
            Some(held) => held.uses += 1,
            None => self.missing.push(plane),
        }
    }

    /// Take back one [`Self::require`].
    pub fn release(&mut self, key: usize) {
        if let Some(held) = self.held.get_mut(&key) {
            held.uses = held.uses.saturating_sub(1);
        }
    }

    pub fn start(&self, key: usize) -> Option<u32> {
        self.held.get(&key).map(|held| held.start)
    }

    /// Bring what is missing to the GPU if there is room. What is held keeps its place.
    /// Otherwise everything stays missing.
    pub fn commit_in_place(&mut self, queue: &w::Queue) -> bool {
        if self.missing.is_empty() {
            return true;
        }
        let mut missing = std::mem::take(&mut self.missing);
        missing.sort_unstable_by_key(Plane::key);
        let mut placed = Vec::with_capacity(missing.len());
        placed.extend(
            missing
                .chunk_by(|a, b| a.key() == b.key())
                .map(|same| HeldPlane {
                    plane: same[0].clone(),
                    start: 0,
                    uses: same.len() as u32,
                }),
        );
        let fits = self.place(&mut placed) || {
            self.release_unused();
            self.place(&mut placed)
        };
        if fits {
            self.write(queue, placed);
            missing.clear();
        }
        self.missing = missing;
        fits
    }

    /// Bring what is missing to the GPU, if need be with everything packed anew or in a larger
    /// buffer. `places` says how many layers the light in use is made of, to size the spare
    /// room.
    pub fn commit(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        places: u64,
        options: &BakedLightOptions,
    ) -> Result<(), BufferTooLarge> {
        if self.commit_in_place(queue) {
            return Ok(());
        }
        // Check capacity before draining `self.held`, so a refused commit keeps the pool intact.
        let limit = GeometryPool::storage_limit(device) / 4;
        let held_words: u64 = self.held.values().map(|held| held.plane.words()).sum();
        let missing_words: u64 = self
            .missing
            .chunk_by(|a, b| a.key() == b.key())
            .map(|same| same[0].words())
            .sum();
        let required_words = held_words + missing_words;
        if required_words > limit {
            return Err(BufferTooLarge {
                required: required_words * 4,
                limit: limit * 4,
            });
        }
        let missing = std::mem::take(&mut self.missing);
        let mut all = Vec::with_capacity(self.held.len() + missing.len());
        all.extend(self.held.drain().map(|(_, held)| held));
        all.extend(
            missing
                .chunk_by(|a, b| a.key() == b.key())
                .map(|same| HeldPlane {
                    plane: same[0].clone(),
                    start: 0,
                    uses: same.len() as u32,
                }),
        );
        all.sort_unstable_by_key(|held| held.plane.key());
        let (mut total, mut light) = (0, 0);
        for held in &all {
            total += held.plane.words();
            light += u64::from(matches!(held.plane, Plane::Light(..))) * held.plane.words();
        }
        self.free.clear();
        self.len = 0;
        let spare = light.div_ceil(places.max(1)) * u64::from(options.spare_layers);
        if total + spare > self.capacity || self.buffer.is_none() {
            let grown = self.capacity + self.capacity / 2;
            self.capacity = (total + spare).max(grown).clamp(4, limit.max(4));
            self.buffer = Some(GeometryPool::storage_buffer(
                device,
                "vela baked vertices",
                self.capacity * 4,
            ));
            self.buffers_created += 1;
        }
        self.place(&mut all);
        self.write(queue, all);
        Ok(())
    }

    /// Find room for all `planes` or for none.
    pub fn place(&mut self, planes: &mut [HeldPlane]) -> bool {
        for i in 0..planes.len() {
            let words = planes[i].plane.words();
            let (free, len) = (&mut self.free, &mut self.len);
            match GeometryPool::alloc_range(free, len, self.capacity, words) {
                Some(start) => planes[i].start = start as u32,
                None => {
                    for held in &planes[..i] {
                        self.free.free(u64::from(held.start), held.plane.words());
                    }
                    self.free.trim_tail(&mut self.len);
                    return false;
                }
            }
        }
        self.buffer.is_some()
    }

    pub fn release_unused(&mut self) {
        let free = &mut self.free;
        self.held.retain(|_, held| {
            if held.uses == 0 {
                free.free(u64::from(held.start), held.plane.words());
            }
            held.uses != 0
        });
        self.free.trim_tail(&mut self.len);
    }

    /// Neighbours in the buffer go up in one write.
    pub fn write(&mut self, queue: &w::Queue, mut placed: Vec<HeldPlane>) {
        let Some(buffer) = &self.buffer else { return };
        placed.sort_unstable_by_key(|held| held.start);
        let end = |held: &HeldPlane| u64::from(held.start) + held.plane.words();
        for run in placed.chunk_by(|a, b| end(a) == u64::from(b.start)) {
            let size = run.iter().map(|held| held.plane.words() * 4).sum();
            let offset = u64::from(run[0].start) * 4;
            let Some(mut dst) = w::BufferSize::new(size)
                .and_then(|size| queue.write_buffer_with(buffer, offset, size))
            else {
                continue;
            };
            let mut at = 0;
            for held in run {
                let bytes = held.plane.bytes();
                dst.slice(at..at + bytes.len()).copy_from_slice(bytes);
                at += bytes.len();
            }
            self.written_bytes += size;
        }
        let keyed = placed.into_iter().map(|held| (held.plane.key(), held));
        self.held.extend(keyed);
    }
}
