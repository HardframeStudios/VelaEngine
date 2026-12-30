//! Baked light by vertex and light UVs on the GPU: one buffer for all [`Plane`]s in use.
use super::BakedLightOptions;
use crate::{
    asset::light::AssetLight,
    gpu::{BufferTooLarge, GeometryPool, RangeFreeList, wgpu as w},
    store::KeyMap,
};
use std::{
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};
use vela_shader::Retired;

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
    /// The array it is a part of, and how many hold that.
    pub fn owners(&self) -> (usize, usize) {
        match self {
            Self::LightUvs(uvs) => (uvs.as_ptr() as usize, Arc::strong_count(uvs)),
            Self::Light(light, _) => (light.as_ptr() as usize, Arc::strong_count(light)),
        }
    }
}

/// The map of a one-based layer.
pub type MapOf = (Arc<AssetLight>, u32);

/// Light that keeps its place on the GPU while this is alive, whether or not the frame uses
/// it. [`super::super::ahead::SceneAhead`] has one.
#[derive(Default)]
pub struct Pins {
    /// By [`Plane::key`].
    pub planes: Mutex<KeyMap<Plane>>,
    pub maps: Mutex<Vec<MapOf>>,
}
impl Pins {
    pub fn planes(&self) -> MutexGuard<'_, KeyMap<Plane>> {
        self.planes.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn maps(&self) -> MutexGuard<'_, Vec<MapOf>> {
        self.maps.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct HeldPlane {
    pub plane: Plane,
    pub start: u32,
    /// How many levels need it.
    pub uses: u32,
}

/// Light UVs and light by vertex in one buffer. A plane that is not used any more stays
/// until its room is needed, so changing back is free. One in [`Self::pins`] stays even then.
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
    /// Takes the buffer that a larger one replaces.
    pub retired: Retired,
    pub pins: Vec<Weak<Pins>>,
    /// Set by [`Self::reserve_exact`]: [`BakedLightOptions::spare_layers`] no longer counts.
    pub exact: bool,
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
        let spare = if self.exact { 0 } else { spare };
        if total + spare > self.capacity || self.buffer.is_none() {
            let grown = self.capacity + self.capacity / 2;
            let words = (total + spare).max(grown).clamp(4, limit.max(4));
            // All planes are written again: the old buffer can go before the new one comes.
            self.buffer.iter().for_each(|old| self.retired.retire(old));
            self.renew(device, words);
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

    /// Give up what neither the last frame uses nor [`Self::pins`] keep.
    pub fn release_unused(&mut self) {
        let pins: Vec<_> = self.pins.iter().filter_map(Weak::upgrade).collect();
        let pins: Vec<_> = pins.iter().map(|pins| pins.planes()).collect();
        self.release_where(|key, held| {
            held.uses == 0 && !pins.iter().any(|pins| pins.contains_key(&key))
        });
    }

    /// Give up what nobody but this pool has any longer: no scene, no asset, no pin. The scene
    /// drawn last has all that is in use, so what it used before may go.
    pub fn release_dead(&mut self) {
        self.pins.retain(|pins| pins.strong_count() != 0);
        let mut own = KeyMap::<usize>::default();
        own.reserve(self.held.len());
        for plane in (self.held.values().map(|held| &held.plane)).chain(&self.missing) {
            *own.entry(plane.owners().0).or_default() += 1;
        }
        self.release_where(|_, held| {
            let (array, owners) = held.plane.owners();
            own.get(&array) == Some(&owners)
        });
    }

    /// Give up the planes that `gone` names by key.
    pub fn release_where(&mut self, gone: impl Fn(usize, &HeldPlane) -> bool) {
        let free = &mut self.free;
        // Arrays go after all their parts were looked at, as `gone` may count who holds them.
        let mut left = Vec::with_capacity(self.held.len());
        for (&key, held) in &self.held {
            if gone(key, held) {
                left.push(key);
            }
        }
        for key in left {
            if let Some(held) = self.held.remove(&key) {
                free.free(u64::from(held.start), held.plane.words());
            }
        }
        self.free.trim_tail(&mut self.len);
    }

    /// A new buffer for `words`, with nothing in it yet. Returns the old one.
    pub fn renew(&mut self, device: &w::Device, words: u64) -> Option<w::Buffer> {
        self.capacity = words;
        self.buffers_created += 1;
        let new = GeometryPool::storage_buffer(device, "vela baked vertices", words * 4);
        self.buffer.replace(new)
    }

    pub fn held_words(&self) -> u64 {
        self.held.values().map(|held| held.plane.words()).sum()
    }

    pub fn check(&self, words: u64, limit: u64) -> Result<(), BufferTooLarge> {
        if words <= limit {
            return Ok(());
        }
        Err(BufferTooLarge {
            required: words * 4,
            limit: limit * 4,
        })
    }

    /// Make the buffer hold `words` and no more, for light whose size is known. What is there
    /// keeps its place. More light than that makes the buffer grow as usual.
    pub fn reserve_exact(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        words: u64,
    ) -> Result<(), BufferTooLarge> {
        self.check(words, GeometryPool::storage_limit(device) / 4)?;
        self.exact = true;
        if words > self.capacity
            && let Some(old) = self.renew(device, words)
            && let Some(new) = &self.buffer
        {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&old, 0, new, 0, self.len * 4);
            queue.submit([encoder.finish()]);
            self.retired.retire(&old);
        }
        Ok(())
    }

    /// Room for `words` more besides what is used or pinned, in one piece. `true` when what is
    /// held had to move together for it, so that whoever knows its places asks again. The GPU
    /// copies it: nothing is sent a second time.
    pub fn make_room(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        words: u64,
    ) -> Result<bool, BufferTooLarge> {
        self.release_dead();
        if self.len + words > self.capacity {
            self.release_unused();
        }
        if self.len + words <= self.capacity {
            return Ok(false);
        }
        let limit = GeometryPool::storage_limit(device) / 4;
        let total = self.held_words() + words;
        self.check(total, limit)?;
        if total > self.capacity && self.len + words <= limit {
            let exact = self.exact;
            self.reserve_exact(device, queue, self.len + words)?;
            self.exact = exact;
            return Ok(false);
        }
        if let Some(old) = self.renew(device, total.max(self.capacity))
            && let Some(new) = &self.buffer
        {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut all: Vec<_> = self.held.values_mut().collect();
            all.sort_unstable_by_key(|held| held.start);
            self.free.clear();
            self.len = 0;
            for held in all {
                let (from, words) = (u64::from(held.start), held.plane.words());
                encoder.copy_buffer_to_buffer(&old, from * 4, new, self.len * 4, words * 4);
                held.start = self.len as u32;
                self.len += words;
            }
            queue.submit([encoder.finish()]);
            self.retired.retire(&old);
        }
        Ok(true)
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
