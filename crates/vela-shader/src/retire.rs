//! Give the memory of replaced buffers and textures back at once.
//!
//! In a browser, dropping a `wgpu` handle frees nothing: the memory waits for the garbage
//! collector, which does not know how much of it there is. `destroy()` frees it, but a frame
//! that uses a destroyed resource cannot be submitted. A [`Retired`] list knows which command
//! encoders may still use what was replaced and destroys it after the last of them.
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu as w;

/// The handles of `wgpu` stay on one thread in a browser.
#[cfg(target_arch = "wasm32")]
pub use std::rc::Rc as Shared;
#[cfg(not(target_arch = "wasm32"))]
pub use std::sync::Arc as Shared;

/// First value of a counter of replaced resources. No other counter reaches it, so a bind group
/// kept under a number never passes for one of another pool, pyramid or instance buffer.
/// It is never zero.
pub fn first_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed) << 32
}

/// Something with memory of its own on the GPU.
#[derive(Clone, Debug)]
pub enum Resource {
    Buffer(w::Buffer),
    Texture(w::Texture),
}

impl Resource {
    pub fn destroy(&self) {
        match self {
            Self::Buffer(buffer) => buffer.destroy(),
            Self::Texture(texture) => texture.destroy(),
        }
    }
}

impl From<&w::Buffer> for Resource {
    fn from(buffer: &w::Buffer) -> Self {
        Self::Buffer(buffer.clone())
    }
}

impl From<&w::Texture> for Resource {
    fn from(texture: &w::Texture) -> Self {
        Self::Texture(texture.clone())
    }
}

/// The whole texture, not only what the view shows of it.
impl From<&w::TextureView> for Resource {
    fn from(view: &w::TextureView) -> Self {
        Self::Texture(view.texture().clone())
    }
}

/// While one is alive, nothing that was in use when it was made is destroyed.
#[derive(Clone, Debug)]
pub struct Hold(pub Arc<()>);

/// What the holders of one [`Hold`] may still use, besides everything in later epochs.
#[derive(Debug)]
pub struct Epoch {
    pub held: Weak<()>,
    pub resources: Vec<Resource>,
}

/// The state behind a [`Retired`] that is on.
#[derive(Debug, Default)]
pub struct Bin {
    /// Oldest first. A resource goes when its epoch and all before it are held by nobody.
    pub epochs: VecDeque<Epoch>,
    /// Waits for the next [`Hold`] to be made, and for its end.
    pub late: Vec<Resource>,
    /// How many resources were destroyed so far.
    pub destroyed: u64,
}

impl Bin {
    pub fn hold(&mut self) -> Hold {
        if self.late.is_empty()
            && let Some(last) = self.epochs.back()
            && last.resources.is_empty()
            && let Some(held) = last.held.upgrade()
        {
            return Hold(held);
        }
        // With frames in flight all the time a hold that is shared never ends. Nothing may
        // wait for one that later frames get too.
        let held = Arc::new(());
        self.epochs.push_back(Epoch {
            held: Arc::downgrade(&held),
            resources: std::mem::take(&mut self.late),
        });
        Hold(held)
    }

    pub fn retire(&mut self, resource: Resource) {
        self.collect();
        match self.epochs.back_mut() {
            Some(last) => last.resources.push(resource),
            None => {
                resource.destroy();
                self.destroyed += 1;
            }
        }
    }

    /// Destroy what nobody holds any longer.
    pub fn collect(&mut self) {
        while self
            .epochs
            .front()
            .is_some_and(|epoch| epoch.held.strong_count() == 0)
            && let Some(epoch) = self.epochs.pop_front()
        {
            epoch.resources.iter().for_each(Resource::destroy);
            self.destroyed += epoch.resources.len() as u64;
        }
    }
}

/// Where the owner of a resource puts it once another took its place. Clones share one list.
///
/// Off by default: then a replaced resource is only dropped, which is all that native
/// backends need. Whoever turns a list on takes a [`Self::hold`] for every encoder and pass
/// that uses its resources.
#[derive(Clone, Debug, Default)]
pub struct Retired(pub Option<Shared<Mutex<Bin>>>);

impl Retired {
    /// Whether replaced resources need an explicit `destroy()` here.
    pub const NEEDED: bool = cfg!(target_arch = "wasm32");

    pub fn on() -> Self {
        Self(Some(Shared::new(Mutex::new(Bin::default()))))
    }

    pub fn is_on(&self) -> bool {
        self.0.is_some()
    }

    pub fn lock(&self) -> Option<MutexGuard<'_, Bin>> {
        let bin = self.0.as_ref()?;
        Some(bin.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Destroy a replaced resource as soon as no hold is left: at once if there is none.
    /// Nothing may bind it from now on.
    pub fn retire(&self, resource: impl Into<Resource>) {
        if let Some(mut bin) = self.lock() {
            bin.retire(resource.into());
        }
    }

    /// Like [`Self::retire`], but wait for the next hold too: for what a caller can have
    /// bound in the encoder of the frame that is about to be recorded.
    pub fn retire_after_next(&self, resource: impl Into<Resource>) {
        if let Some(mut bin) = self.lock() {
            bin.late.push(resource.into());
        }
    }

    /// Keep everything that is in use now until the result is dropped.
    pub fn hold(&self) -> Option<Hold> {
        self.lock().map(|mut bin| bin.hold())
    }

    pub fn renew<'a>(&'a self, device: &'a w::Device) -> Renew<'a> {
        let retired = self;
        Renew { device, retired }
    }

    pub fn collect(&self) {
        if let Some(mut bin) = self.lock() {
            bin.collect();
        }
    }
}

/// Makes buffers that take the place of smaller ones.
pub struct Renew<'a> {
    pub device: &'a w::Device,
    pub retired: &'a Retired,
}

impl Renew<'_> {
    /// Replace `old` by an empty buffer. The old one waits as in
    /// [`Retired::retire_after_next`].
    pub fn buffer(&self, old: &mut w::Buffer, label: &str, size: u64, usage: w::BufferUsages) {
        self.retired.retire_after_next(&*old);
        *old = self.device.create_buffer(&w::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
    }
}

/// End `holds` when recorded work is finished, or dropped without having been submitted. The
/// result goes to `on_submitted_work_done` of the encoder or pass. `None` without any hold.
pub fn when_done<const N: usize>(
    holds: [Option<Hold>; N],
) -> Option<impl FnOnce() + Send + 'static> {
    holds
        .iter()
        .any(Option::is_some)
        .then_some(move || drop(holds))
}
