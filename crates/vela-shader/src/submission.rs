//! Learn what became of recorded work.
//!
//! State that changes while commands are recorded is wrong when the encoder is then dropped:
//! the GPU never did the work. No call of the application is needed to find out. `wgpu` runs
//! the callbacks of an encoder after its submission and drops them together with an encoder
//! that is never submitted. A [`Submission`] tells the two apart, a [`Journal`] keeps what has
//! to be done again, and a [`Readback`] frees its buffer in both cases.
use std::{
    cell::RefCell,
    collections::{VecDeque, hash_map::DefaultHasher},
    hash::{BuildHasher, BuildHasherDefault},
    ops::RangeBounds,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};
use wgpu as w;

/// Recorded, and not known to be submitted.
pub const OPEN: u8 = 0;
/// The GPU has finished the work.
pub const DONE: u8 = 1;
/// The encoder was dropped, or a buffer could not be mapped.
pub const DROPPED: u8 = 2;
/// Of a [`Readback`]: nothing was asked for.
pub const IDLE: u8 = 3;

/// Sits in a callback. Dropped without a call, it reports [`DROPPED`].
#[derive(Debug)]
pub struct Witness {
    pub state: Arc<AtomicU8>,
    pub outcome: u8,
}

impl Witness {
    pub fn new(state: &Arc<AtomicU8>) -> Self {
        state.store(OPEN, Ordering::Release);
        Self {
            state: state.clone(),
            outcome: DROPPED,
        }
    }

    pub fn report(mut self, outcome: u8) {
        self.outcome = outcome;
    }
}

impl Drop for Witness {
    fn drop(&mut self) {
        self.state.store(self.outcome, Ordering::Release);
    }
}

/// The fate of the work recorded into one encoder. Clones share it.
#[derive(Clone, Debug, Default)]
pub struct Submission(pub Arc<AtomicU8>);

impl Submission {
    /// A new one, and the callback that has to go into the encoder.
    pub fn watch() -> (Self, impl FnOnce() + Send + 'static) {
        let submission = Self::default();
        let witness = Witness::new(&submission.0);
        (submission, move || witness.report(DONE))
    }

    pub fn of(encoder: &w::CommandEncoder) -> Self {
        let (submission, done) = Self::watch();
        encoder.on_submitted_work_done(done);
        submission
    }

    /// Of the encoder of `pass`. Calls in a row for one pass share a callback, because each
    /// costs a promise in a browser.
    pub fn of_pass(pass: &w::ComputePass<'_>) -> Self {
        thread_local! {
            static LAST: RefCell<(u64, Submission)> = RefCell::default();
        }
        let key = BuildHasherDefault::<DefaultHasher>::default().hash_one(pass);
        LAST.with_borrow_mut(|(last, submission)| {
            if *last != key {
                let (new, done) = Self::watch();
                pass.on_submitted_work_done(done);
                (*last, *submission) = (key, new);
            }
            submission.clone()
        })
    }

    pub fn is_done(&self) -> bool {
        self.0.load(Ordering::Acquire) == DONE
    }

    pub fn is_dropped(&self) -> bool {
        self.0.load(Ordering::Acquire) == DROPPED
    }
}

/// What the frames that are still on their way have changed.
#[derive(Clone, Debug)]
pub struct Journal<T>(pub VecDeque<(Submission, T)>);

impl<T> Default for Journal<T> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

impl<T> Journal<T> {
    /// More frames are never on their way at once. The oldest is taken for submitted.
    pub const FRAMES: usize = 8;

    pub fn note(&mut self, submission: &Submission, change: T) {
        // From the front only: what came after a dropped frame says what may be undone.
        while (self.0.front()).is_some_and(|(submission, _)| submission.is_done())
            || self.0.len() == Self::FRAMES
        {
            self.0.pop_front();
        }
        self.0.reserve(Self::FRAMES - self.0.len());
        self.0.push_back((submission.clone(), change));
    }

    /// The change of the newest frame, if that one was dropped. Call it until it returns `None`
    /// to undo frames in reverse order, and then [`Self::take_dropped`] for those that a frame
    /// not known to be dropped came after.
    pub fn take_last_dropped(&mut self) -> Option<T> {
        let last = self
            .0
            .pop_back_if(|(submission, _)| submission.is_dropped());
        last.map(|(_, change)| change)
    }

    /// The change of a frame that was dropped, oldest first. Call it until it returns `None`.
    pub fn take_dropped(&mut self) -> Option<T> {
        let mut frames = self.0.iter();
        let at = frames.position(|(submission, _)| submission.is_dropped())?;
        self.0.remove(at).map(|(_, change)| change)
    }
}

/// A buffer that is copied to and mapped without blocking, one frame at a time.
#[derive(Debug)]
pub struct Readback(pub Arc<AtomicU8>);

impl Default for Readback {
    fn default() -> Self {
        Self(Arc::new(AtomicU8::new(IDLE)))
    }
}

impl Readback {
    /// The buffer may not be used: it is mapped, or will be.
    pub fn is_pending(&self) -> bool {
        self.0.load(Ordering::Acquire) != IDLE
    }

    /// Map `bounds` of `buffer` once the work of `encoder` is submitted.
    pub fn map(
        &self,
        encoder: &w::CommandEncoder,
        buffer: &w::Buffer,
        bounds: impl RangeBounds<w::BufferAddress>,
    ) {
        let witness = Witness::new(&self.0);
        encoder.map_buffer_on_submit(buffer, w::MapMode::Read, bounds, move |result| {
            witness.report(if result.is_ok() { DONE } else { DROPPED });
        });
    }

    /// Ends the wait. `true`: the buffer is mapped, read and unmap it. `false`: nothing came,
    /// and nothing will.
    pub fn take(&self) -> Option<bool> {
        let state = self.0.load(Ordering::Acquire);
        matches!(state, DONE | DROPPED).then(|| {
            self.0.store(IDLE, Ordering::Release);
            state == DONE
        })
    }
}
