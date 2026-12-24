//! Persistent scoped worker pool and cached CPU parallelism queries.
//!
//! Avoids repeated `available_parallelism()` syscalls and per-call OS thread
//! creation/teardown across SIMD culling, instance table rebuilds, software
//! sphere rasterization, and virtual geometry DAG construction.

use std::{
    any::Any,
    cell::Cell,
    num::NonZeroUsize,
    sync::{
        Arc, Condvar, LazyLock, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

/// Cached hardware logical CPU count (at least 1).
pub static CPU_COUNT: LazyLock<usize> =
    LazyLock::new(|| thread::available_parallelism().map_or(1, NonZeroUsize::get));

/// Lazily initialized global persistent worker pool.
pub static GLOBAL_POOL: LazyLock<WorkerPool> = LazyLock::new(|| {
    let helpers = cpu_count().saturating_sub(1);
    WorkerPool::new(helpers.max(usize::from(cfg!(all(
        feature = "async-asset",
        not(target_arch = "wasm32")
    )))))
});

thread_local! {
    /// Set on pool helper threads so nested calls run inline and never deadlock.
    pub static IS_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Return the cached logical CPU count (`>= 1`), querying the OS at most once.
#[inline]
pub fn cpu_count() -> usize {
    *CPU_COUNT
}

/// Calls of [`admit`] still to refuse, and the length of the current refusal run.
pub static ADMIT_SKIP: AtomicU32 = AtomicU32::new(0);
pub static ADMIT_BACKOFF: AtomicU32 = AtomicU32::new(0);
/// Longest run of refused calls before the pool is tried again.
pub const MAX_BACKOFF: u32 = 256;

/// Whether a job of well under a millisecond should try the pool now.
///
/// On a saturated machine the helpers wake after the caller has done all the
/// work, and their wake-ups only cost time. After such a job this refuses the
/// next call, then twice as many after each further miss up to
/// [`MAX_BACKOFF`], so the pool is probed again without paying for it often.
/// Callers run their serial path on `false`. Long jobs need not ask.
#[inline]
pub fn admit() -> bool {
    let skip = ADMIT_SKIP.load(Ordering::Relaxed);
    if skip == 0 {
        return true;
    }
    ADMIT_SKIP.store(skip - 1, Ordering::Relaxed);
    false
}

/// Record whether any helper took part in the job that just ended.
#[inline]
pub fn note_helpers(helped: bool) {
    let backoff = if helped {
        0
    } else {
        (ADMIT_BACKOFF.load(Ordering::Relaxed).saturating_mul(2)).clamp(1, MAX_BACKOFF)
    };
    ADMIT_BACKOFF.store(backoff, Ordering::Relaxed);
    ADMIT_SKIP.store(backoff, Ordering::Relaxed);
}

/// Type-erased scoped job descriptor executed by persistent pool threads.
///
/// Worker IDs are claimed one at a time under the state mutex, by the caller
/// as well as by the helpers. A helper that wakes late finds nothing left to
/// claim, so the caller never waits for a thread that has not started work.
pub struct PoolJob {
    pub invoke: unsafe fn(*const (), usize),
    pub data: *const (),
    /// Worker IDs of the job: `0..workers`. Zero while the pool is idle.
    pub workers: usize,
    /// Lowest worker ID that nobody has claimed yet.
    pub next: usize,
    /// Helpers inside `invoke` right now.
    pub running: usize,
    /// Worker IDs that helpers claimed.
    pub helped: usize,
}

// SAFETY: `PoolJob::data` points to a `Sync` closure on the caller's stack. A
// helper reads it only while claiming a worker ID under the state mutex, and
// `parallel_workers` returns or unwinds only after it has, under that mutex,
// seen every ID claimed and `running == 0`.
unsafe impl Send for PoolJob {}

/// Mutable synchronization state shared between the caller and helper threads.
pub struct PoolState {
    pub shutdown: bool,
    #[cfg(feature = "async-asset")]
    pub background_active: usize,
    #[cfg(feature = "async-asset")]
    pub background: std::collections::VecDeque<Box<dyn FnOnce() + Send>>,
    #[cfg(feature = "async-asset")]
    pub sleeping: Vec<bool>,
    pub job: PoolJob,
    pub panic_payload: Option<Box<dyn Any + Send + 'static>>,
}

/// Shared synchronization primitives for [`WorkerPool`].
pub struct PoolShared {
    pub state: Mutex<PoolState>,
    /// One wakeup per selected helper, indexed by `wid - 1`. A short view
    /// job should not wake the full pool and contend for the job lock.
    pub cvar_start: Box<[Condvar]>,
    pub cvar_done: Condvar,
}

pub type RunJob = dyn Fn(usize, &(dyn Fn(usize) + Sync)) + Send + Sync;
#[cfg(feature = "async-asset")]
pub type SubmitJob = dyn Fn(Box<dyn FnOnce() + Send>) -> bool + Send + Sync;

/// Only expose operations on the live pool. In particular, safe callers must
/// never be able to replace a scoped pointer or reset its completion counter.
pub struct WorkerPool {
    pub helper_count: usize,
    pub run: Box<RunJob>,
    #[cfg(feature = "async-asset")]
    pub submit: Box<SubmitJob>,
    pub shutdown: Box<dyn Fn() + Send + Sync>,
    pub handles: Vec<JoinHandle<()>>,
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        (self.shutdown)();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

pub struct BusyGuard<'a>(pub &'a AtomicBool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A panic payload can itself panic in Drop. Do not lose a worker to it.
pub fn discard_panic(payload: Box<dyn Any + Send>) {
    if let Err(nested) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
        std::mem::forget(nested);
    }
}

/// Dummy function pointer stored when the pool is idle.
///
/// # Safety
/// No-op; safe to call with any pointer and worker index.
pub unsafe fn noop_job(_data: *const (), _wid: usize) {}

/// Trampoline invoking a concrete `F: Fn(usize) + Sync` from a type-erased pointer.
///
/// # Safety
/// `data` must point to a valid, live `F` for the duration of the call.
pub unsafe fn invoke_job<F: Fn(usize) + Sync>(data: *const (), wid: usize) {
    // SAFETY: Caller guarantees `data` points to a live `F: Sync` until all helpers finish.
    let f = unsafe { &*data.cast::<F>() };
    f(wid);
}

/// Lock the pool state. A poisoned lock still holds consistent counters:
/// they are only written with the lock held and no user code runs under it.
#[inline]
pub fn lock_state(shared: &PoolShared) -> std::sync::MutexGuard<'_, PoolState> {
    shared
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Main loop executed by persistent helper thread `wid` (`1..=helper_count`).
///
/// # Safety
/// Only the pool's exclusive dispatcher may install jobs or change the
/// barrier. Each worker must have a distinct valid index in the shared pool.
pub unsafe fn helper_loop(wid: usize, shared: Arc<PoolShared>) {
    IS_POOL_WORKER.with(|flag| flag.set(true));
    let mut st = lock_state(&shared);
    loop {
        while st.job.next >= st.job.workers {
            #[cfg(feature = "async-asset")]
            if st.background_active < st.sleeping.len().div_ceil(2)
                && let Some(task) = st.background.pop_front()
            {
                st.background_active += 1;
                // Owned tasks never participate in the scoped job's barrier.
                // Check for a new foreground job before taking another task.
                drop(st);
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)) {
                    discard_panic(payload);
                }
                st = lock_state(&shared);
                st.background_active -= 1;
                continue;
            }
            if st.shutdown {
                return;
            }
            #[cfg(feature = "async-asset")]
            {
                st.sleeping[wid - 1] = true;
            }
            st = shared.cvar_start[wid - 1]
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            #[cfg(feature = "async-asset")]
            {
                st.sleeping[wid - 1] = false;
            }
        }
        let claimed = st.job.next;
        st.job.next += 1;
        st.job.running += 1;
        st.job.helped += 1;
        let (invoke, data) = (st.job.invoke, st.job.data);
        drop(st);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: the caller keeps `data` alive while `running > 0`.
            unsafe { invoke(data, claimed) };
        }));

        st = lock_state(&shared);
        let discarded = res.err().and_then(|payload| {
            if st.panic_payload.is_some() {
                Some(payload)
            } else {
                st.panic_payload = Some(payload);
                None
            }
        });
        st.job.running -= 1;
        if st.job.running == 0 && st.job.next >= st.job.workers {
            shared.cvar_done.notify_one();
        }
        if let Some(payload) = discarded {
            drop(st);
            discard_panic(payload);
            st = lock_state(&shared);
        }
    }
}

impl WorkerPool {
    /// Never run background work on the submitting thread. A full queue or
    /// unavailable pool returns false so a frame can retry rather than wait.
    #[cfg(feature = "async-asset")]
    pub fn try_submit(&self, task: impl FnOnce() + Send + 'static) -> bool {
        (self.submit)(Box::new(task))
    }

    #[cfg(feature = "async-asset")]
    pub const QUEUE_LIMIT: usize = 64;
    /// Spawn `helper_count` persistent worker threads (`0` when single-core).
    pub fn new(helper_count: usize) -> Self {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                shutdown: false,
                #[cfg(feature = "async-asset")]
                background_active: 0,
                #[cfg(feature = "async-asset")]
                background: std::collections::VecDeque::with_capacity(Self::QUEUE_LIMIT),
                #[cfg(feature = "async-asset")]
                sleeping: vec![false; helper_count],
                job: PoolJob {
                    invoke: noop_job,
                    data: core::ptr::null(),
                    workers: 0,
                    next: 0,
                    running: 0,
                    helped: 0,
                },
                panic_payload: None,
            }),
            cvar_start: (0..helper_count).map(|_| Condvar::new()).collect(),
            cvar_done: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(helper_count);
        for wid in 1..=helper_count {
            let s = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("vela-worker-{wid}"))
                // SAFETY: only the closures below own state, with a single
                // dispatch lock and one helper per successfully spawned ID.
                .spawn(move || unsafe { helper_loop(wid, s) })
            {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let spawned = handles.len();
        let busy = AtomicBool::new(false);
        let stop = Arc::clone(&shared);
        #[cfg(feature = "async-asset")]
        let queue = Arc::clone(&shared);
        #[cfg(feature = "async-asset")]
        lock_state(&queue).sleeping.truncate(spawned);
        Self {
            helper_count: spawned,
            shutdown: Box::new(move || {
                lock_state(&stop).shutdown = true;
                for start in &stop.cvar_start {
                    start.notify_all();
                }
            }),
            #[cfg(feature = "async-asset")]
            submit: Box::new(move |task| {
                let mut state = lock_state(&queue);
                if state.shutdown || spawned == 0 || state.background.len() >= Self::QUEUE_LIMIT {
                    return false;
                }
                state.background.push_back(task);
                // Wake a helper that sleeps, the last one first: short view jobs use the
                // first. With none asleep, the next helper to finish takes the task.
                if let Some(index) = state.sleeping.iter().rposition(|&asleep| asleep) {
                    state.sleeping[index] = false;
                    queue.cvar_start[index].notify_one();
                }
                true
            }),
            // SAFETY: this closure exclusively owns the dispatcher and its lock.
            run: Box::new(move |workers, body| unsafe {
                dispatch(&shared, &busy, spawned, workers, body)
            }),
            handles,
        }
    }
}

/// Access the lazily initialized global [`WorkerPool`].
#[inline]
pub fn global_pool() -> &'static WorkerPool {
    &GLOBAL_POOL
}

/// Execute `body(wid)` once for every `wid in 0..workers`. The caller runs
/// `wid = 0` and then whatever the persistent helpers have not claimed, so a
/// busy machine that is slow to wake them costs no more than the serial loop.
///
/// Re-entrant or concurrent nested invocations fall back to running inline on the
/// caller thread without deadlocking.
pub fn parallel_workers<F: Fn(usize) + Sync>(workers: usize, body: F) {
    if workers == 0 {
        return;
    }
    let workers = workers.min(cpu_count());
    if workers <= 1 {
        body(0);
        return;
    }
    let inline = || (0..workers).for_each(&body);
    if IS_POOL_WORKER.with(Cell::get) {
        return inline();
    }
    (global_pool().run)(workers, &body);
}

/// # Safety
/// All dispatches on `shared` must use the same exclusive `busy` flag.
/// The shared state is accessible only to this dispatcher and its helpers.
pub unsafe fn dispatch(
    shared: &PoolShared,
    busy: &AtomicBool,
    count: usize,
    workers: usize,
    body: &(dyn Fn(usize) + Sync),
) {
    let inline = || (0..workers).for_each(body);
    let helpers = workers.saturating_sub(1).min(count);
    if helpers == 0
        || busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        return inline();
    }
    let guard = BusyGuard(busy);
    {
        let mut st = lock_state(shared);
        st.job = PoolJob {
            invoke: invoke_job::<&(dyn Fn(usize) + Sync)>,
            data: (&raw const body).cast::<()>(),
            workers,
            next: 1,
            running: 0,
            helped: 0,
        };
        st.panic_payload = None;
    }
    // A helper claims under the state mutex, so one that has not reached
    // wait() yet still sees the job; one that wakes after it is done sees none.
    for start in &shared.cvar_start[..helpers] {
        start.notify_one();
    }

    let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut wid = 0;
        loop {
            body(wid);
            let mut st = lock_state(shared);
            if st.job.next >= st.job.workers {
                break;
            }
            wid = st.job.next;
            st.job.next += 1;
        }
    }));

    let worker_panic = {
        let mut st = lock_state(shared);
        // After a caller panic nobody may claim what is left.
        st.job.next = st.job.workers;
        while st.job.running > 0 {
            st = shared
                .cvar_done
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        note_helpers(st.job.helped > 0);
        st.job = PoolJob {
            invoke: noop_job,
            data: core::ptr::null(),
            workers: 0,
            next: 0,
            running: 0,
            helped: 0,
        };
        st.panic_payload.take()
    };
    drop(guard);

    if let Err(payload) = caller_res {
        if let Some(other) = worker_panic {
            discard_panic(other);
        }
        std::panic::resume_unwind(payload);
    }
    if let Some(payload) = worker_panic {
        std::panic::resume_unwind(payload);
    }
}

/// Execute `body(index)` for every `index in 0..count` using dynamic atomic
/// work stealing across up to `max_workers` threads (including the caller).
pub fn parallel_for<F: Fn(usize) + Sync>(count: usize, max_workers: usize, body: F) {
    if count == 0 {
        return;
    }
    let workers = count.min(max_workers).min(cpu_count());
    if workers <= 1 {
        for i in 0..count {
            body(i);
        }
        return;
    }
    let cursor = AtomicUsize::new(0);
    parallel_workers(workers, |_wid| {
        loop {
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            body(i);
        }
    });
}

/// [`parallel_for`] that collects `task(index)` in index order in one allocation.
pub fn parallel_map<T, F>(count: usize, max_workers: usize, task: F) -> Vec<T>
where
    T: Send + Sync,
    F: Fn(usize) -> T + Sync,
{
    struct OutPtr<T>(*mut std::mem::MaybeUninit<T>);
    // SAFETY: `parallel_for` hands each unique `index in 0..count` to at most one
    // worker, so writes to `ptr.add(index)` are strictly disjoint.
    unsafe impl<T: Send> Sync for OutPtr<T> {}
    impl<T> OutPtr<T> {
        #[inline]
        unsafe fn write(&self, index: usize, value: T) {
            // SAFETY: caller ensures `index < count` and exclusive ownership of slot `index`.
            unsafe { (*self.0.add(index)).write(value) };
        }
    }

    if count == 0 {
        return Vec::new();
    }
    let mut out: Vec<std::mem::MaybeUninit<T>> = Vec::with_capacity(count);
    let ptr = OutPtr(out.as_mut_ptr());
    let initialized = AtomicUsize::new(0);
    parallel_for(count, max_workers, |index| {
        let value = task(index);
        // SAFETY: `parallel_for` guarantees every `index in 0..count` executes once.
        unsafe { ptr.write(index, value) };
        initialized.fetch_add(1, Ordering::Relaxed);
    });
    debug_assert_eq!(initialized.load(Ordering::Relaxed), count);
    let len = count;
    let cap = out.capacity();
    let raw = out.as_mut_ptr().cast::<T>();
    std::mem::forget(out);
    // SAFETY: all `0..count` elements were written exactly once before `parallel_for` returned,
    // `MaybeUninit<T>` has identical layout and alignment to `T`, and `raw` came from `Vec`.
    unsafe { Vec::from_raw_parts(raw, len, cap) }
}

/// Populate an existing slice `out` in parallel via indexed generator `task(index)` with zero
/// heap allocations (unlike [`parallel_map`], which allocates a new `Vec<T>`).
pub fn parallel_fill_with<T, F>(out: &mut [T], max_workers: usize, task: F)
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let count = out.len();
    if count == 0 {
        return;
    }
    let workers = max_workers.min(cpu_count()).min(count);
    if workers <= 1 {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = task(i);
        }
        return;
    }
    struct SlicePtr<T>(*mut T);
    // SAFETY: `parallel_for` executes each unique `index in 0..count` on at most one worker,
    // so writes to `ptr.add(index)` are strictly disjoint.
    unsafe impl<T: Send> Sync for SlicePtr<T> {}
    impl<T> SlicePtr<T> {
        #[inline]
        unsafe fn store(&self, index: usize, value: T) {
            // SAFETY: caller ensures `index < count` and exclusive access to slot `index`.
            unsafe { *self.0.add(index) = value };
        }
    }
    let ptr = SlicePtr(out.as_mut_ptr());
    parallel_for(count, workers, |index| {
        let value = task(index);
        // SAFETY: `parallel_for` visits every `index in 0..count` once.
        unsafe { ptr.store(index, value) };
    });
}

/// Elements below which [`parallel_fill`] copies on the caller alone.
pub const CONCAT_SERIAL: usize = 1 << 18;

/// Concatenate `parts` in order into `slots`, which they fill exactly, copying runs
/// of them on up to `max_workers` threads without per-grain mutexes. Every slot is
/// written when this returns. A page of `slots` is first touched by the thread that
/// fills it, so a large buffer is neither copied nor faulted in by one core.
///
/// For indexed generation into an existing slice, use [`parallel_fill_with`] or [`parallel_map`].
///
/// # Panics
/// When the parts and `slots` differ in length.
pub fn parallel_fill<T: Copy + Send + Sync>(
    slots: &mut [std::mem::MaybeUninit<T>],
    parts: &[&[T]],
    max_workers: usize,
) {
    let total: usize = parts.iter().map(|part| part.len()).sum();
    assert_eq!(slots.len(), total, "parts must fill the slots exactly");
    let fill = |run: &[&[T]], mut slots: &mut [std::mem::MaybeUninit<T>]| {
        for part in run {
            let (head, tail) = slots.split_at_mut(part.len());
            head.write_copy_of_slice(part);
            slots = tail;
        }
    };
    let workers = max_workers.min(cpu_count());
    if workers <= 1 || total < CONCAT_SERIAL {
        return fill(parts, slots);
    }
    struct SpanTask<'a, T> {
        run: &'a [&'a [T]],
        ptr: *mut std::mem::MaybeUninit<T>,
        len: usize,
    }
    // SAFETY: each `SpanTask` owns a strictly disjoint subslice of `slots` and is executed once
    // by `parallel_for`.
    unsafe impl<T: Send + Sync> Sync for SpanTask<'_, T> {}

    let grain = total.div_ceil(workers * 4);
    let mut tasks = Vec::with_capacity(workers * 4 + 1);
    let (mut rest, mut spare) = (parts, slots);
    while !rest.is_empty() {
        let (mut count, mut len) = (0, 0);
        while count < rest.len() && (count == 0 || len < grain) {
            len += rest[count].len();
            count += 1;
        }
        let (run, later) = rest.split_at(count);
        let (head, after) = spare.split_at_mut(len);
        tasks.push(SpanTask {
            run,
            ptr: head.as_mut_ptr(),
            len,
        });
        (rest, spare) = (later, after);
    }
    parallel_for(tasks.len(), workers, |index| {
        let task = &tasks[index];
        // SAFETY: `task.ptr..task.ptr+task.len` is a disjoint subslice of `slots` exclusively
        // assigned to `index`, and `parallel_for` joins before `slots` is returned.
        let dst = unsafe { std::slice::from_raw_parts_mut(task.ptr, task.len) };
        fill(task.run, dst);
    });
}

/// Concatenate `parts` in order with [`parallel_fill`].
pub fn parallel_concat<T: Copy + Send + Sync>(parts: &[&[T]], max_workers: usize) -> Vec<T> {
    let total: usize = parts.iter().map(|part| part.len()).sum();
    let mut out: Vec<T> = Vec::with_capacity(total);
    parallel_fill(&mut out.spare_capacity_mut()[..total], parts, max_workers);
    // SAFETY: `parallel_fill` returned, so it wrote each of the first `total`
    // slots of the spare capacity. A panic in it unwinds past this line.
    unsafe {
        out.set_len(total);
    }
    out
}

/// [`parallel_concat`] straight into a shared slice, without the copy of
/// `Arc::from(Vec)`.
pub fn parallel_concat_arc<T: Copy + Send + Sync>(parts: &[&[T]], max_workers: usize) -> Arc<[T]> {
    let total: usize = parts.iter().map(|part| part.len()).sum();
    let mut out = Arc::<[T]>::new_uninit_slice(total);
    let Some(slots) = Arc::get_mut(&mut out) else {
        // Not reached: nothing else holds the allocation yet.
        return parts.concat().into();
    };
    parallel_fill(slots, parts, max_workers);
    // SAFETY: `parallel_fill` returned, so it wrote every slot of the slice.
    unsafe { out.assume_init() }
}
