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
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

/// Cached hardware logical CPU count (at least 1).
pub static CPU_COUNT: OnceLock<usize> = OnceLock::new();

/// Lazily initialized global persistent worker pool.
pub static GLOBAL_POOL: OnceLock<WorkerPool> = OnceLock::new();

thread_local! {
    /// Set on pool helper threads so nested calls run inline and never deadlock.
    pub static IS_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Return the cached logical CPU count (`>= 1`), querying the OS at most once.
#[inline]
pub fn cpu_count() -> usize {
    *CPU_COUNT.get_or_init(|| thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

/// Type-erased scoped job descriptor executed by persistent pool threads.
pub struct PoolJob {
    pub invoke: unsafe fn(*const (), usize),
    pub data: *const (),
    pub active_helpers: usize,
    pub generation: u64,
}

// SAFETY: `PoolJob::data` points to a `Sync` closure on the caller's stack that
// remains alive until every helper thread increments `done_helpers` and signals
// completion before `parallel_workers` returns or unwinds.
unsafe impl Send for PoolJob {}

/// Mutable synchronization state shared between the caller and helper threads.
pub struct PoolState {
    pub job: PoolJob,
    pub done_helpers: usize,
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

/// Persistent worker pool reusing `cpu_count() - 1` sleeping OS threads.
pub struct WorkerPool {
    pub helper_count: usize,
    pub busy: AtomicBool,
    pub shared: Arc<PoolShared>,
    pub handles: Vec<JoinHandle<()>>,
}

/// RAII guard ensuring `WorkerPool::busy` is released on return or unwind.
pub struct BusyGuard<'a> {
    pub pool: &'a WorkerPool,
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.pool.busy.store(false, Ordering::Release);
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

/// Main loop executed by persistent helper thread `wid` (`1..=helper_count`).
pub fn helper_loop(wid: usize, shared: Arc<PoolShared>) {
    IS_POOL_WORKER.with(|flag| flag.set(true));
    let mut seen_gen = 0u64;
    loop {
        let (invoke, data) = {
            let mut st = match shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            while st.job.generation == seen_gen || wid > st.job.active_helpers {
                st = match shared.cvar_start[wid - 1].wait(st) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            seen_gen = st.job.generation;
            (st.job.invoke, st.job.data)
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `data` points to the caller's live `F: Sync` until we signal completion.
            unsafe { invoke(data, wid) };
        }));

        let mut st = match shared.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Err(payload) = res
            && st.panic_payload.is_none()
        {
            st.panic_payload = Some(payload);
        }
        st.done_helpers += 1;
        if st.done_helpers == st.job.active_helpers {
            shared.cvar_done.notify_one();
        }
    }
}

impl WorkerPool {
    /// Spawn `helper_count` persistent worker threads (`0` when single-core).
    pub fn new(helper_count: usize) -> Self {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                job: PoolJob {
                    invoke: noop_job,
                    data: core::ptr::null(),
                    active_helpers: 0,
                    generation: 0,
                },
                done_helpers: 0,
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
                .spawn(move || helper_loop(wid, s))
            {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let spawned = handles.len();
        Self {
            helper_count: spawned,
            busy: AtomicBool::new(false),
            shared,
            handles,
        }
    }
}

/// Access the lazily initialized global [`WorkerPool`].
#[inline]
pub fn global_pool() -> &'static WorkerPool {
    GLOBAL_POOL.get_or_init(|| WorkerPool::new(cpu_count().saturating_sub(1)))
}

/// Execute `body(wid)` across `wid in 0..workers`, running `wid = 0` on the caller
/// thread and `1..workers` on persistent helper threads.
///
/// Re-entrant or concurrent nested invocations fall back to running inline on the
/// caller thread without deadlocking.
pub fn parallel_workers<F: Fn(usize) + Sync>(workers: usize, body: F) {
    let workers = workers.min(cpu_count());
    if workers <= 1 {
        body(0);
        return;
    }
    if IS_POOL_WORKER.with(Cell::get) {
        for wid in 0..workers {
            body(wid);
        }
        return;
    }
    let pool = global_pool();
    let active_helpers = (workers - 1).min(pool.helper_count);
    if active_helpers == 0 {
        for wid in 0..workers {
            body(wid);
        }
        return;
    }
    if pool
        .busy
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        for wid in 0..workers {
            body(wid);
        }
        return;
    }
    let guard = BusyGuard { pool };
    let data = (&raw const body).cast::<()>();
    {
        let mut st = match pool.shared.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        st.job.invoke = invoke_job::<F>;
        st.job.data = data;
        st.job.active_helpers = active_helpers;
        st.job.generation = st.job.generation.wrapping_add(1);
        st.done_helpers = 0;
        st.panic_payload = None;
    }
    // Each waiter checks the generation under the state mutex, so even a
    // newly spawned helper that hasn't reached wait() cannot miss its job.
    for start in &pool.shared.cvar_start[..active_helpers] {
        start.notify_one();
    }

    let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        body(0);
        // Thread creation may have stopped early under an OS resource cap.
        // The work was already partitioned for all requested worker IDs.
        for wid in active_helpers + 1..workers {
            body(wid);
        }
    }));

    let worker_panic = {
        let mut st = match pool.shared.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while st.done_helpers < active_helpers {
            st = match pool.shared.cvar_done.wait(st) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
        st.job.invoke = noop_job;
        st.job.data = core::ptr::null();
        st.job.active_helpers = 0;
        st.panic_payload.take()
    };
    drop(guard);

    if let Err(payload) = caller_res {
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
