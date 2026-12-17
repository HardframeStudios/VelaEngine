//! Worker pool: stress, background starvation, leaked helpers, panics, admission.
use audit_core::{Res, Rng, quantiles, us};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use vela::workers::{
    self, WorkerPool, cpu_count, global_pool, parallel_for, parallel_map, parallel_workers,
};

fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").map_or(0, Iterator::count)
}

/// Nested, concurrent and panicking jobs from several threads; every wid must run exactly once.
fn stress(seconds: u64) {
    let stop = AtomicBool::new(false);
    let jobs = AtomicU64::new(0);
    let wrong = AtomicU64::new(0);
    let caught = AtomicU64::new(0);
    let beat = AtomicU64::new(0);
    std::thread::scope(|s| {
        for t in 0..6u64 {
            let (stop, jobs, wrong, caught, beat) = (&stop, &jobs, &wrong, &caught, &beat);
            s.spawn(move || {
                let mut r = Rng(t + 1);
                while !stop.load(Ordering::Relaxed) {
                    let n = 1 + r.below(cpu_count());
                    let seen: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    let spin = r.below(2000) as u64;
                    let nested = r.below(4) == 0;
                    let bomb = if r.below(50) == 0 {
                        r.below(n)
                    } else {
                        usize::MAX
                    };
                    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        parallel_workers(n, |wid| {
                            seen[wid].fetch_add(1, Ordering::Relaxed);
                            for _ in 0..spin {
                                std::hint::spin_loop();
                            }
                            if nested {
                                let inner = AtomicUsize::new(0);
                                parallel_for(17, 8, |_| {
                                    inner.fetch_add(1, Ordering::Relaxed);
                                });
                                if inner.into_inner() != 17 {
                                    wrong.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            if wid == bomb {
                                std::panic::resume_unwind(Box::new(7u8));
                            }
                        });
                    }));
                    let panicked = out.is_err();
                    caught.fetch_add(u64::from(panicked), Ordering::Relaxed);
                    if panicked != (bomb != usize::MAX)
                        || (!panicked && seen.iter().any(|c| c.load(Ordering::Relaxed) != 1))
                        || seen.iter().any(|c| c.load(Ordering::Relaxed) > 1)
                    {
                        wrong.fetch_add(1, Ordering::Relaxed);
                    }
                    if r.below(64) == 0 {
                        let v = parallel_map(300, 16, |i| i * 3);
                        if v.len() != 300 || v.iter().enumerate().any(|(i, &x)| x != i * 3) {
                            wrong.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    jobs.fetch_add(1, Ordering::Relaxed);
                    beat.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        #[cfg(feature = "async")]
        {
            let (stop, beat) = (&stop, &beat);
            s.spawn(move || {
                let mut r = Rng(1234);
                while !stop.load(Ordering::Relaxed) {
                    let spin = r.below(200) as u64;
                    global_pool()
                        .try_submit(move || std::thread::sleep(Duration::from_micros(spin)));
                    std::thread::sleep(Duration::from_micros(r.below(100) as u64));
                    beat.fetch_add(0, Ordering::Relaxed);
                }
            });
        }
        let start = Instant::now();
        let mut last = (0, Instant::now());
        while start.elapsed().as_secs() < seconds {
            std::thread::sleep(Duration::from_millis(200));
            let now = beat.load(Ordering::Relaxed);
            if now != last.0 {
                last = (now, Instant::now());
            }
            if last.1.elapsed().as_secs() > 20 {
                println!("HANG: no job finished for 20 s");
                std::process::exit(3);
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
    println!(
        "stress {seconds} s, 6 callers: {} jobs, {} injected panics caught, wrong {}",
        jobs.into_inner(),
        caught.into_inner(),
        wrong.into_inner()
    );
}

/// A task is bound to one helper: when that helper is busy, it waits while all others sleep.
#[cfg(feature = "async")]
fn starve() -> Res {
    let pool = global_pool();
    println!("-- background queue, {} helpers", pool.helper_count);
    let (tx, rx) = std::sync::mpsc::channel();
    let hold = Duration::from_millis(1500);
    // One slow read (a cold disk page, a large decode).
    if !pool.try_submit(move || std::thread::sleep(hold)) {
        return Err("submit".into());
    }
    std::thread::sleep(Duration::from_millis(20));
    let mut waits = Vec::with_capacity(2 * pool.helper_count);
    // Then one short task at a time, as a frame loop submits them.
    for i in 0..2 * pool.helper_count {
        let tx = tx.clone();
        let start = Instant::now();
        pool.try_submit(move || {
            let _ = tx.send(());
        });
        rx.recv()?;
        waits.push((us(start), i));
    }
    let slowest = waits
        .iter()
        .copied()
        .fold((0., 0), |a, b| if b.0 > a.0 { b } else { a });
    let mut all: Vec<f64> = waits.iter().map(|w| w.0).collect();
    let [_, median, _] = quantiles(&mut all);
    println!(
        "{} short tasks: median latency {median:.0} us; task {} waited {:.0} ms with {} helpers asleep",
        waits.len(),
        slowest.1,
        slowest.0 / 1000.,
        pool.helper_count - 1
    );
    Ok(())
}
#[cfg(not(feature = "async"))]
fn starve() -> Res {
    println!("build with --features async");
    Ok(())
}

fn leak() {
    let before = threads();
    for _ in 0..20 {
        drop(WorkerPool::new(4));
    }
    std::thread::sleep(Duration::from_millis(300));
    println!(
        "-- 20 x drop(WorkerPool::new(4)): threads {before} -> {} (handles detached, helpers wait forever)",
        threads()
    );
}

/// `admit` state is process-global: a small job that never gets help is told to keep trying
/// because any other job resets the back-off, and the reverse.
fn admission() {
    println!("-- admission back-off shared by unrelated jobs");
    for other in [false, true] {
        workers::note_helpers(true);
        let mut tries = 0;
        for _frame in 0..1000 {
            if workers::admit() {
                tries += 1;
                // Job A: the caller finishes before any helper arrives.
                workers::note_helpers(false);
            }
            if other {
                // Job B of the same frame: long enough that helpers always join.
                workers::note_helpers(true);
            }
        }
        println!(
            "1000 frames, job A never helped, long job B {}: A tried the pool {tries} times",
            if other { "in the same frame" } else { "absent" }
        );
    }
    // The real calls, not the bookkeeping.
    let spin = |n: u64| {
        for _ in 0..n {
            std::hint::spin_loop();
        }
    };
    for other in [false, true] {
        workers::note_helpers(true);
        let (mut tries, mut cost) = (0, Vec::with_capacity(2000));
        for _ in 0..2000 {
            let t = Instant::now();
            if workers::admit() {
                tries += 1;
                parallel_workers(8, |_| spin(1));
            } else {
                for _ in 0..8 {
                    spin(1);
                }
            }
            cost.push(us(t));
            if other {
                parallel_workers(8, |_| spin(20_000));
            }
        }
        let [a, b, c] = quantiles(&mut cost);
        println!(
            "real pool, tiny job (8 x ~40 ns), long job {}: pool tried {tries}/2000, tiny job p10 {a:.2} median {b:.2} p90 {c:.2} us",
            if other { "present" } else { "absent" }
        );
    }
}

struct Evil;
impl Drop for Evil {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            std::panic::resume_unwind(Box::new(1u8));
        }
    }
}
/// Two helpers panic; the second payload is dropped inside `helper_loop`.
fn evil() {
    println!("-- two workers panic with a payload whose Drop panics");
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    std::thread::spawn(move || {
        let _ = std::panic::catch_unwind(|| {
            parallel_workers(8, |wid| {
                std::thread::sleep(Duration::from_millis(30));
                if wid > 0 {
                    std::panic::resume_unwind(Box::new(Evil));
                }
            });
        })
        .map_err(std::mem::forget);
        flag.store(true, Ordering::Release);
    });
    std::thread::sleep(Duration::from_secs(3));
    println!(
        "caller returned after 3 s: {}",
        done.load(Ordering::Acquire)
    );
}

fn main() -> Res {
    println!("load {}", audit_core::load());
    let seconds = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    match std::env::args().nth(1).as_deref() {
        Some("stress") => stress(seconds),
        Some("starve") => starve()?,
        Some("leak") => leak(),
        Some("admit") => admission(),
        Some("evil") => evil(),
        _ => println!("stress <s> | starve | leak | admit | evil"),
    }
    Ok(())
}
