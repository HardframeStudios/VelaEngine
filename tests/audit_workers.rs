//! Audit PoCs for the shared loader/frame pool.
//! cargo test --release -j 6 --features streaming-demo --test audit_workers -- --nocapture --test-threads 1
#![cfg(feature = "async-asset")]
use anyhow::{Context, Result};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use vela::workers::{WorkerPool, admit, global_pool, parallel_for};

/// W-1: the wake-up rotates blindly, so a task can sit behind a busy helper
/// while another helper sleeps.
#[test]
fn wakeup_hits_a_busy_helper() -> Result<()> {
    for helpers in [2usize, 4, 8] {
        let pool = WorkerPool::new(helpers);
        std::thread::sleep(Duration::from_millis(50));
        let (tx, rx) = mpsc::channel();
        assert!(pool.try_submit(|| std::thread::sleep(Duration::from_millis(400))));
        let mut worst = Duration::ZERO;
        for _ in 0..helpers {
            std::thread::sleep(Duration::from_millis(5));
            let sent = Instant::now();
            let tx = tx.clone();
            assert!(pool.try_submit(move || {
                let _ = tx.send(sent.elapsed());
            }));
            worst = worst.max(rx.recv_timeout(Duration::from_secs(2))?);
        }
        println!(
            "{helpers} helpers, one busy for 400 ms: worst start latency of an empty task {worst:?}"
        );
    }
    Ok(())
}

/// W-2: background loads may take every helper; frame jobs then run serially.
#[test]
fn loads_starve_frame_jobs() -> Result<()> {
    let pool = global_pool();
    let work = |i: usize| {
        let mut x = i as u64 | 1;
        for _ in 0..20_000 {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
        std::hint::black_box(x);
    };
    let threads = pool.helper_count + 1;
    let frame = || {
        let t = Instant::now();
        parallel_for(256, threads, work);
        t.elapsed().as_secs_f64() * 1e3
    };
    let mut times = [Vec::with_capacity(40), Vec::with_capacity(40)];
    for _ in 0..40 {
        times[0].push(frame());
        let stop = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicUsize::new(0));
        for _ in 0..pool.helper_count.min(WorkerPool::QUEUE_LIMIT) {
            let (stop, busy) = (stop.clone(), busy.clone());
            // Stands for a blocking read or a large decode.
            assert!(pool.try_submit(move || {
                busy.fetch_add(1, Ordering::Relaxed);
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }));
        }
        let t = Instant::now();
        while busy.load(Ordering::Relaxed) < pool.helper_count
            && t.elapsed() < Duration::from_millis(200)
        {
            std::thread::yield_now();
        }
        times[1].push(frame());
        stop.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(3));
        let _ = admit();
    }
    for (name, v) in ["idle pool", "loads on every helper"]
        .into_iter()
        .zip(&mut times)
    {
        v.sort_by(f64::total_cmp);
        println!(
            "{name}: p10 {:.2} p50 {:.2} p90 {:.2} ms",
            v[4], v[20], v[36]
        );
    }
    times[0].first().context("samples")?;
    Ok(())
}
