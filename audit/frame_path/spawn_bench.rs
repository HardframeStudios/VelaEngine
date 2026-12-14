//! Audit PoC: cost of one `thread::scope` that spawns k−1 workers doing no work.
//! `rustc -O --edition 2024 audit/frame_path/spawn_bench.rs -o /tmp/spawn_bench && /tmp/spawn_bench`
use std::hint::black_box;
use std::thread;
use std::time::Instant;

fn main() {
    for k in [2usize, 8, 32] {
        let mut samples: Vec<f64> = Vec::with_capacity(400);
        for i in 0..440 {
            let t = Instant::now();
            thread::scope(|s| {
                for w in 1..k {
                    s.spawn(move || black_box(w));
                }
                black_box(0usize);
            });
            if i >= 40 {
                samples.push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        samples.sort_by(f64::total_cmp);
        let q = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
        println!(
            "workers={k:>2} (spawned {:>2}): median {:7.1} us  p10 {:7.1}  p90 {:7.1}",
            k - 1,
            q(0.5),
            q(0.1),
            q(0.9)
        );
    }
}
