//! Vela CPU SIMD audit probes. Run: `cargo run --release -j 6 -- <probe>`
//! Probes: parity, conserv, f16, rcp, cull, thread, epos, splat, fma, ap, all.
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

mod bench_cull;
mod bench_epos;
mod conserv;
mod f16;
mod fma;
mod parity;
mod rcp;
mod splat_fix;
mod thresholds;
mod xcrate;

/// Deterministic xorshift64* generator: same inputs on every run and every level.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

/// Timing summary over `samples` single measurements (nanoseconds per call).
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub min: f64,
    pub p10: f64,
    pub med: f64,
    pub p90: f64,
}
impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "med {:>10.1} ns  p10 {:>10.1}  p90 {:>10.1}  min {:>10.1}",
            self.med, self.p10, self.p90, self.min
        )
    }
}

/// Time `f` `samples` times after `warm` warm-up calls. Each sample runs `reps`
/// calls and records the mean per call, so short kernels stay above timer noise.
pub fn bench<R>(warm: usize, samples: usize, reps: usize, mut f: impl FnMut() -> R) -> Stats {
    for _ in 0..warm {
        black_box(f());
    }
    let mut t = Vec::with_capacity(samples);
    for _ in 0..samples {
        let s = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        t.push(s.elapsed().as_nanos() as f64 / reps as f64);
    }
    t.sort_by(f64::total_cmp);
    let at = |q: f64| t[((t.len() - 1) as f64 * q).round() as usize];
    Stats {
        min: t[0],
        p10: at(0.1),
        med: at(0.5),
        p90: at(0.9),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let probe = std::env::args().nth(1).unwrap_or_else(|| "all".to_owned());
    println!(
        "vela simd level = {:?}; target avx2 = {}, fma = {}",
        vela::simd::level(),
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "fma")
    );
    let all = probe == "all";
    if all || probe == "parity" {
        parity::run()?;
    }
    if all || probe == "conserv" {
        conserv::run()?;
    }
    if all || probe == "f16" {
        f16::run()?;
    }
    if all || probe == "rcp" {
        rcp::run()?;
    }
    if all || probe == "cull" {
        bench_cull::run()?;
    }
    if all || probe == "thread" {
        bench_cull::run_thread()?;
    }
    if all || probe == "epos" {
        bench_epos::run()?;
    }
    if probe == "ap" {
        // Syscall trace target: `strace -c ./audit-simd ap`.
        let mut sum = 0usize;
        for _ in 0..100 {
            sum += std::thread::available_parallelism().map_or(1, |p| p.get());
        }
        println!("available_parallelism x100 = {sum}");
    }
    if all || probe == "threshold" {
        thresholds::run()?;
    }
    if all || probe == "xcrate" {
        xcrate::run()?;
    }
    if all || probe == "splat" {
        splat_fix::run()?;
    }
    if all || probe == "fma" {
        fma::run()?;
    }
    Ok(())
}
