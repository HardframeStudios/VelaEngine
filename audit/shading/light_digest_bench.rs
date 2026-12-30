//! Cost of the per-frame FNV digest over the light buffer (gpu_upload.rs:265-270), verbatim loop.
//! rustc -C opt-level=3 -C target-cpu=native audit/shading/light_digest_bench.rs -o target/light_digest_bench && target/light_digest_bench
use std::hint::black_box;
use std::time::Instant;

fn digest(words: &[u64], count: u32) -> u64 {
    let mut d = 0xCBF2_9CE4_8422_2325_u64 ^ (count as u64);
    for &word in words {
        d = (d ^ word).wrapping_mul(0x0100_0000_01B3);
    }
    d
}

fn main() {
    for lights in [256usize, 1024, 4096] {
        let mut words = Vec::with_capacity(lights * 8);
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        words.extend((0..lights * 8).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }));
        for _ in 0..200 {
            black_box(digest(black_box(&words), lights as u32));
        }
        let mut samples = Vec::with_capacity(101);
        samples.extend((0..101).map(|_| {
            let t = Instant::now();
            for _ in 0..20 {
                black_box(digest(black_box(&words), lights as u32));
            }
            t.elapsed().as_secs_f64() * 1e6 / 20.0
        }));
        samples.sort_by(f64::total_cmp);
        println!(
            "lights {lights:5}: digest {:7.2} us median (p10 {:.2}, p90 {:.2}), {} bytes hashed",
            samples[50],
            samples[10],
            samples[90],
            lights * 64
        );
    }
}
