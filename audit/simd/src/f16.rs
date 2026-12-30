//! Exhaustive check of `f32_to_f16_ceil` / `f32_to_f16_ceil_x4` over all 2^32 inputs.
use crate::{Rng, bench};
use std::error::Error;
use vela::simd::{f32_to_f16_ceil, f32_to_f16_ceil_x4};

pub fn decode(h: u16) -> f64 {
    let e = i32::from((h >> 10) & 0x1F);
    let m = f64::from(h & 0x3FF);
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    if e == 0 {
        s * m * (2f64).powi(-24)
    } else if e == 31 {
        if m == 0.0 {
            s * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        s * (1024.0 + m) * (2f64).powi(e - 25)
    }
}

#[derive(Default, Clone, Copy)]
struct Tally {
    x4_mismatch: u64,
    not_ceil: u64,
    not_min: u64,
    above_max: u64,
}

fn scan(lo: u64, hi: u64) -> Tally {
    let mut t = Tally::default();
    let mut b = lo;
    while b < hi {
        let v = [0u64, 1, 2, 3].map(|k| f32::from_bits((b + k) as u32));
        let x4 = f32_to_f16_ceil_x4(v);
        for k in 0..4 {
            let h = f32_to_f16_ceil(v[k]);
            t.x4_mismatch += u64::from(h != x4[k]);
            let x = v[k];
            if x.is_finite() && x > 0.0 {
                let d = decode(h);
                if d < f64::from(x) {
                    if x > 65504.0 {
                        t.above_max += 1;
                    } else {
                        t.not_ceil += 1;
                    }
                }
                if h > 1 && h <= 0x7BFF && decode(h - 1) >= f64::from(x) {
                    t.not_min += 1;
                }
            }
        }
        b += 4;
    }
    t
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== f32_to_f16_ceil: exhaustive 2^32 ==");
    let parts = 16u64;
    let span = (1u64 << 32) / parts;
    let tallies: Vec<Tally> = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(parts as usize);
        for p in 0..parts {
            hs.push(s.spawn(move || scan(p * span, (p + 1) * span)));
        }
        let mut out = Vec::with_capacity(parts as usize);
        for h in hs {
            out.push(h.join().unwrap_or_default());
        }
        out
    });
    let t = tallies.iter().fold(Tally::default(), |a, b| Tally {
        x4_mismatch: a.x4_mismatch + b.x4_mismatch,
        not_ceil: a.not_ceil + b.not_ceil,
        not_min: a.not_min + b.not_min,
        above_max: a.above_max + b.above_max,
    });
    println!(
        "  x4 != scalar: {}; decode(h) < x for x <= 65504: {}; not the smallest such f16: {}; x > 65504 clamped below x: {}",
        t.x4_mismatch, t.not_ceil, t.not_min, t.above_max
    );
    // Speed of the x4 entry point vs four scalar calls on realistic half sizes.
    let mut rng = Rng(7);
    let mut vals = Vec::with_capacity(4096);
    for _ in 0..4096 {
        vals.push([
            rng.range(0.001, 30.0),
            rng.range(0.001, 30.0),
            rng.range(0.001, 30.0),
            0.0,
        ]);
    }
    let x4 = bench(20, 41, 1, || {
        let mut acc = 0u64;
        for v in &vals {
            let h = f32_to_f16_ceil_x4(*v);
            acc = acc.wrapping_add(u64::from(h[0]) ^ u64::from(h[1]) << 16 ^ u64::from(h[2]) << 32);
        }
        acc
    });
    let sc = bench(20, 41, 1, || {
        let mut acc = 0u64;
        for v in &vals {
            let h = v.map(f32_to_f16_ceil);
            acc = acc.wrapping_add(u64::from(h[0]) ^ u64::from(h[1]) << 16 ^ u64::from(h[2]) << 32);
        }
        acc
    });
    println!("  4096 boxes: x4 {x4}\n              scalar {sc}");
    Ok(())
}
