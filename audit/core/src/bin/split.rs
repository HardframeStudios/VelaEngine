//! Break-even of the pool split of `cull_boxes`, hot and after the helpers went back to sleep.
use audit_core::{Res, Rng, quantiles, us};
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};
use vela::{
    prelude::*,
    simd::{self, Boxes},
    workers::{cpu_count, parallel_workers},
};

fn main() -> Res {
    println!("load {}", audit_core::load());
    let mut r = Rng(1);
    let planes = [
        Vec4::new(1., 0., 0., 20.),
        Vec4::new(-1., 0., 0., 20.),
        Vec4::new(0., 1., 0., 20.),
        Vec4::new(0., -1., 0., 20.),
        Vec4::new(0., 0., 1., 20.),
        Vec4::new(0., 0., -1., 20.),
    ];
    let lvl = simd::level();
    for idle_us in [0u64, 2000] {
        for n in [8_192usize, 16_384, 32_768, 65_536, 131_072] {
            let s: Vec<Vec<f32>> = (0..6)
                .map(|k| {
                    (0..n)
                        .map(|_| if k < 3 { r.range(-50., 50.) } else { r.unit() })
                        .collect()
                })
                .collect();
            let b = Boxes {
                cx: &s[0],
                cy: &s[1],
                cz: &s[2],
                hx: &s[3],
                hy: &s[4],
                hz: &s[5],
            };
            let workers = cpu_count().min(8);
            let words = n.div_ceil(64).div_ceil(workers).div_ceil(8) * 8;
            let mut x = vec![0u64; n.div_ceil(64)];
            let mut y = Vec::with_capacity(n.div_ceil(64));
            let (mut split, mut one) = (Vec::with_capacity(201), Vec::with_capacity(201));
            for _ in 0..201 {
                std::thread::sleep(Duration::from_micros(idle_us));
                let t = Instant::now();
                x.fill(0);
                let parts: Vec<Mutex<&mut [u64]>> = x.chunks_mut(words).map(Mutex::new).collect();
                parallel_workers(parts.len(), |w| {
                    let from = w * words * 64;
                    let to = (from + words * 64).min(n);
                    let mut out = parts[w]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    simd::cull_boxes_slice_with(lvl, &planes, b.slice(from..to), &mut out);
                });
                drop(parts);
                split.push(us(t));
                std::thread::sleep(Duration::from_micros(idle_us));
                let t = Instant::now();
                simd::cull_boxes_with(lvl, &planes, b, &mut y);
                one.push(us(t));
            }
            let (p, o) = (quantiles(&mut split), quantiles(&mut one));
            println!(
                "idle {idle_us:>4} us before the call, n {n:>7}: split over {workers} {:.1} us ({:.1}-{:.1}) | one thread {:.1} ({:.1}-{:.1}) | {:.2}x | same bits {}",
                p[1],
                p[0],
                p[2],
                o[1],
                o[0],
                o[2],
                o[1] / p[1],
                x == y
            );
        }
    }
    println!("load {}", audit_core::load());
    Ok(())
}
