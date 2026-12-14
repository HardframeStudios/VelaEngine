//! Proposed fix for the AVX2 per-call setup: build the plane splats with a plain loop
//! inside the `#[target_feature]` function instead of `planes.map(|p| ...)`, whose
//! out-of-line `try_map` instantiation has no AVX and calls `_mm256_set1_ps` 42 times.
use crate::Rng;
use crate::bench;
use crate::bench_cull::scene;
use crate::parity::frustum;
use glam::{Vec3, Vec4};
use std::error::Error;
use vela::simd::{self, Boxes, Lanes, Level};

/// Copy of `vela::simd::cull_boxes_slice_lanes` with the splat table built in a loop.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_boxes_slice_lanes_fixed<V: Lanes>(
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut [u64],
) -> usize {
    let n = boxes.len().min(bits.len().saturating_mul(64));
    let mut count = 0;
    let mut i = 0;
    // SAFETY: as in the engine kernel; every load reads `V::N` floats at `i`, `i + V::N <= n`.
    unsafe {
        let zero = V::splat(0.0);
        let mut p = [[zero; 7]; 6];
        for (dst, q) in p.iter_mut().zip(planes) {
            *dst = [
                V::splat(q.x),
                V::splat(q.y),
                V::splat(q.z),
                V::splat(q.w),
                V::splat(q.x.abs()),
                V::splat(q.y.abs()),
                V::splat(q.z.abs()),
            ];
        }
        while i + V::N <= n {
            let (cx, cy, cz) = (
                V::load(boxes.cx.as_ptr().add(i)),
                V::load(boxes.cy.as_ptr().add(i)),
                V::load(boxes.cz.as_ptr().add(i)),
            );
            let (hx, hy, hz) = (
                V::load(boxes.hx.as_ptr().add(i)),
                V::load(boxes.hy.as_ptr().add(i)),
                V::load(boxes.hz.as_ptr().add(i)),
            );
            let mut inside = V::all_true_mask();
            for q in &p {
                let d = q[0]
                    .mul(cx)
                    .add(q[1].mul(cy))
                    .add(q[2].mul(cz).add(q[3]))
                    .add(q[4].mul(hx).add(q[5].mul(hy)).add(q[6].mul(hz)));
                inside = V::and_mask(inside, d.ge_mask(zero));
            }
            let mask_bits = V::movemask(inside);
            bits[i / 64] |= u64::from(mask_bits) << (i % 64);
            count += mask_bits.count_ones() as usize;
            i += V::N;
        }
    }
    while i < n {
        let inside = simd::box_in_planes(planes, boxes.center(i), boxes.half(i));
        bits[i / 64] |= u64::from(inside) << (i % 64);
        count += usize::from(inside);
        i += 1;
    }
    count
}

/// Fixed AVX2 entry with the same contract as `vela::simd::cull_boxes_avx2`.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_avx2_fixed(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    let n = boxes.len();
    bits.clear();
    bits.resize(n.div_ceil(64), 0);
    // SAFETY: compiled for and reached only with AVX2.
    unsafe { cull_boxes_slice_lanes_fixed::<core::arch::x86_64::__m256>(planes, boxes, bits) }
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== AVX2 splat setup: engine kernel vs loop-built splats (proposed fix) ==");
    if !Level::Avx2.available() {
        println!("  AVX2 not available");
        return Ok(());
    }
    let mut rng = Rng(0x51A7);
    let planes = frustum(Vec3::new(0.0, 6.0, 0.0), Vec3::new(30.0, 2.0, 40.0));
    let mut a = Vec::with_capacity(1 << 12);
    let mut b = Vec::with_capacity(1 << 12);
    let mut mism = 0;
    for n in [0usize, 8, 64, 128, 512, 4_096, 56_518] {
        let soa = scene(&mut rng, n);
        let bx = soa.boxes();
        let reps = (1 << 16) / n.max(64);
        let eng = bench(500, 61, reps, || {
            simd::cull_boxes_with(Level::Avx2, &planes, bx, &mut a)
        });
        // SAFETY: AVX2 checked above.
        let fix = bench(500, 61, reps, || unsafe {
            cull_boxes_avx2_fixed(&planes, bx, &mut b)
        });
        let sse = bench(500, 61, reps, || {
            simd::cull_boxes_with(Level::Sse2, &planes, bx, &mut a)
        });
        let ca = simd::cull_boxes_with(Level::Avx2, &planes, bx, &mut a);
        // SAFETY: AVX2 checked above.
        let cb = unsafe { cull_boxes_avx2_fixed(&planes, bx, &mut b) };
        mism += usize::from(a != b || ca != Some(cb));
        println!(
            "  n {n:>6}: engine AVX2 {:>9.1} ns (p10 {:>9.1} p90 {:>9.1}) | fixed AVX2 {:>9.1} (p10 {:>9.1} p90 {:>9.1}) | SSE2 {:>9.1} | saved {:>6.1} ns",
            eng.med,
            eng.p10,
            eng.p90,
            fix.med,
            fix.p10,
            fix.p90,
            sse.med,
            eng.med - fix.med
        );
    }
    println!("  bit parity engine vs fixed: {mism} mismatching sizes");
    Ok(())
}
