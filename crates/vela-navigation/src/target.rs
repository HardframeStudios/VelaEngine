//! Select a pursuit target in XZ. Equal distances prefer the first candidate.
use glam::Vec2;

pub fn scalar(origin: Vec2, targets: &[[f32; 2]]) -> Option<usize> {
    let mut best = f32::INFINITY;
    let mut index = None;
    for (i, &p) in targets.iter().enumerate() {
        let d = origin.distance_squared(Vec2::from_array(p));
        if d < best {
            best = d;
            index = Some(i);
        }
    }
    finish(origin, targets, best, index)
}

/// Re-rank only when no finite squared distance survived, or the best
/// distance underflowed. Widen before subtracting opposite extreme positions.
#[inline]
pub fn finish(
    origin: Vec2,
    targets: &[[f32; 2]],
    best: f32,
    index: Option<usize>,
) -> Option<usize> {
    if best.is_normal() || index.is_some_and(|i| targets.get(i) == Some(&origin.to_array())) {
        return index;
    }
    nearest_wide(origin, targets)
}

#[cold]
pub fn nearest_wide(origin: Vec2, targets: &[[f32; 2]]) -> Option<usize> {
    let mut best = f64::INFINITY;
    let mut index = None;
    for (i, &[x, y]) in targets.iter().enumerate() {
        let dx = f64::from(origin.x) - f64::from(x);
        let dy = f64::from(origin.y) - f64::from(y);
        let d = dx * dx + dy * dy;
        if d < best {
            best = d;
            index = Some(i);
        }
    }
    index
}

/// Reject entire packets without branching per agent. Recheck winners in
/// source order for exact tie handling; NaNs never pass the strict comparison.
pub fn nearest(origin: Vec2, targets: &[[f32; 2]]) -> Option<usize> {
    if targets.is_empty() {
        return None;
    }
    // Short lists (e.g. swarm sight packets) don't amortize dispatch.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if targets.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime detection established AVX2 support.
        return unsafe { nearest_avx2(origin, targets) };
    }
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    ))]
    {
        let (packets, tail) = targets.as_chunks::<4>();
        let mut best = f32::INFINITY;
        let mut index = None;
        for (packet, points) in packets.iter().enumerate() {
            let ptr = points.as_flattened().as_ptr();
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON enabled at compile time. Each packet owns exactly
            // eight initialized, contiguous f32s. vld2q accepts unaligned data.
            let improve = unsafe {
                use std::arch::aarch64::*;
                let p = vld2q_f32(ptr);
                let x = vsubq_f32(p.0, vdupq_n_f32(origin.x));
                let y = vsubq_f32(p.1, vdupq_n_f32(origin.y));
                vminnmvq_f32(vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y))) < best
            };
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE2 enabled; the two unaligned loads partition the
            // packet's eight initialized f32s into disjoint four-lane halves.
            let improve = unsafe {
                use std::arch::x86_64::*;
                let a = _mm_loadu_ps(ptr);
                let b = _mm_loadu_ps(ptr.add(4));
                let x = _mm_sub_ps(_mm_shuffle_ps::<0x88>(a, b), _mm_set1_ps(origin.x));
                let y = _mm_sub_ps(_mm_shuffle_ps::<0xdd>(a, b), _mm_set1_ps(origin.y));
                let d = _mm_add_ps(_mm_mul_ps(x, x), _mm_mul_ps(y, y));
                _mm_movemask_ps(_mm_cmplt_ps(d, _mm_set1_ps(best))) != 0
            };
            if improve {
                for (lane, &p) in points.iter().enumerate() {
                    let d = origin.distance_squared(Vec2::from_array(p));
                    if d < best {
                        best = d;
                        index = Some(packet * 4 + lane);
                    }
                }
            }
        }
        for (lane, &p) in tail.iter().enumerate() {
            let d = origin.distance_squared(Vec2::from_array(p));
            if d < best {
                best = d;
                index = Some(packets.len() * 4 + lane);
            }
        }
        finish(origin, targets, best, index)
    }
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        scalar(origin, targets)
    }
}

/// Eight points per register, with source-order comparison for equal distances.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub fn nearest_avx2(origin: Vec2, targets: &[[f32; 2]]) -> Option<usize> {
    use std::arch::x86_64::*;
    let (packets, tail) = targets.as_chunks::<8>();
    let mut best = f32::INFINITY;
    let mut index = None;
    let (ox, oy) = (_mm256_set1_ps(origin.x), _mm256_set1_ps(origin.y));
    for (packet, points) in packets.iter().enumerate() {
        let ptr = points.as_flattened().as_ptr();
        // SAFETY: eight points contain exactly two unaligned registers of f32s.
        let (lo, hi) = unsafe { (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8))) };
        let x = _mm256_sub_ps(_mm256_shuffle_ps::<0x88>(lo, hi), ox);
        let y = _mm256_sub_ps(_mm256_shuffle_ps::<0xdd>(lo, hi), oy);
        let d = _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y));
        let wins = _mm256_cmp_ps::<_CMP_LT_OQ>(d, _mm256_set1_ps(best));
        if _mm256_movemask_ps(wins) != 0 {
            // Each shuffle operates within two independent 128-bit halves.
            // SAFETY: one register is eight initialized f32s.
            let values: [f32; 8] = unsafe { std::mem::transmute(d) };
            for (i, lane) in [0, 1, 4, 5, 2, 3, 6, 7].into_iter().enumerate() {
                if values[lane] < best {
                    best = values[lane];
                    index = Some(packet * 8 + i);
                }
            }
        }
    }
    for (lane, &p) in tail.iter().enumerate() {
        let d = origin.distance_squared(Vec2::from_array(p));
        if d < best {
            best = d;
            index = Some(packets.len() * 8 + lane);
        }
    }
    finish(origin, targets, best, index)
}
