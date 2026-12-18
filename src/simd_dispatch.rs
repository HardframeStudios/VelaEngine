//! Runtime SIMD dispatchers, AVX2 `#[target_feature]` wrappers, and persistent-pool
//! parallel culling entry points for [`crate::simd`].

use crate::simd::{
    Boxes, BoxesMut, CULL_BOXES_PER_WORKER, Level, PARALLEL_CULL_BOXES, Slabs4, cull_boxes_lanes,
    cull_boxes_slabs_lanes, cull_boxes_slabs_slice_lanes, cull_boxes_slice_lanes,
    cull_spheres_lanes, level, transform_boxes_lanes,
};
use glam::{Affine3A, Vec4};
use std::sync::atomic::{AtomicUsize, Ordering};

/// [`cull_boxes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_avx2(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_lanes::<core::arch::x86_64::__m256>(planes, boxes, bits) }
}

/// [`cull_boxes_slabs`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slabs_avx2(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [Vec<u64>; 4]) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slabs_lanes::<core::arch::x86_64::__m256>(slabs, boxes, bits) }
}

/// [`transform_boxes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn transform_boxes_avx2(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { transform_boxes_lanes::<core::arch::x86_64::__m256>(world, src, dst) }
}

/// [`cull_spheres`] on eight spheres per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_spheres_avx2(
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_spheres_lanes::<core::arch::x86_64::__m256>(planes, spheres, bits) }
}

/// Run [`cull_boxes`] at one specific level. `None` when this CPU lacks it.
pub fn cull_boxes_with(
    level: Level,
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut Vec<u64>,
) -> Option<usize> {
    if !level.available() {
        return None;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => Some(unsafe { cull_boxes_lanes::<f32>(planes, boxes, bits) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => {
            Some(unsafe { cull_boxes_lanes::<core::arch::x86_64::__m128>(planes, boxes, bits) })
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => Some(unsafe { cull_boxes_avx2(planes, boxes, bits) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => Some(unsafe {
            cull_boxes_lanes::<core::arch::aarch64::float32x4_t>(planes, boxes, bits)
        }),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_boxes_lanes::<core::arch::wasm32::v128>(planes, boxes, bits) })
        }
        _ => None,
    }
}

/// Run [`cull_spheres`] at one specific level. `None` when this CPU lacks it.
pub fn cull_spheres_with(
    level: Level,
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> Option<usize> {
    if !level.available() {
        return None;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => Some(unsafe { cull_spheres_lanes::<f32>(planes, spheres, bits) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => {
            Some(unsafe { cull_spheres_lanes::<core::arch::x86_64::__m128>(planes, spheres, bits) })
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => Some(unsafe { cull_spheres_avx2(planes, spheres, bits) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => Some(unsafe {
            cull_spheres_lanes::<core::arch::aarch64::float32x4_t>(planes, spheres, bits)
        }),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_spheres_lanes::<core::arch::wasm32::v128>(planes, spheres, bits) })
        }
        _ => None,
    }
}

/// Run [`cull_boxes_slabs`] at one specific level. `false` when this CPU lacks it.
pub fn cull_boxes_slabs_with(
    level: Level,
    slabs: &Slabs4,
    boxes: Boxes<'_>,
    bits: &mut [Vec<u64>; 4],
) -> bool {
    if !level.available() {
        return false;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => unsafe { cull_boxes_slabs_lanes::<f32>(slabs, boxes, bits) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => unsafe {
            cull_boxes_slabs_lanes::<core::arch::x86_64::__m128>(slabs, boxes, bits)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => unsafe { cull_boxes_slabs_avx2(slabs, boxes, bits) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => unsafe {
            cull_boxes_slabs_lanes::<core::arch::aarch64::float32x4_t>(slabs, boxes, bits)
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            cull_boxes_slabs_lanes::<core::arch::wasm32::v128>(slabs, boxes, bits)
        },
        _ => return false,
    }
    true
}

/// Run [`transform_boxes`] at one specific level. `false` when this CPU lacks it.
pub fn transform_boxes_with(
    level: Level,
    world: &Affine3A,
    src: Boxes<'_>,
    dst: BoxesMut<'_>,
) -> bool {
    if !level.available() {
        return false;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => unsafe { transform_boxes_lanes::<f32>(world, src, dst) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => unsafe {
            transform_boxes_lanes::<core::arch::x86_64::__m128>(world, src, dst)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => unsafe { transform_boxes_avx2(world, src, dst) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => unsafe {
            transform_boxes_lanes::<core::arch::aarch64::float32x4_t>(world, src, dst)
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            transform_boxes_lanes::<core::arch::wasm32::v128>(world, src, dst)
        },
        _ => return false,
    }
    true
}

/// Transform object-space boxes into world-space boxes with the fastest instruction set.
///
/// Six streams in and six out leave this kernel waiting on memory, and a 256-bit load or
/// store of a 16-byte-aligned allocation crosses a cache line every other time: at 96k
/// boxes on an i9-14900K the eight-lane path took 81 to 90 µs and four lanes 77 µs. So
/// AVX2 machines run the SSE2 lanes here. Every level returns the same bits.
pub fn transform_boxes(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    let level = match level() {
        Level::Avx2 => Level::Sse2,
        other => other,
    };
    transform_boxes_with(level, world, src, dst);
}

/// [`cull_boxes_slice_lanes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slice_avx2(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut [u64]) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slice_lanes::<core::arch::x86_64::__m256>(planes, boxes, bits) }
}

/// [`cull_boxes_slabs_slice_lanes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`crate::simd::avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slabs_slice_avx2(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [&mut [u64]; 4]) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slabs_slice_lanes::<core::arch::x86_64::__m256>(slabs, boxes, bits) }
}

/// Run [`cull_boxes_slice_lanes`] at one specific level into a pre-zeroed slice.
pub fn cull_boxes_slice_with(
    level: Level,
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut [u64],
) -> Option<usize> {
    if !level.available() {
        return None;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => Some(unsafe { cull_boxes_slice_lanes::<f32>(planes, boxes, bits) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => Some(unsafe {
            cull_boxes_slice_lanes::<core::arch::x86_64::__m128>(planes, boxes, bits)
        }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => Some(unsafe { cull_boxes_slice_avx2(planes, boxes, bits) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => Some(unsafe {
            cull_boxes_slice_lanes::<core::arch::aarch64::float32x4_t>(planes, boxes, bits)
        }),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_boxes_slice_lanes::<core::arch::wasm32::v128>(planes, boxes, bits) })
        }
        _ => None,
    }
}

/// Run [`cull_boxes_slabs_slice_lanes`] at one specific level into four pre-zeroed slices.
pub fn cull_boxes_slabs_slice_with(
    level: Level,
    slabs: &Slabs4,
    boxes: Boxes<'_>,
    bits: &mut [&mut [u64]; 4],
) -> bool {
    if !level.available() {
        return false;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => unsafe { cull_boxes_slabs_slice_lanes::<f32>(slabs, boxes, bits) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::x86_64::__m128>(slabs, boxes, bits)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => unsafe { cull_boxes_slabs_slice_avx2(slabs, boxes, bits) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::aarch64::float32x4_t>(slabs, boxes, bits)
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::wasm32::v128>(slabs, boxes, bits)
        },
        _ => return false,
    }
    true
}

/// Disjoint slice pointer wrapper for parallel bitmask writing across persistent workers.
pub struct BitsPtr {
    pub ptr: *mut u64,
    pub len: usize,
}

// SAFETY: Each worker `wid` writes exclusively to its disjoint `[w0..w1)` range of `u64` words.
unsafe impl Sync for BitsPtr {}

impl BitsPtr {
    /// Run `cull_boxes_slice_with` over disjoint word range `[w0..w1)` directly.
    ///
    /// # Safety
    /// Caller must ensure `w0 <= w1 <= self.len` and no other thread accesses `[w0..w1)`.
    #[inline]
    pub unsafe fn cull_chunk(
        &self,
        lvl: Level,
        planes: &[Vec4; 6],
        sub: Boxes<'_>,
        w0: usize,
        w1: usize,
    ) -> usize {
        // SAFETY: Upheld by caller.
        let dst = unsafe { core::slice::from_raw_parts_mut(self.ptr.add(w0), w1 - w0) };
        cull_boxes_slice_with(lvl, planes, sub, dst).unwrap_or(0)
    }

    /// Run `cull_boxes_slabs_slice_with` over disjoint word range `[w0..w1)` on four buffers.
    ///
    /// # Safety
    /// Caller must ensure `w0 <= w1 <= ptrs[k].len` and no other thread accesses `[w0..w1)`.
    #[inline]
    pub unsafe fn cull_slabs_chunk(
        ptrs: &[Self; 4],
        lvl: Level,
        slabs: &Slabs4,
        sub: Boxes<'_>,
        w0: usize,
        w1: usize,
    ) {
        // SAFETY: Upheld by caller.
        let mut dst = unsafe {
            [
                core::slice::from_raw_parts_mut(ptrs[0].ptr.add(w0), w1 - w0),
                core::slice::from_raw_parts_mut(ptrs[1].ptr.add(w0), w1 - w0),
                core::slice::from_raw_parts_mut(ptrs[2].ptr.add(w0), w1 - w0),
                core::slice::from_raw_parts_mut(ptrs[3].ptr.add(w0), w1 - w0),
            ]
        };
        cull_boxes_slabs_slice_with(lvl, slabs, sub, &mut dst);
    }
}

/// Workers for a cull of `n` boxes: one per [`CULL_BOXES_PER_WORKER`], at most eight,
/// and one when [`crate::workers::admit`] has seen the pool arrive too late.
#[inline]
pub fn cull_workers(n: usize) -> usize {
    let workers = crate::workers::cpu_count()
        .min(8)
        .min(n / CULL_BOXES_PER_WORKER);
    if workers > 1 && crate::workers::admit() {
        workers
    } else {
        1
    }
}

/// Frustum-cull boxes with the widest instruction set of this CPU, splitting across
/// persistent workers on 512-box (8 `u64`-word) boundaries from [`PARALLEL_CULL_BOXES`] boxes.
pub fn cull_boxes(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    let n = boxes.len();
    let lvl = level();
    if n >= PARALLEL_CULL_BOXES {
        let workers = cull_workers(n);
        if workers > 1 {
            let words = n.div_ceil(64);
            bits.clear();
            bits.resize(words, 0);
            let chunk_words = words.div_ceil(workers).div_ceil(8) * 8;
            let active = words.div_ceil(chunk_words).min(workers);
            let dst_ptr = BitsPtr {
                ptr: bits.as_mut_ptr(),
                len: words,
            };
            let total = AtomicUsize::new(0);
            crate::workers::parallel_workers(active, |wid| {
                let w0 = wid * chunk_words;
                let w1 = (w0 + chunk_words).min(dst_ptr.len);
                if w0 >= w1 {
                    return;
                }
                let start = w0 * 64;
                let end = (w1 * 64).min(n);
                let sub = boxes.slice(start..end);
                // SAFETY: `w0..w1` ranges are pairwise disjoint across `wid in 0..active`
                // and lie within `0..dst_ptr.len`.
                let c = unsafe { dst_ptr.cull_chunk(lvl, planes, sub, w0, w1) };
                total.fetch_add(c, Ordering::Relaxed);
            });
            return total.load(Ordering::Relaxed);
        }
    }
    cull_boxes_with(lvl, planes, boxes, bits).unwrap_or(0)
}

/// Frustum-cull bounding spheres against six normalized inward-facing planes with
/// the widest instruction set of this CPU. Returns the number of set bits.
pub fn cull_spheres(
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> usize {
    cull_spheres_with(level(), planes, spheres, bits).unwrap_or(0)
}

/// Test boxes against up to four slab boxes at once with the widest instruction
/// set of this CPU, splitting across persistent workers from [`PARALLEL_CULL_BOXES`] boxes.
pub fn cull_boxes_slabs(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [Vec<u64>; 4]) {
    let n = boxes.len();
    let lvl = level();
    if n >= PARALLEL_CULL_BOXES {
        let workers = cull_workers(n);
        if workers > 1 {
            let words = n.div_ceil(64);
            for b in bits.iter_mut() {
                b.clear();
                b.resize(words, 0);
            }
            let chunk_words = words.div_ceil(workers).div_ceil(8) * 8;
            let active = words.div_ceil(chunk_words).min(workers);
            let ptrs = [
                BitsPtr {
                    ptr: bits[0].as_mut_ptr(),
                    len: words,
                },
                BitsPtr {
                    ptr: bits[1].as_mut_ptr(),
                    len: words,
                },
                BitsPtr {
                    ptr: bits[2].as_mut_ptr(),
                    len: words,
                },
                BitsPtr {
                    ptr: bits[3].as_mut_ptr(),
                    len: words,
                },
            ];
            crate::workers::parallel_workers(active, |wid| {
                let w0 = wid * chunk_words;
                let w1 = (w0 + chunk_words).min(words);
                if w0 >= w1 {
                    return;
                }
                let start = w0 * 64;
                let end = (w1 * 64).min(n);
                let sub = boxes.slice(start..end);
                // SAFETY: `w0..w1` ranges are pairwise disjoint across `wid in 0..active`
                // for all four distinct bitmask buffers.
                unsafe { BitsPtr::cull_slabs_chunk(&ptrs, lvl, slabs, sub, w0, w1) };
            });
            return;
        }
    }
    cull_boxes_slabs_with(lvl, slabs, boxes, bits);
}

/// Visit the indices of the set bits in ascending order.
#[inline]
pub fn for_each_bit(bits: &[u64], mut visit: impl FnMut(usize)) {
    for (w, &word) in bits.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            visit(w * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}
