//! Division-free and SIMD-accelerated mathematical kernels for virtual geometry:
//! - Hardware Newton-Raphson reciprocals (`NEON`, `SSE2`, `AVX2`, scalar fallback)
//! - Zero-inverse local-space frustum plane and cascade slab transforms
//! - SIMD EPOS-14 + `sqrt`-free Ritter bounding spheres & monotone sphere union
//! - Division-free / `sqrt`-free local-space normal cones on S^2
//! - Division-free / `sqrt`-free perspective LOD cut predicate
//! - Branchless `snorm16x2` octahedral unit normal encoding & decoding

use crate::simd::Slabs4;
use glam::{Affine3A, Vec3, Vec3A, Vec4};

/// Fast IEEE reciprocal `1.0 / d` (exact to 0.5 ULP and well-defined on `0.0`/`±inf`/subnormals).
#[inline]
pub fn rcp_nr_f32(d: f32) -> f32 {
    1.0 / d
}

/// Batched 4-wide IEEE hardware division `1.0 / d[i]`.
#[inline]
pub fn rcp_nr_x4(d: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `d` and `out` hold 4 contiguous floats.
        unsafe {
            use core::arch::aarch64::{vdivq_f32, vdupq_n_f32, vld1q_f32, vst1q_f32};
            let v = vld1q_f32(d.as_ptr());
            let r = vdivq_f32(vdupq_n_f32(1.0), v);
            let mut out = [0.0_f32; 4];
            vst1q_f32(out.as_mut_ptr(), r);
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `d` and `out` hold 4 contiguous floats.
        unsafe {
            use core::arch::x86_64::{_mm_div_ps, _mm_loadu_ps, _mm_set1_ps, _mm_storeu_ps};
            let v = _mm_loadu_ps(d.as_ptr());
            let r = _mm_div_ps(_mm_set1_ps(1.0), v);
            let mut out = [0.0_f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), r);
            out
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; `d` and `out` hold 4 contiguous floats.
        unsafe {
            use core::arch::wasm32::{f32x4_div, f32x4_splat, v128_load, v128_store};
            let v = v128_load(d.as_ptr().cast());
            let r = f32x4_div(f32x4_splat(1.0), v);
            let mut out = [0.0_f32; 4];
            v128_store(out.as_mut_ptr().cast(), r);
            out
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        [1.0 / d[0], 1.0 / d[1], 1.0 / d[2], 1.0 / d[3]]
    }
}

/// Transform six world-space inward planes into an instance's local space using the
/// exact transpose identity `n_L = M^T n_W`, `d_L = t . n_W + d_W` (zero matrix inversion).
#[inline]
pub fn transform_planes_to_local(planes: &[Vec4; 6], world: &Affine3A) -> [Vec4; 6] {
    let m = world.matrix3;
    let t = world.translation;
    planes.map(|p| {
        let n = Vec3A::from(p.truncate());
        Vec4::new(
            m.x_axis.dot(n),
            m.y_axis.dot(n),
            m.z_axis.dot(n),
            t.dot(n) + p.w,
        )
    })
}

/// Transform up to four world-space orthographic slab boxes into an instance's local
/// space using the exact transpose identity (zero matrix inversion).
#[inline]
pub fn transform_slabs_to_local(slabs: &Slabs4, world: &Affine3A) -> Slabs4 {
    let m = world.matrix3;
    let t = world.translation;
    let mut out = *slabs;
    for a in 0..3 {
        let r = Vec3A::from(slabs.rows[a]);
        let local_r = Vec3::new(m.x_axis.dot(r), m.y_axis.dot(r), m.z_axis.dot(r));
        out.rows[a] = local_r;
        out.abs[a] = local_r.abs();
        let shift = r.dot(t);
        for k in 0..4 {
            out.min[a][k] = slabs.min[a][k] - shift;
            out.max[a][k] = slabs.max[a][k] - shift;
        }
    }
    out
}

/// Set the first `count` bits of `mask` to `1` in `O(count / 64)` word stores and return `count`.
#[inline]
pub fn fill_all_visible(mask: &mut Vec<u64>, count: usize) -> usize {
    let words = count.div_ceil(64);
    mask.clear();
    mask.resize(words, u64::MAX);
    let rem = count & 63;
    if rem != 0
        && let Some(last) = mask.last_mut()
    {
        *last = (1u64 << rem) - 1;
    }
    count
}

/// Conservative bounding sphere `(center, radius)` packed into 16 bytes for GPU upload.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct BoundingSphere {
    pub center: [f32; 3],
    pub radius: f32,
}

impl BoundingSphere {
    #[inline]
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self {
            center: center.to_array(),
            radius,
        }
    }
    #[inline]
    pub fn center_vec(self) -> Vec3 {
        Vec3::from(self.center)
    }
    #[inline]
    pub fn to_array(self) -> [f32; 4] {
        [self.center[0], self.center[1], self.center[2], self.radius]
    }
}

/// Track all seven projections of each point in parallel. Visiting points in
/// input order preserves the first index on ties without a horizontal reduction.
///
/// # Panics
/// For more than `u32::MAX` points, use [`epos14_extremals`] instead.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn epos14_extremals_avx2(points: &[[f32; 3]]) -> [usize; 14] {
    use core::arch::x86_64::*;
    assert!(
        u32::try_from(points.len()).is_ok(),
        "EPOS indices must fit in u32"
    );
    let mut lo = _mm256_set1_ps(f32::INFINITY);
    let mut hi = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut min_idx = _mm256_setzero_ps();
    let mut max_idx = _mm256_setzero_ps();
    for (i, &[x, y, z]) in points.iter().enumerate() {
        let sum = x + y;
        let diff = x - y;
        let p = _mm256_setr_ps(x, y, z, 0., sum + z, sum - z, diff + z, z - diff);
        let index = _mm256_castsi256_ps(_mm256_set1_epi32(i as i32));
        min_idx = _mm256_blendv_ps(min_idx, index, _mm256_cmp_ps::<_CMP_LT_OQ>(p, lo));
        max_idx = _mm256_blendv_ps(max_idx, index, _mm256_cmp_ps::<_CMP_GT_OQ>(p, hi));
        // MINPS/MAXPS select their second operand on NaNs and ties.
        lo = _mm256_min_ps(p, lo);
        hi = _mm256_max_ps(p, hi);
    }
    let mut mins = [0u32; 8];
    let mut maxs = [0u32; 8];
    // SAFETY: each unaligned store writes exactly eight 32-bit indices.
    unsafe {
        _mm256_storeu_si256(mins.as_mut_ptr().cast(), _mm256_castps_si256(min_idx));
        _mm256_storeu_si256(maxs.as_mut_ptr().cast(), _mm256_castps_si256(max_idx));
    }
    let mut out = [0; 14];
    for (pair, lane) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip([0, 1, 2, 4, 5, 6, 7])
    {
        *pair = [mins[lane] as usize, maxs[lane] as usize];
    }
    out
}

/// EPOS-14 direction scan (7 zero-multiply axes) returning up to 14 extremal point indices.
pub fn epos14_extremals(points: &[[f32; 3]]) -> [usize; 14] {
    #[cfg(target_arch = "x86_64")]
    if u32::try_from(points.len()).is_ok() && crate::simd::avx2() {
        // SAFETY: both the CPU and the index range were checked above.
        return unsafe { epos14_extremals_avx2(points) };
    }
    let mut min_v = [f32::INFINITY; 7];
    let mut max_v = [f32::NEG_INFINITY; 7];
    let mut min_i = [0usize; 7];
    let mut max_i = [0usize; 7];

    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; slice indexing is bounds-checked via `i + 4 <= len`.
        unsafe {
            use core::arch::aarch64::{vaddq_f32, vld1q_f32, vsubq_f32};
            while i + 4 <= points.len() {
                let px_arr = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py_arr = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz_arr = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let vx = vld1q_f32(px_arr.as_ptr());
                let vy = vld1q_f32(py_arr.as_ptr());
                let vz = vld1q_f32(pz_arr.as_ptr());
                let xy_add = vaddq_f32(vx, vy);
                let xy_sub = vsubq_f32(vx, vy);
                let d3 = vaddq_f32(xy_add, vz); //  x + y + z
                let d4 = vsubq_f32(xy_add, vz); //  x + y - z
                let d5 = vaddq_f32(xy_sub, vz); //  x - y + z
                let d6 = vsubq_f32(vz, xy_sub); // -x + y + z
                let mut proj = [[0.0_f32; 4]; 7];
                proj[0] = px_arr;
                proj[1] = py_arr;
                proj[2] = pz_arr;
                core::arch::aarch64::vst1q_f32(proj[3].as_mut_ptr(), d3);
                core::arch::aarch64::vst1q_f32(proj[4].as_mut_ptr(), d4);
                core::arch::aarch64::vst1q_f32(proj[5].as_mut_ptr(), d5);
                core::arch::aarch64::vst1q_f32(proj[6].as_mut_ptr(), d6);
                for a in 0..7 {
                    for (lane, &v) in proj[a].iter().enumerate() {
                        let idx = i + lane;
                        if v < min_v[a] {
                            min_v[a] = v;
                            min_i[a] = idx;
                        }
                        if v > max_v[a] {
                            max_v[a] = v;
                            max_i[a] = idx;
                        }
                    }
                }
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= points.len()`.
        unsafe {
            use core::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_sub_ps};
            while i + 4 <= points.len() {
                let px_arr = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py_arr = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz_arr = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let vx = _mm_loadu_ps(px_arr.as_ptr());
                let vy = _mm_loadu_ps(py_arr.as_ptr());
                let vz = _mm_loadu_ps(pz_arr.as_ptr());
                let xy_add = _mm_add_ps(vx, vy);
                let xy_sub = _mm_sub_ps(vx, vy);
                let mut proj = [[0.0_f32; 4]; 7];
                proj[0] = px_arr;
                proj[1] = py_arr;
                proj[2] = pz_arr;
                _mm_storeu_ps(proj[3].as_mut_ptr(), _mm_add_ps(xy_add, vz));
                _mm_storeu_ps(proj[4].as_mut_ptr(), _mm_sub_ps(xy_add, vz));
                _mm_storeu_ps(proj[5].as_mut_ptr(), _mm_add_ps(xy_sub, vz));
                _mm_storeu_ps(proj[6].as_mut_ptr(), _mm_sub_ps(vz, xy_sub));
                for a in 0..7 {
                    for (lane, &v) in proj[a].iter().enumerate() {
                        let idx = i + lane;
                        if v < min_v[a] {
                            min_v[a] = v;
                            min_i[a] = idx;
                        }
                        if v > max_v[a] {
                            max_v[a] = v;
                            max_i[a] = idx;
                        }
                    }
                }
                i += 4;
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; `i + 4 <= points.len()`.
        unsafe {
            use core::arch::wasm32::{f32x4_add, f32x4_sub, v128_load, v128_store};
            while i + 4 <= points.len() {
                let px_arr = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py_arr = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz_arr = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let vx = v128_load(px_arr.as_ptr().cast());
                let vy = v128_load(py_arr.as_ptr().cast());
                let vz = v128_load(pz_arr.as_ptr().cast());
                let xy_add = f32x4_add(vx, vy);
                let xy_sub = f32x4_sub(vx, vy);
                let mut proj = [[0.0_f32; 4]; 7];
                proj[0] = px_arr;
                proj[1] = py_arr;
                proj[2] = pz_arr;
                v128_store(proj[3].as_mut_ptr().cast(), f32x4_add(xy_add, vz));
                v128_store(proj[4].as_mut_ptr().cast(), f32x4_sub(xy_add, vz));
                v128_store(proj[5].as_mut_ptr().cast(), f32x4_add(xy_sub, vz));
                v128_store(proj[6].as_mut_ptr().cast(), f32x4_sub(vz, xy_sub));
                for a in 0..7 {
                    for (lane, &v) in proj[a].iter().enumerate() {
                        let idx = i + lane;
                        if v < min_v[a] {
                            min_v[a] = v;
                            min_i[a] = idx;
                        }
                        if v > max_v[a] {
                            max_v[a] = v;
                            max_i[a] = idx;
                        }
                    }
                }
                i += 4;
            }
        }
    }
    while i < points.len() {
        let [x, y, z] = points[i];
        let vals = [x, y, z, x + y + z, x + y - z, x - y + z, -x + y + z];
        for a in 0..7 {
            if vals[a] < min_v[a] {
                min_v[a] = vals[a];
                min_i[a] = i;
            }
            if vals[a] > max_v[a] {
                max_v[a] = vals[a];
                max_i[a] = i;
            }
        }
        i += 1;
    }

    let mut out = [0usize; 14];
    for a in 0..7 {
        out[a * 2] = min_i[a];
        out[a * 2 + 1] = max_i[a];
    }
    out
}

/// Compute a tight, conservatively enclosing bounding sphere via Larsson's EPOS-14
/// extremal projection followed by a `sqrt`-free SIMD Ritter refinement pass.
#[inline]
pub fn compute_sphere_epos14(points: &[[f32; 3]]) -> BoundingSphere {
    if points.is_empty() {
        return BoundingSphere::default();
    }
    if points.len() == 1 {
        return BoundingSphere {
            center: points[0],
            radius: 0.0,
        };
    }

    let ext = epos14_extremals(points);
    sphere_from_extremals(points, ext)
}

/// Refine a sphere seeded by the 14 indices from [`epos14_extremals`].
///
/// # Panics
/// Any seed index outside `points` is invalid, including for empty inputs.
pub fn sphere_from_extremals(points: &[[f32; 3]], indices: [usize; 14]) -> BoundingSphere {
    let mut ext = indices.map(|i| Vec3::from(points[i]));
    let widest = |points: &[Vec3], mut a: Vec3, mut b: Vec3| {
        let mut best = a.distance_squared(b);
        for (i, &pa) in points.iter().enumerate() {
            for &pb in &points[i + 1..] {
                let d2 = pa.distance_squared(pb);
                if d2 > best {
                    best = d2;
                    a = pa;
                    b = pb;
                }
            }
        }
        (a, b, best)
    };
    let (best_a, best_b, best_d2) = if points.len() <= u64::BITS as usize {
        // Several directions often select the same point on small meshes.
        // Keep first occurrences and the original seed to preserve tie order.
        let (a, b) = (ext[0], ext[1]);
        let mut count = 0;
        let mut seen = 0u64;
        for (slot, i) in indices.into_iter().enumerate() {
            let bit = 1u64 << i;
            ext[count] = ext[slot];
            count += usize::from(seen & bit == 0);
            seen |= bit;
        }
        widest(&ext[..count], a, b)
    } else {
        widest(&ext, ext[0], ext[1])
    };

    let mut center = best_a * 0.5 + best_b * 0.5;
    let mut radius = best_d2.sqrt() * 0.5;
    let mut radius_sq = radius * radius;

    // Pass 2: sqrt-free squared-distance Ritter refinement with SIMD fast skip.
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= points.len()`.
        unsafe {
            use core::arch::aarch64::{
                vaddq_f32, vcgtq_f32, vdupq_n_f32, vld1q_f32, vmaxvq_u32, vmulq_f32, vsubq_f32,
            };
            let mut vcx = vdupq_n_f32(center.x);
            let mut vcy = vdupq_n_f32(center.y);
            let mut vcz = vdupq_n_f32(center.z);
            let mut vr2 = vdupq_n_f32(radius_sq);
            while i + 4 <= points.len() {
                let px = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let dx = vsubq_f32(vld1q_f32(px.as_ptr()), vcx);
                let dy = vsubq_f32(vld1q_f32(py.as_ptr()), vcy);
                let dz = vsubq_f32(vld1q_f32(pz.as_ptr()), vcz);
                let d2 = vaddq_f32(
                    vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                    vmulq_f32(dz, dz),
                );
                if vmaxvq_u32(vcgtq_f32(d2, vr2)) != 0 {
                    for p_arr in &points[i..i + 4] {
                        let p = Vec3::from(*p_arr);
                        let delta = p - center;
                        let dist_sq = delta.length_squared();
                        if dist_sq > radius_sq {
                            let dist = dist_sq.sqrt();
                            let new_r = (radius + dist) * 0.5;
                            let step = (new_r - radius) * rcp_nr_f32(dist);
                            center += delta * step;
                            radius = new_r;
                            radius_sq = new_r * new_r;
                        }
                    }
                    vcx = vdupq_n_f32(center.x);
                    vcy = vdupq_n_f32(center.y);
                    vcz = vdupq_n_f32(center.z);
                    vr2 = vdupq_n_f32(radius_sq);
                }
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= points.len()`.
        unsafe {
            use core::arch::x86_64::{
                _mm_add_ps, _mm_cmpgt_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps,
                _mm_sub_ps,
            };
            let mut vcx = _mm_set1_ps(center.x);
            let mut vcy = _mm_set1_ps(center.y);
            let mut vcz = _mm_set1_ps(center.z);
            let mut vr2 = _mm_set1_ps(radius_sq);
            while i + 4 <= points.len() {
                let px = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let dx = _mm_sub_ps(_mm_loadu_ps(px.as_ptr()), vcx);
                let dy = _mm_sub_ps(_mm_loadu_ps(py.as_ptr()), vcy);
                let dz = _mm_sub_ps(_mm_loadu_ps(pz.as_ptr()), vcz);
                let d2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                    _mm_mul_ps(dz, dz),
                );
                if _mm_movemask_ps(_mm_cmpgt_ps(d2, vr2)) != 0 {
                    for p_arr in &points[i..i + 4] {
                        let p = Vec3::from(*p_arr);
                        let delta = p - center;
                        let dist_sq = delta.length_squared();
                        if dist_sq > radius_sq {
                            let dist = dist_sq.sqrt();
                            let new_r = (radius + dist) * 0.5;
                            let step = (new_r - radius) * rcp_nr_f32(dist);
                            center += delta * step;
                            radius = new_r;
                            radius_sq = new_r * new_r;
                        }
                    }
                    vcx = _mm_set1_ps(center.x);
                    vcy = _mm_set1_ps(center.y);
                    vcz = _mm_set1_ps(center.z);
                    vr2 = _mm_set1_ps(radius_sq);
                }
                i += 4;
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; `i + 4 <= points.len()`.
        unsafe {
            use core::arch::wasm32::{
                f32x4_add, f32x4_gt, f32x4_mul, f32x4_splat, f32x4_sub, v128_any_true, v128_load,
            };
            let mut vcx = f32x4_splat(center.x);
            let mut vcy = f32x4_splat(center.y);
            let mut vcz = f32x4_splat(center.z);
            let mut vr2 = f32x4_splat(radius_sq);
            while i + 4 <= points.len() {
                let px = [
                    points[i][0],
                    points[i + 1][0],
                    points[i + 2][0],
                    points[i + 3][0],
                ];
                let py = [
                    points[i][1],
                    points[i + 1][1],
                    points[i + 2][1],
                    points[i + 3][1],
                ];
                let pz = [
                    points[i][2],
                    points[i + 1][2],
                    points[i + 2][2],
                    points[i + 3][2],
                ];
                let dx = f32x4_sub(v128_load(px.as_ptr().cast()), vcx);
                let dy = f32x4_sub(v128_load(py.as_ptr().cast()), vcy);
                let dz = f32x4_sub(v128_load(pz.as_ptr().cast()), vcz);
                let d2 = f32x4_add(
                    f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                    f32x4_mul(dz, dz),
                );
                if v128_any_true(f32x4_gt(d2, vr2)) {
                    for p_arr in &points[i..i + 4] {
                        let p = Vec3::from(*p_arr);
                        let delta = p - center;
                        let dist_sq = delta.length_squared();
                        if dist_sq > radius_sq {
                            let dist = dist_sq.sqrt();
                            let new_r = (radius + dist) * 0.5;
                            let step = (new_r - radius) * rcp_nr_f32(dist);
                            center += delta * step;
                            radius = new_r;
                            radius_sq = new_r * new_r;
                        }
                    }
                    vcx = f32x4_splat(center.x);
                    vcy = f32x4_splat(center.y);
                    vcz = f32x4_splat(center.z);
                    vr2 = f32x4_splat(radius_sq);
                }
                i += 4;
            }
        }
    }
    while i < points.len() {
        let p = Vec3::from(points[i]);
        let delta = p - center;
        let dist_sq = delta.length_squared();
        if dist_sq > radius_sq {
            let dist = dist_sq.sqrt();
            let new_r = (radius + dist) * 0.5;
            let step = (new_r - radius) * rcp_nr_f32(dist);
            center += delta * step;
            radius = new_r;
            radius_sq = new_r * new_r;
        }
        i += 1;
    }

    BoundingSphere::new(center, enclosing_radius(points, center, radius_sq))
}

/// Deinterleave eight consecutive XYZ triples without scalar gathers.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub fn load_xyz_avx2(block: &[[f32; 3]; 8]) -> [core::arch::x86_64::__m256; 3] {
    use core::arch::x86_64::*;
    // SAFETY: the block contains exactly 24 contiguous f32 values;
    // the three unaligned loads cover disjoint groups of eight.
    let (a, b, c) = unsafe {
        let ptr = block.as_ptr().cast::<f32>();
        (
            _mm256_loadu_ps(ptr),
            _mm256_loadu_ps(ptr.add(8)),
            _mm256_loadu_ps(ptr.add(16)),
        )
    };
    // Each 128-bit half now contains the same XYZ pattern, four points apart.
    let p = _mm256_permute2f128_ps::<0x30>(a, b);
    let q = _mm256_permute2f128_ps::<0x21>(a, c);
    let r = _mm256_permute2f128_ps::<0x30>(b, c);
    let xy = _mm256_shuffle_ps::<0b10_01_11_10>(q, r);
    let yz = _mm256_shuffle_ps::<0b01_00_10_01>(p, q);
    let x = _mm256_shuffle_ps::<0b10_00_11_00>(p, xy);
    let y = _mm256_shuffle_ps::<0b11_01_10_00>(yz, xy);
    let z = _mm256_shuffle_ps::<0b11_00_11_01>(yz, r);
    [x, y, z]
}

/// Maximum squared distance with a squared lower bound. Preserve the scalar
/// multiply/add order and ignore unordered distances, including in the tail.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn max_distance_sq_avx2(points: &[[f32; 3]], center: Vec3, lower: f32) -> f32 {
    use core::arch::x86_64::*;
    let (blocks, tail) = points.as_chunks::<8>();
    let mut high = _mm256_set1_ps(lower);
    let cx = _mm256_set1_ps(center.x);
    let cy = _mm256_set1_ps(center.y);
    let cz = _mm256_set1_ps(center.z);
    for block in blocks {
        let [x, y, z] = load_xyz_avx2(block);
        let dx = _mm256_sub_ps(x, cx);
        let dy = _mm256_sub_ps(y, cy);
        let dz = _mm256_sub_ps(z, cz);
        let xy = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
        high = _mm256_max_ps(_mm256_add_ps(xy, _mm256_mul_ps(dz, dz)), high);
    }
    let h = _mm_max_ps(
        _mm256_castps256_ps128(high),
        _mm256_extractf128_ps::<1>(high),
    );
    let h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    let mut max = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps::<0x55>(h, h)));
    for &p in tail {
        let d = Vec3::from(p).distance_squared(center);
        if d > max {
            max = d;
        }
    }
    max
}

/// Conservative radius about a fixed center, preserving a squared lower bound.
/// Four independent maxima let the compiler vectorize without reassociating distances.
#[inline]
pub fn enclosing_radius(points: &[[f32; 3]], center: Vec3, radius_sq: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if points.len() >= 48 && crate::simd::avx2() {
        // SAFETY: runtime detection guarantees AVX2.
        let max = unsafe { max_distance_sq_avx2(points, center, radius_sq) };
        return max.sqrt() * (1.0 + 4.0 * f32::EPSILON);
    }
    let (blocks, tail) = points.as_chunks::<4>();
    let mut maxima = [radius_sq; 4];
    for block in blocks {
        for (max, &point) in maxima.iter_mut().zip(block) {
            let d2 = Vec3::from(point).distance_squared(center);
            if d2 > *max {
                *max = d2;
            }
        }
    }
    let mut max_d2 = maxima.into_iter().fold(radius_sq, f32::max);
    for &point in tail {
        let d2 = Vec3::from(point).distance_squared(center);
        if d2 > max_d2 {
            max_d2 = d2;
        }
    }
    max_d2.sqrt() * (1.0 + 4.0 * f32::EPSILON)
}

/// Exact conservative union `S1 U S2` with `sqrt`-free containment fast path and
/// 4-ULP outward inflation to preserve monotonic enclosure across DAG levels.
#[inline]
pub fn merge_spheres(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let (big, small) = if a.radius >= b.radius { (a, b) } else { (b, a) };
    let c1 = big.center_vec();
    let c2 = small.center_vec();
    let d = c2 - c1;
    let l2 = d.length_squared();
    let dr = big.radius - small.radius;
    let max_coord = c1.abs().max(c2.abs()).max_element();
    let dr_safe = (dr * (1.0 - 4.0 * f32::EPSILON) - 2.0 * f32::EPSILON * max_coord).max(0.0);
    if l2 == 0.0 || (dr > 0.0 && l2 <= dr_safe * dr_safe) {
        return big;
    }
    let l = l2.sqrt();
    let t = (l + small.radius - big.radius) / (2.0 * l);
    let c_new = c1 + d * t;
    let new_r = 0.5 * (l + big.radius + small.radius) * (1.0 + 4.0 * f32::EPSILON)
        + 2.0 * f32::EPSILON * c_new.abs().max_element();
    BoundingSphere::new(c_new, new_r)
}

/// Normal cone and cone apex for division-free & `sqrt`-free cluster backface culling.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct NormalCone {
    pub axis: [f32; 3],
    /// `sin(half_angle) + guard`, or `2.0` when un-cullable (spans >= hemisphere).
    pub cutoff: f32,
    pub apex: [f32; 3],
    /// Pre-squared `cutoff * cutoff`, or `4.0` when un-cullable.
    pub cutoff_sq: f32,
}

impl NormalCone {
    pub const UNCULLABLE: Self = Self {
        axis: [0.0, 0.0, 0.0],
        cutoff: 2.0,
        apex: [0.0, 0.0, 0.0],
        cutoff_sq: 4.0,
    };

    /// Pack `(axis.xyz, safe_cutoff)` into 4 signed bytes (`snorm8x4`). Byte 3 == 127 disables culling.
    #[inline]
    pub fn pack_snorm8x4(&self) -> u32 {
        Self::pack_axis_cutoff(self.axis, self.cutoff)
    }

    /// Encode the angular bound without requiring a perspective apex.
    #[inline]
    pub fn pack_axis_cutoff(axis: [f32; 3], cutoff: f32) -> u32 {
        if cutoff >= 1.0 {
            return 0x7F00_0000;
        }
        let enc = |v: f32| -> u32 { (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32 };
        // Inflate cutoff slightly to absorb 8-bit axis + cutoff quantization error.
        let safe_cut = (cutoff + 0.025).min(1.0);
        if safe_cut >= 0.995 {
            return 0x7F00_0000;
        }
        let cut_byte = (safe_cut * 127.0).ceil().clamp(0.0, 126.0) as u8 as u32;
        enc(axis[0]) | (enc(axis[1]) << 8) | (enc(axis[2]) << 16) | (cut_byte << 24)
    }

    /// Division-free & `sqrt`-free perspective backface cull test in instance local space.
    ///
    /// Returns `true` iff every triangle in the cluster is strictly back-facing from `local_eye`.
    #[inline]
    pub fn is_backface_perspective(&self, local_eye: Vec3) -> bool {
        let v = Vec3::from(self.apex) - local_eye;
        let d = v.dot(Vec3::from(self.axis));
        d > 0.0 && d * d >= self.cutoff_sq * v.length_squared()
    }

    /// Single-dot-product orthographic backface cull test in instance local space.
    /// `local_dir` is the unit ray direction from viewer/light toward the scene.
    #[inline]
    pub fn is_backface_ortho(&self, local_dir: Vec3) -> bool {
        local_dir.dot(Vec3::from(self.axis)) >= self.cutoff
    }
}

#[path = "simd_cone.rs"]
pub mod cone;

/// Fit the axis and guarded sine cutoff, or `None` for an un-cullable cap.
pub fn fit_normal_cone(normals: &[[f32; 3]]) -> Option<(Vec3, f32)> {
    if normals.is_empty() {
        return None;
    }
    let c = compute_sphere_epos14(normals).center_vec();
    let clen2 = c.length_squared();
    if !(clen2 > 1e-10 && clen2.is_finite()) {
        return None;
    }
    let mut axis = c * rcp_nr_f32(clen2.sqrt());

    // Only the first nine candidates need a step towards the next axis.
    const CANDIDATES: u32 = 10;
    let mut best_axis = axis;
    let mut best_min_dot = -2.0_f32;
    for iter in 0..CANDIDATES {
        let (min_dot, worst) = cone::least_aligned(normals, axis);
        if min_dot > best_min_dot {
            best_min_dot = min_dot;
            best_axis = axis;
        }
        if iter + 1 == CANDIDATES {
            break;
        }
        let tang = worst - axis * min_dot;
        let tlen2 = tang.length_squared();
        if tlen2 <= 1e-12 {
            break;
        }
        let step = 0.35 * rcp_nr_f32(1.0 + 0.35 * iter as f32);
        let next = axis + tang * (step * rcp_nr_f32(tlen2.sqrt()));
        let nlen2 = next.length_squared();
        if nlen2 <= 1e-12 {
            break;
        }
        axis = next * rcp_nr_f32(nlen2.sqrt());
    }

    // Each candidate was tested against every normal. Reuse the minimum
    // from the winning iteration instead of scanning again.
    if !(best_min_dot > 0.05 && best_min_dot <= 1.5 && best_axis.is_finite()) {
        return None;
    }
    let min_dot = best_min_dot.min(1.0);
    let cutoff = ((1.0 - min_dot * min_dot).max(0.0).sqrt() + 1e-4).min(1.0);
    (cutoff < 0.999).then_some((best_axis, cutoff))
}

/// Fit the cluster's packed angular bound without computing a perspective apex.
pub fn compute_packed_normal_cone(
    tris: &[[[f32; 3]; 3]],
    vertex_normals: Option<&[[[f32; 3]; 3]]>,
) -> u32 {
    if tris.is_empty() {
        return NormalCone::UNCULLABLE.pack_snorm8x4();
    }
    match cone::with_normals(tris, vertex_normals, fit_normal_cone) {
        Some((axis, cutoff)) => NormalCone::pack_axis_cutoff(axis.to_array(), cutoff),
        None => NormalCone::UNCULLABLE.pack_snorm8x4(),
    }
}

/// Compute a conservative normal cone and apex over triangles on S².
/// Authored vertex normals override inconsistent triangle winding.
pub fn compute_normal_cone(
    tris: &[[[f32; 3]; 3]],
    vertex_normals: Option<&[[[f32; 3]; 3]]>,
) -> NormalCone {
    if tris.is_empty() {
        return NormalCone::UNCULLABLE;
    }
    cone::with_normals(tris, vertex_normals, |normals| {
        perspective_cone(tris, normals)
    })
}

/// Compute the perspective apex using the nondegenerate face normals in triangle order.
pub fn perspective_cone(tris: &[[[f32; 3]; 3]], normals: &[[f32; 3]]) -> NormalCone {
    if tris.is_empty() {
        return NormalCone::UNCULLABLE;
    }
    let Some((best_axis, cutoff)) = fit_normal_cone(normals) else {
        return NormalCone::UNCULLABLE;
    };

    // Compute exact cone apex behind every triangle plane along `best_axis`.
    let sphere = compute_sphere_epos14(tris.as_flattened());
    let sc = sphere.center_vec();
    let mut min_t = f32::INFINITY;
    let mut n_idx = 0usize;
    for t in tris {
        let p0 = Vec3::from(t[0]);
        let p1 = Vec3::from(t[1]);
        let p2 = Vec3::from(t[2]);
        if normals.len() != tris.len() {
            let len2 = (p1 - p0).cross(p2 - p0).length_squared();
            if !(len2 > 1e-24 && len2.is_finite()) {
                continue;
            }
        }
        let Some(&na) = normals.get(n_idx) else {
            return NormalCone::UNCULLABLE;
        };
        let n = Vec3::from(na);
        n_idx += 1;
        let denom = best_axis.dot(n);
        if denom <= 1e-5 || !denom.is_finite() {
            return NormalCone::UNCULLABLE;
        }
        let plane_t = (p0 - sc).dot(n) * rcp_nr_f32(denom);
        if plane_t < min_t {
            min_t = plane_t;
        }
    }
    if !min_t.is_finite() {
        return NormalCone::UNCULLABLE;
    }
    let apex = sc + best_axis * min_t;
    NormalCone {
        axis: best_axis.to_array(),
        cutoff,
        apex: apex.to_array(),
        cutoff_sq: cutoff * cutoff,
    }
}

/// Division-free & `sqrt`-free perspective LOD cut predicate.
///
/// Equivalent to `scaled_error / max(distance(sphere.center, eye) - sphere.radius, z_near) > 1.0`
/// including the interior case `distance <= sphere.radius`, with zero divisions and zero `sqrt`.
#[inline]
pub fn lod_splits_perspective(
    sphere: BoundingSphere,
    eye: Vec3,
    scaled_error: f32,
    z_near: f32,
) -> bool {
    if scaled_error <= z_near {
        return false;
    }
    let reach = scaled_error + sphere.radius;
    sphere.center_vec().distance_squared(eye) < reach * reach
}
