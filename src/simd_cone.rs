//! Scratch storage and dot-product scans for normal cone fitting.

use glam::Vec3;
use std::mem::MaybeUninit;

/// Room for a GPU cluster. The public cone routines also accept larger meshes.
pub const STACK_FACES: usize = 128;

/// Skip degenerate faces and align geometric normals with optional authored normals.
#[inline]
pub fn with_normals<T>(
    tris: &[[[f32; 3]; 3]],
    vertex_normals: Option<&[[[f32; 3]; 3]]>,
    fit: impl FnOnce(&[[f32; 3]]) -> T,
) -> T {
    let mut stack = [MaybeUninit::uninit(); STACK_FACES];
    let mut spill;
    let normals = if tris.len() <= stack.len() {
        &mut stack[..tris.len()]
    } else {
        spill = Vec::with_capacity(tris.len());
        spill.spare_capacity_mut()
    };
    let mut count = 0;
    for (idx, t) in tris.iter().enumerate() {
        let [p0, p1, p2] = t.map(Vec3::from);
        let mut n = (p1 - p0).cross(p2 - p0);
        let len2 = n.length_squared();
        if len2 <= 1e-24 {
            continue;
        }
        n *= len2.sqrt().recip();
        if let Some(vn) = vertex_normals.and_then(|vns| vns.get(idx)) {
            let avg = Vec3::from(vn[0]) + Vec3::from(vn[1]) + Vec3::from(vn[2]);
            if n.dot(avg) < 0.0 {
                n = -n;
            }
        }
        normals[count].write(n.to_array());
        count += 1;
    }
    // SAFETY: only the contiguous prefix written above is exposed. All entries
    // are plain f32 arrays and the borrow ends before either backing store drops.
    fit(unsafe { normals[..count].assume_init_ref() })
}

/// Minimize the dot product over unit normals. Strict comparisons preserve
/// the first face on ties, which determines the next tangent-ascent step.
#[inline]
pub fn least_aligned(normals: &[[f32; 3]], axis: Vec3) -> (f32, Vec3) {
    #[cfg(target_arch = "x86_64")]
    if normals.len() >= 64 && crate::simd::avx2() {
        // SAFETY: runtime detection guarantees AVX2.
        return unsafe { least_aligned_avx2(normals, axis) };
    }
    scan(normals, axis, (2., Vec3::ZERO))
}

#[inline]
pub fn scan(normals: &[[f32; 3]], axis: Vec3, mut best: (f32, Vec3)) -> (f32, Vec3) {
    for &na in normals {
        let n = Vec3::from(na);
        let dp = n.dot(axis);
        if dp < best.0 {
            best = (dp, n);
        }
    }
    best
}

/// Scan eight independent lanes and break ties by original face index.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn least_aligned_avx2(normals: &[[f32; 3]], axis: Vec3) -> (f32, Vec3) {
    use core::arch::x86_64::*;
    let (blocks, tail) = normals.as_chunks::<8>();
    if u32::try_from(blocks.len()).is_err() {
        return scan(normals, axis, (2., Vec3::ZERO));
    }
    let mut low = _mm256_set1_ps(2.);
    let mut indices = _mm256_setzero_ps();
    let ax = _mm256_set1_ps(axis.x);
    let ay = _mm256_set1_ps(axis.y);
    let az = _mm256_set1_ps(axis.z);
    for (index, block) in blocks.iter().enumerate() {
        let [x, y, z] = [0, 1, 2].map(|k| {
            _mm256_setr_ps(
                block[0][k],
                block[1][k],
                block[2][k],
                block[3][k],
                block[4][k],
                block[5][k],
                block[6][k],
                block[7][k],
            )
        });
        let xy = _mm256_add_ps(_mm256_mul_ps(x, ax), _mm256_mul_ps(y, ay));
        let dot = _mm256_add_ps(xy, _mm256_mul_ps(z, az));
        let newer = _mm256_cmp_ps::<_CMP_LT_OQ>(dot, low);
        let id = _mm256_castsi256_ps(_mm256_set1_epi32(index as i32));
        indices = _mm256_blendv_ps(indices, id, newer);
        low = _mm256_min_ps(dot, low);
    }
    let mut values = [0.; 8];
    let mut ids = [0u32; 8];
    // SAFETY: each store writes exactly eight 32-bit entries.
    unsafe {
        _mm256_storeu_ps(values.as_mut_ptr(), low);
        _mm256_storeu_si256(ids.as_mut_ptr().cast(), _mm256_castps_si256(indices));
    }
    let mut min_dot = 2.;
    let mut first = usize::MAX;
    for (lane, (&value, id)) in values.iter().zip(ids).enumerate() {
        let i = id as usize * 8 + lane;
        if value < min_dot || (value == min_dot && i < first) {
            min_dot = value;
            first = i;
        }
    }
    let worst = if min_dot < 2. {
        Vec3::from(normals[first])
    } else {
        Vec3::ZERO
    };
    scan(tail, axis, (min_dot, worst))
}
