//! `aarch64` NEON kernels for EPOS-14 extremal scans, Ritter refinement, and
//! conservative enclosing radii using single-instruction `vld3q_f32` deinterleaving.

use core::arch::aarch64::{
    vaddq_f32, vaddq_u32, vbslq_f32, vbslq_u32, vcgtq_f32, vcltq_f32, vdupq_n_f32, vdupq_n_u32,
    vld3q_f32, vmaxnmq_f32, vmaxnmvq_f32, vmaxvq_u32, vmulq_f32, vst1q_f32, vst1q_u32, vsubq_f32,
};
use glam::Vec3;

/// Track all seven EPOS-14 projections across four points per iteration using
/// `vld3q_f32` deinterleaving and ordered NEON masks to preserve first-index
/// tie-breaking and NaN-ignoring semantics.
pub fn epos14_extremals_neon(points: &[[f32; 3]]) -> [usize; 14] {
    let (blocks, tail) = points.as_chunks::<4>();
    let mut min_v = [f32::INFINITY; 7];
    let mut max_v = [f32::NEG_INFINITY; 7];
    let mut min_i = [0usize; 7];
    let mut max_i = [0usize; 7];

    // SAFETY: NEON is mandatory on `aarch64`; every `block` in `as_chunks::<4>()`
    // holds 12 contiguous `f32`s (`[[f32; 3]; 4]`), matching `vld3q_f32`.
    unsafe {
        let inf = vdupq_n_f32(f32::INFINITY);
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        let zero_u = vdupq_n_u32(0);
        let one_u = vdupq_n_u32(1);
        let mut lo = [inf; 7];
        let mut hi = [ninf; 7];
        let mut mi = [zero_u; 7];
        let mut xi = [zero_u; 7];
        let mut block_idx = zero_u;

        for block in blocks {
            let xyz = vld3q_f32(block.as_ptr().cast::<f32>());
            let vx = xyz.0;
            let vy = xyz.1;
            let vz = xyz.2;
            let xy_add = vaddq_f32(vx, vy);
            let xy_sub = vsubq_f32(vx, vy);
            let proj = [
                vx,
                vy,
                vz,
                vaddq_f32(xy_add, vz),
                vsubq_f32(xy_add, vz),
                vaddq_f32(xy_sub, vz),
                vsubq_f32(vz, xy_sub),
            ];
            for a in 0..7 {
                let lt = vcltq_f32(proj[a], lo[a]);
                let gt = vcgtq_f32(proj[a], hi[a]);
                mi[a] = vbslq_u32(lt, block_idx, mi[a]);
                xi[a] = vbslq_u32(gt, block_idx, xi[a]);
                lo[a] = vbslq_f32(lt, proj[a], lo[a]);
                hi[a] = vbslq_f32(gt, proj[a], hi[a]);
            }
            block_idx = vaddq_u32(block_idx, one_u);
        }

        for a in 0..7 {
            let mut lv = [0.0f32; 4];
            let mut hv = [0.0f32; 4];
            let mut li = [0u32; 4];
            let mut hi_ids = [0u32; 4];
            vst1q_f32(lv.as_mut_ptr(), lo[a]);
            vst1q_f32(hv.as_mut_ptr(), hi[a]);
            vst1q_u32(li.as_mut_ptr(), mi[a]);
            vst1q_u32(hi_ids.as_mut_ptr(), xi[a]);
            for lane in 0..4 {
                let idx_lo = li[lane] as usize * 4 + lane;
                if lv[lane] < min_v[a] || (lv[lane] == min_v[a] && idx_lo < min_i[a]) {
                    min_v[a] = lv[lane];
                    min_i[a] = idx_lo;
                }
                let idx_hi = hi_ids[lane] as usize * 4 + lane;
                if hv[lane] > max_v[a] || (hv[lane] == max_v[a] && idx_hi < max_i[a]) {
                    max_v[a] = hv[lane];
                    max_i[a] = idx_hi;
                }
            }
        }
    }

    let base = blocks.len() * 4;
    for (k, &[x, y, z]) in tail.iter().enumerate() {
        let idx = base + k;
        let sum = x + y;
        let diff = x - y;
        let proj = [x, y, z, sum + z, sum - z, diff + z, z - diff];
        for a in 0..7 {
            if proj[a] < min_v[a] {
                min_v[a] = proj[a];
                min_i[a] = idx;
            }
            if proj[a] > max_v[a] {
                max_v[a] = proj[a];
                max_i[a] = idx;
            }
        }
    }

    let mut out = [0usize; 14];
    for a in 0..7 {
        out[a * 2] = min_i[a];
        out[a * 2 + 1] = max_i[a];
    }
    out
}

/// Maximum squared distance from `center`, floored at `lower`, using 4-wide
/// `vld3q_f32` loads and NaN-ignoring `vmaxnmq_f32` reductions.
pub fn max_distance_sq_neon(points: &[[f32; 3]], center: Vec3, lower: f32) -> f32 {
    let (blocks, tail) = points.as_chunks::<4>();
    // SAFETY: NEON is mandatory on `aarch64`; every 4-point chunk holds 12 `f32`s.
    let mut max = unsafe {
        let cx = vdupq_n_f32(center.x);
        let cy = vdupq_n_f32(center.y);
        let cz = vdupq_n_f32(center.z);
        let mut high = vdupq_n_f32(lower);
        for block in blocks {
            let xyz = vld3q_f32(block.as_ptr().cast::<f32>());
            let dx = vsubq_f32(xyz.0, cx);
            let dy = vsubq_f32(xyz.1, cy);
            let dz = vsubq_f32(xyz.2, cz);
            let xy = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy));
            let d2 = vaddq_f32(xy, vmulq_f32(dz, dz));
            high = vmaxnmq_f32(d2, high);
        }
        vmaxnmvq_f32(high)
    };
    for &p in tail {
        let d2 = Vec3::from(p).distance_squared(center);
        if d2 > max {
            max = d2;
        }
    }
    max
}

/// Vectorized Ritter pass over 4-point chunks using `vld3q_f32`, returning the
/// index where the scalar tail begins.
pub fn ritter_refine_neon(
    points: &[[f32; 3]],
    center: &mut Vec3,
    radius: &mut f32,
    radius_sq: &mut f32,
) -> usize {
    let (blocks, _) = points.as_chunks::<4>();
    // SAFETY: NEON is mandatory on `aarch64`; each chunk has 12 contiguous `f32`s.
    unsafe {
        let mut vcx = vdupq_n_f32(center.x);
        let mut vcy = vdupq_n_f32(center.y);
        let mut vcz = vdupq_n_f32(center.z);
        let mut vr2 = vdupq_n_f32(*radius_sq);
        for block in blocks {
            let xyz = vld3q_f32(block.as_ptr().cast::<f32>());
            let dx = vsubq_f32(xyz.0, vcx);
            let dy = vsubq_f32(xyz.1, vcy);
            let dz = vsubq_f32(xyz.2, vcz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            if vmaxvq_u32(vcgtq_f32(d2, vr2)) != 0 {
                for &p_arr in block {
                    let p = Vec3::from(p_arr);
                    let delta = p - *center;
                    let dist_sq = delta.length_squared();
                    if dist_sq > *radius_sq {
                        let dist = dist_sq.sqrt();
                        let new_r = (*radius + dist) * 0.5;
                        let step = (new_r - *radius) * super::rcp_nr_f32(dist);
                        *center += delta * step;
                        *radius = new_r;
                        *radius_sq = new_r * new_r;
                    }
                }
                vcx = vdupq_n_f32(center.x);
                vcy = vdupq_n_f32(center.y);
                vcz = vdupq_n_f32(center.z);
                vr2 = vdupq_n_f32(*radius_sq);
            }
        }
    }
    blocks.len() * 4
}
