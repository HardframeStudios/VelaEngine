//! `aarch64` NEON bounding kernels: EPOS-14 extrema, Ritter sphere pass, and enclosing radius.

use core::arch::aarch64::{
    float32x4x3_t, vaddq_f32, vaddq_u32, vbslq_f32, vbslq_u32, vcgtq_f32, vcltq_f32, vdupq_n_f32,
    vdupq_n_u32, vld1q_u32, vld3q_f32, vmaxnmq_f32, vmaxnmvq_f32, vmaxvq_u32, vmulq_f32, vst1q_f32,
    vst1q_u32, vsubq_f32,
};
use glam::Vec3;

use crate::simd::rcp_nr_f32;

/// Blocks per L1-resident tile (`512 * 4 = 2048` points = `24 KiB`).
pub const EPOS_TILE_BLOCKS: usize = 512;

/// Branchless L1-tiled two-pass EPOS-14 direction scan on ARM64 NEON.
///
/// Splits the 7 projections into a 3-axis pass (`x, y, z`: 12 vector regs) and a
/// 4-axis pass (`x+y+z, x+y-z, x-y+z, -x+y+z`: 16 vector regs) per L1 tile so all
/// accumulators stay register-resident without stack spills while preserving exact
/// first-index tie-breaking and NaN-ignoring ordered comparisons.
///
/// # Panics
/// Panics if `points.len()` exceeds `u32::MAX`.
pub fn epos14_extremals_neon(points: &[[f32; 3]]) -> [usize; 14] {
    assert!(
        u32::try_from(points.len()).is_ok(),
        "EPOS indices must fit in u32"
    );
    let (blocks, tail) = points.as_chunks::<4>();
    let mut min_v = [f32::INFINITY; 7];
    let mut max_v = [f32::NEG_INFINITY; 7];
    let mut out_min = [0usize; 7];
    let mut out_max = [0usize; 7];

    // SAFETY: NEON is mandatory on aarch64; every `vld3q_f32` reads 12 contiguous f32s
    // from a `&[[f32; 3]; 4]` block and every store writes four elements to stack arrays.
    unsafe {
        let mut lo = [vdupq_n_f32(f32::INFINITY); 7];
        let mut hi = [vdupq_n_f32(f32::NEG_INFINITY); 7];
        let mut mi = [vdupq_n_u32(0); 7];
        let mut ma = [vdupq_n_u32(0); 7];
        let lanes_init = vld1q_u32([0, 1, 2, 3].as_ptr());
        let step = vdupq_n_u32(4);

        let mut tile_base = 0u32;
        for chunk in blocks.chunks(EPOS_TILE_BLOCKS) {
            let mut lo0 = lo[0];
            let mut lo1 = lo[1];
            let mut lo2 = lo[2];
            let mut hi0 = hi[0];
            let mut hi1 = hi[1];
            let mut hi2 = hi[2];
            let mut mi0 = mi[0];
            let mut mi1 = mi[1];
            let mut mi2 = mi[2];
            let mut ma0 = ma[0];
            let mut ma1 = ma[1];
            let mut ma2 = ma[2];
            let mut idx = vaddq_u32(vdupq_n_u32(tile_base), lanes_init);
            for block in chunk {
                let float32x4x3_t(vx, vy, vz) = vld3q_f32(block.as_ptr().cast());
                let lt0 = vcltq_f32(vx, lo0);
                let gt0 = vcgtq_f32(vx, hi0);
                lo0 = vbslq_f32(lt0, vx, lo0);
                hi0 = vbslq_f32(gt0, vx, hi0);
                mi0 = vbslq_u32(lt0, idx, mi0);
                ma0 = vbslq_u32(gt0, idx, ma0);

                let lt1 = vcltq_f32(vy, lo1);
                let gt1 = vcgtq_f32(vy, hi1);
                lo1 = vbslq_f32(lt1, vy, lo1);
                hi1 = vbslq_f32(gt1, vy, hi1);
                mi1 = vbslq_u32(lt1, idx, mi1);
                ma1 = vbslq_u32(gt1, idx, ma1);

                let lt2 = vcltq_f32(vz, lo2);
                let gt2 = vcgtq_f32(vz, hi2);
                lo2 = vbslq_f32(lt2, vz, lo2);
                hi2 = vbslq_f32(gt2, vz, hi2);
                mi2 = vbslq_u32(lt2, idx, mi2);
                ma2 = vbslq_u32(gt2, idx, ma2);

                idx = vaddq_u32(idx, step);
            }
            lo[0] = lo0;
            lo[1] = lo1;
            lo[2] = lo2;
            hi[0] = hi0;
            hi[1] = hi1;
            hi[2] = hi2;
            mi[0] = mi0;
            mi[1] = mi1;
            mi[2] = mi2;
            ma[0] = ma0;
            ma[1] = ma1;
            ma[2] = ma2;

            let mut lo3 = lo[3];
            let mut lo4 = lo[4];
            let mut lo5 = lo[5];
            let mut lo6 = lo[6];
            let mut hi3 = hi[3];
            let mut hi4 = hi[4];
            let mut hi5 = hi[5];
            let mut hi6 = hi[6];
            let mut mi3 = mi[3];
            let mut mi4 = mi[4];
            let mut mi5 = mi[5];
            let mut mi6 = mi[6];
            let mut ma3 = ma[3];
            let mut ma4 = ma[4];
            let mut ma5 = ma[5];
            let mut ma6 = ma[6];
            let mut idx = vaddq_u32(vdupq_n_u32(tile_base), lanes_init);
            for block in chunk {
                let float32x4x3_t(vx, vy, vz) = vld3q_f32(block.as_ptr().cast());
                let xy_add = vaddq_f32(vx, vy);
                let xy_sub = vsubq_f32(vx, vy);
                let d3 = vaddq_f32(xy_add, vz);
                let d4 = vsubq_f32(xy_add, vz);
                let d5 = vaddq_f32(xy_sub, vz);
                let d6 = vsubq_f32(vz, xy_sub);

                let lt3 = vcltq_f32(d3, lo3);
                let gt3 = vcgtq_f32(d3, hi3);
                lo3 = vbslq_f32(lt3, d3, lo3);
                hi3 = vbslq_f32(gt3, d3, hi3);
                mi3 = vbslq_u32(lt3, idx, mi3);
                ma3 = vbslq_u32(gt3, idx, ma3);

                let lt4 = vcltq_f32(d4, lo4);
                let gt4 = vcgtq_f32(d4, hi4);
                lo4 = vbslq_f32(lt4, d4, lo4);
                hi4 = vbslq_f32(gt4, d4, hi4);
                mi4 = vbslq_u32(lt4, idx, mi4);
                ma4 = vbslq_u32(gt4, idx, ma4);

                let lt5 = vcltq_f32(d5, lo5);
                let gt5 = vcgtq_f32(d5, hi5);
                lo5 = vbslq_f32(lt5, d5, lo5);
                hi5 = vbslq_f32(gt5, d5, hi5);
                mi5 = vbslq_u32(lt5, idx, mi5);
                ma5 = vbslq_u32(gt5, idx, ma5);

                let lt6 = vcltq_f32(d6, lo6);
                let gt6 = vcgtq_f32(d6, hi6);
                lo6 = vbslq_f32(lt6, d6, lo6);
                hi6 = vbslq_f32(gt6, d6, hi6);
                mi6 = vbslq_u32(lt6, idx, mi6);
                ma6 = vbslq_u32(gt6, idx, ma6);

                idx = vaddq_u32(idx, step);
            }
            lo[3] = lo3;
            lo[4] = lo4;
            lo[5] = lo5;
            lo[6] = lo6;
            hi[3] = hi3;
            hi[4] = hi4;
            hi[5] = hi5;
            hi[6] = hi6;
            mi[3] = mi3;
            mi[4] = mi4;
            mi[5] = mi5;
            mi[6] = mi6;
            ma[3] = ma3;
            ma[4] = ma4;
            ma[5] = ma5;
            ma[6] = ma6;
            tile_base += (chunk.len() * 4) as u32;
        }

        for a in 0..7 {
            let mut lv = [0.0f32; 4];
            let mut hv = [0.0f32; 4];
            let mut li = [0u32; 4];
            let mut hi_arr = [0u32; 4];
            vst1q_f32(lv.as_mut_ptr(), lo[a]);
            vst1q_f32(hv.as_mut_ptr(), hi[a]);
            vst1q_u32(li.as_mut_ptr(), mi[a]);
            vst1q_u32(hi_arr.as_mut_ptr(), ma[a]);
            for lane in 0..4 {
                let v = lv[lane];
                let k = li[lane] as usize;
                if v < min_v[a] || (v == min_v[a] && k < out_min[a]) {
                    min_v[a] = v;
                    out_min[a] = k;
                }
                let v = hv[lane];
                let k = hi_arr[lane] as usize;
                if v > max_v[a] || (v == max_v[a] && k < out_max[a]) {
                    max_v[a] = v;
                    out_max[a] = k;
                }
            }
        }
    }

    let base = blocks.len() * 4;
    for (t, &[x, y, z]) in tail.iter().enumerate() {
        let k = base + t;
        let sum = x + y;
        let diff = x - y;
        let p = [x, y, z, sum + z, sum - z, diff + z, z - diff];
        for a in 0..7 {
            if p[a] < min_v[a] {
                min_v[a] = p[a];
                out_min[a] = k;
            }
            if p[a] > max_v[a] {
                max_v[a] = p[a];
                out_max[a] = k;
            }
        }
    }

    let mut out = [0usize; 14];
    for a in 0..7 {
        out[a * 2] = out_min[a];
        out[a * 2 + 1] = out_max[a];
    }
    out
}

/// NEON Ritter sphere refinement pass using direct `vld3q_f32` deinterleaving loads.
/// Returns the number of points processed (a multiple of 4).
pub fn ritter_refine_neon(
    points: &[[f32; 3]],
    center: &mut Vec3,
    radius: &mut f32,
    radius_sq: &mut f32,
) -> usize {
    let (blocks, _) = points.as_chunks::<4>();
    // SAFETY: NEON is mandatory on aarch64; each `block` is 12 contiguous f32s.
    unsafe {
        let mut vcx = vdupq_n_f32(center.x);
        let mut vcy = vdupq_n_f32(center.y);
        let mut vcz = vdupq_n_f32(center.z);
        let mut vr2 = vdupq_n_f32(*radius_sq);
        for block in blocks {
            let float32x4x3_t(vx, vy, vz) = vld3q_f32(block.as_ptr().cast());
            let dx = vsubq_f32(vx, vcx);
            let dy = vsubq_f32(vy, vcy);
            let dz = vsubq_f32(vz, vcz);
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
                        let step = (new_r - *radius) * rcp_nr_f32(dist);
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

/// Maximum squared distance from `center` over `points` using ARM64 NEON `vld3q_f32`.
/// Preserves unfused `(dx*dx + dy*dy) + dz*dz` rounding order and NaN-ignoring semantics.
pub fn max_distance_sq_neon(points: &[[f32; 3]], center: Vec3, lower: f32) -> f32 {
    if lower.is_nan() {
        return lower;
    }
    let (blocks, tail) = points.as_chunks::<4>();
    // SAFETY: NEON is mandatory on aarch64; each `block` is 12 contiguous f32s.
    let mut max = unsafe {
        let cx = vdupq_n_f32(center.x);
        let cy = vdupq_n_f32(center.y);
        let cz = vdupq_n_f32(center.z);
        let mut high = vdupq_n_f32(lower);
        for block in blocks {
            let float32x4x3_t(x, y, z) = vld3q_f32(block.as_ptr().cast());
            let dx = vsubq_f32(x, cx);
            let dy = vsubq_f32(y, cy);
            let dz = vsubq_f32(z, cz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            high = vmaxnmq_f32(high, d2);
        }
        vmaxnmvq_f32(high)
    };
    for &p in tail {
        let d = Vec3::from(p).distance_squared(center);
        if d > max {
            max = d;
        }
    }
    max
}
