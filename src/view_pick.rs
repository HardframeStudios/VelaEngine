//! Ray picking for [`RenderList`]: 4-wide SIMD cluster AABB slab batch culling,
//! watertight 4-wide SIMD mesh picking (reporting original source
//! triangle indices even on clustered/virtualized geometries), and analytical
//! sphere-cloud picking.

use crate::{scene::Object, simd, view::RenderList};
use glam::{Vec2, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub object: Object,
    /// Instance index (position in [`RenderList::instances`] / [`RenderList::cloud_instances`],
    /// or per-[`crate::three::InstancedMesh`] instance index in [`crate::three::Raycaster::intersect_scene`]).
    pub instance: usize,
    /// Original triangle index in the source geometry (remapped through
    /// [`crate::clusters::Clusters::source_triangles`] when clustered/virtualized),
    /// or sphere index for [`crate::cloud::SphereCloud`] hits.
    pub triangle: usize,
    /// Triangle index into the rendered `batch.geometry.indices().as_chunks::<3>().0`
    /// (equals `triangle` for non-clustered meshes and clouds).
    pub raw_triangle: usize,
    pub position: Vec3,
    pub barycentric: Vec3,
    /// `Some((world_center, world_radius))` when this hit struck a [`crate::cloud::SphereCloud`] primitive.
    pub cloud_sphere: Option<(Vec3, f32)>,
}

/// Slab test of the ray `p + t·d`, `t` in `[0, far]`, against a centered box of half size `h`.
#[inline]
pub fn intersects(p: Vec3, d: Vec3, h: Vec3, mut far: f32) -> bool {
    let mut near = 0_f32;
    for i in 0..3 {
        if d[i] == 0. {
            if p[i].abs() > h[i] {
                return false;
            }
            continue;
        }
        let inv = simd::rcp_nr_f32(d[i]);
        let a = (-h[i] - p[i]) * inv;
        let b = (h[i] - p[i]) * inv;
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far * (1. + 8. * f32::EPSILON) {
            return false;
        }
    }
    true
}

/// Order one slab pair `(a, b)` cleanly even when an axis-aligned ray lies on a slab face
/// (`0.0 * ±Inf = NaN`), which maps to the full `(-Inf, +Inf)` interval.
#[inline]
pub fn slab_minmax(a: f32, b: f32) -> (f32, f32) {
    if a.is_nan() || b.is_nan() {
        (f32::NEG_INFINITY, f32::INFINITY)
    } else if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Slab test using a hoisted reciprocal direction `inv_d = [1/dx, 1/dy, 1/dz]`.
/// IEEE-754 exact for axis-aligned rays (`±Inf` reciprocals, including rays lying on a slab face).
#[inline]
pub fn intersects_inv(p: Vec3, inv_d: [f32; 3], h: Vec3, far: f32) -> bool {
    let (x0, x1) = slab_minmax((-h.x - p.x) * inv_d[0], (h.x - p.x) * inv_d[0]);
    let (y0, y1) = slab_minmax((-h.y - p.y) * inv_d[1], (h.y - p.y) * inv_d[1]);
    let (z0, z1) = slab_minmax((-h.z - p.z) * inv_d[2], (h.z - p.z) * inv_d[2]);
    let near = 0.0_f32.max(x0).max(y0).max(z0);
    let tmax = far.min(x1).min(y1).min(z1);
    near <= tmax * (1. + 8. * f32::EPSILON)
}

/// 4-wide SIMD slab test of one ray `(origin, inv_d, [0, far])` against four cluster AABBs
/// starting at `offset` in `boxes`. Incomplete packets return an empty mask.
/// Returns a 4-bit mask where bit `j` is set iff box `offset + j` intersects the ray segment.
#[inline]
pub fn ray_boxes_x4(
    origin: Vec3,
    inv_d: [f32; 3],
    far: f32,
    boxes: simd::Boxes<'_>,
    offset: usize,
) -> u8 {
    // len is the shortest of the six SoA streams. Check before pointer arithmetic.
    if boxes.len().saturating_sub(offset) < 4 {
        return 0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; checked above: `offset + 4 <= boxes.len()`.
        unsafe {
            use core::arch::aarch64::{
                vaddq_f32, vaddvq_u32, vandq_u32, vcleq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32,
                vmaxnmq_f32, vmaxq_f32, vminnmq_f32, vminq_f32, vmulq_f32, vsubq_f32,
            };
            const BITS: [u32; 4] = [1, 2, 4, 8];
            let cx = vld1q_f32(boxes.cx.as_ptr().add(offset));
            let cy = vld1q_f32(boxes.cy.as_ptr().add(offset));
            let cz = vld1q_f32(boxes.cz.as_ptr().add(offset));
            let hx = vld1q_f32(boxes.hx.as_ptr().add(offset));
            let hy = vld1q_f32(boxes.hy.as_ptr().add(offset));
            let hz = vld1q_f32(boxes.hz.as_ptr().add(offset));

            let ox = vdupq_n_f32(origin.x);
            let oy = vdupq_n_f32(origin.y);
            let oz = vdupq_n_f32(origin.z);
            let ix = vdupq_n_f32(inv_d[0]);
            let iy = vdupq_n_f32(inv_d[1]);
            let iz = vdupq_n_f32(inv_d[2]);

            let x0 = vmulq_f32(vsubq_f32(vsubq_f32(cx, hx), ox), ix);
            let x1 = vmulq_f32(vsubq_f32(vaddq_f32(cx, hx), ox), ix);
            let y0 = vmulq_f32(vsubq_f32(vsubq_f32(cy, hy), oy), iy);
            let y1 = vmulq_f32(vsubq_f32(vaddq_f32(cy, hy), oy), iy);
            let z0 = vmulq_f32(vsubq_f32(vsubq_f32(cz, hz), oz), iz);
            let z1 = vmulq_f32(vsubq_f32(vaddq_f32(cz, hz), oz), iz);

            // ARMv8 `vminq`/`vmaxq` propagate NaN (`0.0 * Inf` when an axis-aligned ray lies
            // on a slab face), while `vmaxnmq`/`vminnmq` prefer the finite `0.0`/`far` bound.
            let near = vmaxnmq_f32(
                vmaxnmq_f32(vdupq_n_f32(0.0), vminq_f32(x0, x1)),
                vmaxnmq_f32(vminq_f32(y0, y1), vminq_f32(z0, z1)),
            );
            let tmax = vminnmq_f32(
                vminnmq_f32(vdupq_n_f32(far), vmaxq_f32(x0, x1)),
                vminnmq_f32(vmaxq_f32(y0, y1), vmaxq_f32(z0, z1)),
            );
            let ok = vcleq_f32(near, vmulq_f32(tmax, vdupq_n_f32(1.0 + 8.0 * f32::EPSILON)));
            vaddvq_u32(vandq_u32(ok, vld1q_u32(BITS.as_ptr()))) as u8
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; checked above: `offset + 4 <= boxes.len()`.
        unsafe {
            use core::arch::x86_64::{
                _mm_add_ps, _mm_cmple_ps, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movemask_ps,
                _mm_mul_ps, _mm_set1_ps, _mm_sub_ps,
            };
            let cx = _mm_loadu_ps(boxes.cx.as_ptr().add(offset));
            let cy = _mm_loadu_ps(boxes.cy.as_ptr().add(offset));
            let cz = _mm_loadu_ps(boxes.cz.as_ptr().add(offset));
            let hx = _mm_loadu_ps(boxes.hx.as_ptr().add(offset));
            let hy = _mm_loadu_ps(boxes.hy.as_ptr().add(offset));
            let hz = _mm_loadu_ps(boxes.hz.as_ptr().add(offset));

            let ox = _mm_set1_ps(origin.x);
            let oy = _mm_set1_ps(origin.y);
            let oz = _mm_set1_ps(origin.z);
            let ix = _mm_set1_ps(inv_d[0]);
            let iy = _mm_set1_ps(inv_d[1]);
            let iz = _mm_set1_ps(inv_d[2]);

            let x0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cx, hx), ox), ix);
            let x1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cx, hx), ox), ix);
            let y0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cy, hy), oy), iy);
            let y1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cy, hy), oy), iy);
            let z0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cz, hz), oz), iz);
            let z1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cz, hz), oz), iz);

            // Map NaN (`0.0 * Inf` on an exact slab face) to `-Inf` for min and `+Inf` for max
            // via SSE2's second-operand NaN rule (`max(NaN, -Inf) = -Inf`, `min(NaN, +Inf) = +Inf`).
            let neg_inf = _mm_set1_ps(f32::NEG_INFINITY);
            let pos_inf = _mm_set1_ps(f32::INFINITY);
            let xl = _mm_min_ps(_mm_max_ps(x0, neg_inf), _mm_max_ps(x1, neg_inf));
            let yl = _mm_min_ps(_mm_max_ps(y0, neg_inf), _mm_max_ps(y1, neg_inf));
            let zl = _mm_min_ps(_mm_max_ps(z0, neg_inf), _mm_max_ps(z1, neg_inf));
            let xh = _mm_max_ps(_mm_min_ps(x0, pos_inf), _mm_min_ps(x1, pos_inf));
            let yh = _mm_max_ps(_mm_min_ps(y0, pos_inf), _mm_min_ps(y1, pos_inf));
            let zh = _mm_max_ps(_mm_min_ps(z0, pos_inf), _mm_min_ps(z1, pos_inf));
            let near = _mm_max_ps(_mm_max_ps(_mm_set1_ps(0.0), xl), _mm_max_ps(yl, zl));
            let tmax = _mm_min_ps(_mm_min_ps(_mm_set1_ps(far), xh), _mm_min_ps(yh, zh));
            _mm_movemask_ps(_mm_cmple_ps(
                near,
                _mm_mul_ps(tmax, _mm_set1_ps(1.0 + 8.0 * f32::EPSILON)),
            )) as u8
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; checked above: `offset + 4 <= boxes.len()`.
        unsafe {
            use core::arch::wasm32::{
                f32x4_add, f32x4_le, f32x4_max, f32x4_min, f32x4_mul, f32x4_splat, f32x4_sub,
                i32x4_bitmask, v128_load,
            };
            let cx = v128_load(boxes.cx.as_ptr().add(offset).cast());
            let cy = v128_load(boxes.cy.as_ptr().add(offset).cast());
            let cz = v128_load(boxes.cz.as_ptr().add(offset).cast());
            let hx = v128_load(boxes.hx.as_ptr().add(offset).cast());
            let hy = v128_load(boxes.hy.as_ptr().add(offset).cast());
            let hz = v128_load(boxes.hz.as_ptr().add(offset).cast());

            let ox = f32x4_splat(origin.x);
            let oy = f32x4_splat(origin.y);
            let oz = f32x4_splat(origin.z);
            let ix = f32x4_splat(inv_d[0]);
            let iy = f32x4_splat(inv_d[1]);
            let iz = f32x4_splat(inv_d[2]);

            let x0 = f32x4_mul(f32x4_sub(f32x4_sub(cx, hx), ox), ix);
            let x1 = f32x4_mul(f32x4_sub(f32x4_add(cx, hx), ox), ix);
            let y0 = f32x4_mul(f32x4_sub(f32x4_sub(cy, hy), oy), iy);
            let y1 = f32x4_mul(f32x4_sub(f32x4_add(cy, hy), oy), iy);
            let z0 = f32x4_mul(f32x4_sub(f32x4_sub(cz, hz), oz), iz);
            let z1 = f32x4_mul(f32x4_sub(f32x4_add(cz, hz), oz), iz);

            // pmin/pmax keep the first operand on unordered comparisons. Fold each
            // slab into a finite bound so a parallel face ignores only its own axis.
            use core::arch::wasm32::{f32x4_pmax, f32x4_pmin};
            let near = f32x4_pmax(f32x4_splat(0.0), f32x4_min(x0, x1));
            let near = f32x4_pmax(near, f32x4_min(y0, y1));
            let near = f32x4_pmax(near, f32x4_min(z0, z1));
            let tmax = f32x4_pmin(f32x4_splat(far), f32x4_max(x0, x1));
            let tmax = f32x4_pmin(tmax, f32x4_max(y0, y1));
            let tmax = f32x4_pmin(tmax, f32x4_max(z0, z1));
            i32x4_bitmask(f32x4_le(
                near,
                f32x4_mul(tmax, f32x4_splat(1.0 + 8.0 * f32::EPSILON)),
            )) as u8
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut mask = 0u8;
        for lane in 0..4 {
            let ci = offset + lane;
            let c = Vec3::from(boxes.center(ci));
            let h = Vec3::from(boxes.half(ci));
            if intersects_inv(origin - c, inv_d, h, far) {
                mask |= 1 << lane;
            }
        }
        mask
    }
}

/// Local and world ray context for triangle picking.
#[derive(Clone, Copy, Debug)]
pub struct PickRay {
    pub local_origin: Vec3,
    pub local_dir: Vec3,
    pub world_start: Vec3,
    pub world_ray: Vec3,
    pub object: Object,
    pub instance: usize,
}

/// [`pick_triangles_mapped`] for one triangle.
#[inline]
pub fn pick_triangle_scalar(
    vertices: &[crate::geometry::Vertex],
    ids: [u32; 3],
    raw_triangle: usize,
    source_triangles: Option<&[u32]>,
    ray: PickRay,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    pick_triangles_mapped(
        vertices,
        &[ids],
        raw_triangle,
        source_triangles,
        ray,
        best,
        hit,
    );
}

/// Packed SoA vertex/edge packet for 4 triangles tested simultaneously against one ray.
pub struct TriPacket4 {
    pub ax: [f32; 4],
    pub ay: [f32; 4],
    pub az: [f32; 4],
    pub e1x: [f32; 4],
    pub e1y: [f32; 4],
    pub e1z: [f32; 4],
    pub e2x: [f32; 4],
    pub e2y: [f32; 4],
    pub e2z: [f32; 4],
}

/// 4-wide division-free SIMD Möller–Trumbore candidate pre-filter (0 divisions on misses).
///
/// Uses sign-bit XOR on `(det, u_num, v_num, t_num)` for branchless two-sided testing with a
/// tiny conservative `1e-5 * |det|` guard so exact scalar verification never misses a hit.
#[inline]
pub fn filter_triangles_x4(o: Vec3, d: Vec3, best: f32, p: &TriPacket4) -> u8 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; every array in `TriPacket4` has length 4.
        unsafe {
            use core::arch::aarch64::{
                vaddq_f32, vaddvq_u32, vandq_u32, vcgeq_f32, vcgtq_f32, vcleq_f32, vdupq_n_f32,
                vdupq_n_u32, veorq_u32, vfmaq_f32, vld1q_f32, vld1q_u32, vmaxvq_u32, vmulq_f32,
                vnegq_f32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vsubq_f32,
            };
            const BITS: [u32; 4] = [1, 2, 4, 8];
            let (ox, oy, oz) = (vdupq_n_f32(o.x), vdupq_n_f32(o.y), vdupq_n_f32(o.z));
            let (dx, dy, dz) = (vdupq_n_f32(d.x), vdupq_n_f32(d.y), vdupq_n_f32(d.z));

            let e1x = vld1q_f32(p.e1x.as_ptr());
            let e1y = vld1q_f32(p.e1y.as_ptr());
            let e1z = vld1q_f32(p.e1z.as_ptr());
            let e2x = vld1q_f32(p.e2x.as_ptr());
            let e2y = vld1q_f32(p.e2y.as_ptr());
            let e2z = vld1q_f32(p.e2z.as_ptr());

            // Match Vec3::cross and Vec3::dot exactly. Fusing products before
            // cancellation can shift an edge hit by much more than the guard.
            let dot = |ax, bx, ay, by, az, bz| {
                vaddq_f32(
                    vaddq_f32(vmulq_f32(ax, bx), vmulq_f32(ay, by)),
                    vmulq_f32(az, bz),
                )
            };
            let hx = vsubq_f32(vmulq_f32(dy, e2z), vmulq_f32(dz, e2y));
            let hy = vsubq_f32(vmulq_f32(dz, e2x), vmulq_f32(dx, e2z));
            let hz = vsubq_f32(vmulq_f32(dx, e2y), vmulq_f32(dy, e2x));

            let det = dot(e1x, hx, e1y, hy, e1z, hz);
            let sign = vandq_u32(vreinterpretq_u32_f32(det), vdupq_n_u32(0x8000_0000));
            let abs_det = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(det), sign));
            let eps = vmulq_f32(abs_det, vdupq_n_f32(1e-5));
            let neg_eps = vnegq_f32(eps);

            let sx = vsubq_f32(ox, vld1q_f32(p.ax.as_ptr()));
            let sy = vsubq_f32(oy, vld1q_f32(p.ay.as_ptr()));
            let sz = vsubq_f32(oz, vld1q_f32(p.az.as_ptr()));
            let u_raw = dot(sx, hx, sy, hy, sz, hz);
            let su = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(u_raw), sign));

            let ok_det = vcgtq_f32(abs_det, vdupq_n_f32(0.0));
            let ok_u = vandq_u32(
                vcgeq_f32(su, neg_eps),
                vcleq_f32(su, vaddq_f32(abs_det, eps)),
            );
            let mask_u = vandq_u32(ok_det, ok_u);
            if vmaxvq_u32(mask_u) == 0 {
                return 0;
            }

            let qx = vsubq_f32(vmulq_f32(sy, e1z), vmulq_f32(sz, e1y));
            let qy = vsubq_f32(vmulq_f32(sz, e1x), vmulq_f32(sx, e1z));
            let qz = vsubq_f32(vmulq_f32(sx, e1y), vmulq_f32(sy, e1x));

            let v_raw = dot(dx, qx, dy, qy, dz, qz);
            let sv = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_raw), sign));
            let t_raw = dot(e2x, qx, e2y, qy, e2z, qz);
            let st = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(t_raw), sign));

            let ok_v = vandq_u32(
                vcgeq_f32(sv, neg_eps),
                vcleq_f32(vaddq_f32(su, sv), vaddq_f32(abs_det, eps)),
            );
            let ok_t = vandq_u32(
                vcgeq_f32(st, neg_eps),
                vcleq_f32(st, vfmaq_f32(eps, vdupq_n_f32(best), abs_det)),
            );
            let ok = vandq_u32(mask_u, vandq_u32(ok_v, ok_t));
            vaddvq_u32(vandq_u32(ok, vld1q_u32(BITS.as_ptr()))) as u8
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; every array in `TriPacket4` has length 4.
        unsafe {
            use core::arch::x86_64::{
                _mm_add_ps, _mm_and_ps, _mm_cmpge_ps, _mm_cmpgt_ps, _mm_cmple_ps, _mm_loadu_ps,
                _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps, _mm_sub_ps, _mm_xor_ps,
            };
            let (ox, oy, oz) = (_mm_set1_ps(o.x), _mm_set1_ps(o.y), _mm_set1_ps(o.z));
            let (dx, dy, dz) = (_mm_set1_ps(d.x), _mm_set1_ps(d.y), _mm_set1_ps(d.z));

            let e1x = _mm_loadu_ps(p.e1x.as_ptr());
            let e1y = _mm_loadu_ps(p.e1y.as_ptr());
            let e1z = _mm_loadu_ps(p.e1z.as_ptr());
            let e2x = _mm_loadu_ps(p.e2x.as_ptr());
            let e2y = _mm_loadu_ps(p.e2y.as_ptr());
            let e2z = _mm_loadu_ps(p.e2z.as_ptr());

            let hx = _mm_sub_ps(_mm_mul_ps(dy, e2z), _mm_mul_ps(dz, e2y));
            let hy = _mm_sub_ps(_mm_mul_ps(dz, e2x), _mm_mul_ps(dx, e2z));
            let hz = _mm_sub_ps(_mm_mul_ps(dx, e2y), _mm_mul_ps(dy, e2x));

            let det = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(e1x, hx), _mm_mul_ps(e1y, hy)),
                _mm_mul_ps(e1z, hz),
            );
            let sign_bit = _mm_set1_ps(-0.0);
            let sign = _mm_and_ps(det, sign_bit);
            let abs_det = _mm_xor_ps(det, sign);
            let eps = _mm_mul_ps(abs_det, _mm_set1_ps(1e-5));
            let neg_eps = _mm_xor_ps(eps, sign_bit);

            let sx = _mm_sub_ps(ox, _mm_loadu_ps(p.ax.as_ptr()));
            let sy = _mm_sub_ps(oy, _mm_loadu_ps(p.ay.as_ptr()));
            let sz = _mm_sub_ps(oz, _mm_loadu_ps(p.az.as_ptr()));
            let u_raw = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(sx, hx), _mm_mul_ps(sy, hy)),
                _mm_mul_ps(sz, hz),
            );
            let su = _mm_xor_ps(u_raw, sign);

            let ok_u = _mm_and_ps(
                _mm_cmpgt_ps(abs_det, _mm_set1_ps(0.0)),
                _mm_and_ps(
                    _mm_cmpge_ps(su, neg_eps),
                    _mm_cmple_ps(su, _mm_add_ps(abs_det, eps)),
                ),
            );
            if _mm_movemask_ps(ok_u) == 0 {
                return 0;
            }

            let qx = _mm_sub_ps(_mm_mul_ps(sy, e1z), _mm_mul_ps(sz, e1y));
            let qy = _mm_sub_ps(_mm_mul_ps(sz, e1x), _mm_mul_ps(sx, e1z));
            let qz = _mm_sub_ps(_mm_mul_ps(sx, e1y), _mm_mul_ps(sy, e1x));

            let v_raw = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, qx), _mm_mul_ps(dy, qy)),
                _mm_mul_ps(dz, qz),
            );
            let sv = _mm_xor_ps(v_raw, sign);
            let t_raw = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(e2x, qx), _mm_mul_ps(e2y, qy)),
                _mm_mul_ps(e2z, qz),
            );
            let st = _mm_xor_ps(t_raw, sign);

            let ok_v = _mm_and_ps(
                _mm_cmpge_ps(sv, neg_eps),
                _mm_cmple_ps(_mm_add_ps(su, sv), _mm_add_ps(abs_det, eps)),
            );
            let ok_t = _mm_and_ps(
                _mm_cmpge_ps(st, neg_eps),
                _mm_cmple_ps(st, _mm_add_ps(_mm_mul_ps(_mm_set1_ps(best), abs_det), eps)),
            );
            _mm_movemask_ps(_mm_and_ps(ok_u, _mm_and_ps(ok_v, ok_t))) as u8
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; every array in `TriPacket4` has length 4.
        unsafe {
            use core::arch::wasm32::{
                f32x4_add, f32x4_ge, f32x4_gt, f32x4_le, f32x4_mul, f32x4_neg, f32x4_splat,
                f32x4_sub, i32x4_bitmask, u32x4_splat, v128_and, v128_load, v128_xor,
            };
            let (ox, oy, oz) = (f32x4_splat(o.x), f32x4_splat(o.y), f32x4_splat(o.z));
            let (dx, dy, dz) = (f32x4_splat(d.x), f32x4_splat(d.y), f32x4_splat(d.z));

            let e1x = v128_load(p.e1x.as_ptr().cast());
            let e1y = v128_load(p.e1y.as_ptr().cast());
            let e1z = v128_load(p.e1z.as_ptr().cast());
            let e2x = v128_load(p.e2x.as_ptr().cast());
            let e2y = v128_load(p.e2y.as_ptr().cast());
            let e2z = v128_load(p.e2z.as_ptr().cast());

            let hx = f32x4_sub(f32x4_mul(dy, e2z), f32x4_mul(dz, e2y));
            let hy = f32x4_sub(f32x4_mul(dz, e2x), f32x4_mul(dx, e2z));
            let hz = f32x4_sub(f32x4_mul(dx, e2y), f32x4_mul(dy, e2x));

            let det = f32x4_add(
                f32x4_add(f32x4_mul(e1x, hx), f32x4_mul(e1y, hy)),
                f32x4_mul(e1z, hz),
            );
            let sign = v128_and(det, u32x4_splat(0x8000_0000));
            let abs_det = v128_xor(det, sign);
            let eps = f32x4_mul(abs_det, f32x4_splat(1e-5));
            let neg_eps = f32x4_neg(eps);

            let sx = f32x4_sub(ox, v128_load(p.ax.as_ptr().cast()));
            let sy = f32x4_sub(oy, v128_load(p.ay.as_ptr().cast()));
            let sz = f32x4_sub(oz, v128_load(p.az.as_ptr().cast()));
            let u_raw = f32x4_add(
                f32x4_add(f32x4_mul(sx, hx), f32x4_mul(sy, hy)),
                f32x4_mul(sz, hz),
            );
            let su = v128_xor(u_raw, sign);

            let ok_u = v128_and(
                f32x4_gt(abs_det, f32x4_splat(0.0)),
                v128_and(f32x4_ge(su, neg_eps), f32x4_le(su, f32x4_add(abs_det, eps))),
            );
            if i32x4_bitmask(ok_u) == 0 {
                return 0;
            }

            let qx = f32x4_sub(f32x4_mul(sy, e1z), f32x4_mul(sz, e1y));
            let qy = f32x4_sub(f32x4_mul(sz, e1x), f32x4_mul(sx, e1z));
            let qz = f32x4_sub(f32x4_mul(sx, e1y), f32x4_mul(sy, e1x));

            let v_raw = f32x4_add(
                f32x4_add(f32x4_mul(dx, qx), f32x4_mul(dy, qy)),
                f32x4_mul(dz, qz),
            );
            let sv = v128_xor(v_raw, sign);
            let t_raw = f32x4_add(
                f32x4_add(f32x4_mul(e2x, qx), f32x4_mul(e2y, qy)),
                f32x4_mul(e2z, qz),
            );
            let st = v128_xor(t_raw, sign);

            let ok_v = v128_and(
                f32x4_ge(sv, neg_eps),
                f32x4_le(f32x4_add(su, sv), f32x4_add(abs_det, eps)),
            );
            let ok_t = v128_and(
                f32x4_ge(st, neg_eps),
                f32x4_le(st, f32x4_add(f32x4_mul(f32x4_splat(best), abs_det), eps)),
            );
            i32x4_bitmask(v128_and(ok_u, v128_and(ok_v, ok_t))) as u8
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = (o, d, best, p);
        0x0F
    }
}

/// X, Y and Z of four points, one vector each.
#[inline]
pub fn axes(points: [Vec4; 4]) -> [Vec4; 3] {
    // glam transposes lane by lane through memory here, slower than the whole ray test.
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vzip1q_f32, vzip2q_f32};
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let [a, b, c, d] = points.map(Into::into);
            let (ac, bd) = (vzip1q_f32(a, c), vzip1q_f32(b, d));
            let z = vzip1q_f32(vzip2q_f32(a, c), vzip2q_f32(b, d));
            [vzip1q_f32(ac, bd), vzip2q_f32(ac, bd), z].map(Vec4::from)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let [a, b, c, d] = points;
        let p = glam::Mat4::from_cols(a, b, c, d).transpose();
        [p.x_axis, p.y_axis, p.z_axis]
    }
}

/// Test a contiguous slice of triangles against a ray, see [`pick_triangles_mapped`].
#[inline]
pub fn pick_triangles(
    vertices: &[crate::geometry::Vertex],
    triangles: &[[u32; 3]],
    base_triangle: usize,
    ray: PickRay,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    pick_triangles_mapped(vertices, triangles, base_triangle, None, ray, best, hit);
}

/// Same as [`pick_triangles`], optionally remapping [`Hit::triangle`] through `source_triangles`.
///
/// Watertight: triangles that share an edge see it with the same rounding, so a ray through the
/// edge hits one of them (Woop, Benthin, Wald: "Watertight Ray/Triangle Intersection").
#[inline]
pub fn pick_triangles_mapped(
    vertices: &[crate::geometry::Vertex],
    triangles: &[[u32; 3]],
    base_triangle: usize,
    source_triangles: Option<&[u32]>,
    ray: PickRay,
    best: &mut f32,
    hit: &mut Option<Hit>,
) {
    // Shear space in which the ray is the Z axis: the longest axis of the direction becomes Z.
    let (o, d) = (ray.local_origin, ray.local_dir);
    let z = d.abs().max_position();
    let (x, y) = ((z + 1) % 3, (z + 2) % 3);
    let inv = 1. / d[z];
    let [ox, oy, oz] = [o[x], o[y], o[z]].map(Vec4::splat);
    let [sx, sy, sz] = [d[x] * inv, d[y] * inv, inv].map(Vec4::splat);
    let (packets, rest) = triangles.as_chunks::<4>();
    // Triangles without an area fill the last packet: nothing hits them.
    let mut tail = [[0; 3]; 4];
    tail[..rest.len()].copy_from_slice(rest);
    let tail = (!rest.is_empty()).then_some(&tail);
    for (packet, ids) in packets.iter().chain(tail).enumerate() {
        let corner = |k: usize| {
            let p = axes(ids.map(|ids| {
                // The fourth lane is only there to load a vertex at once.
                let v = &vertices[ids[k] as usize];
                let [x, y, z] = v.position;
                Vec4::new(x, y, z, v.normal[0])
            }));
            let depth = p[z] - oz;
            (p[x] - ox - sx * depth, p[y] - oy - sy * depth, depth)
        };
        let ((ax, ay, az), (bx, by, bz), (cx, cy, cz)) = (corner(0), corner(1), corner(2));
        // Twice the signed areas between the ray and each edge: weights of the opposite corners.
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        let det = u + v + w;
        let inside = u.min(v).min(w).cmpge(Vec4::ZERO) | u.max(v).max(w).cmple(Vec4::ZERO);
        let mut mask = (inside & det.cmpne(Vec4::ZERO)).bitmask();
        if mask == 0 {
            continue;
        }
        let inv_det = det.recip();
        let t = ((u * az + v * bz + w * cz) * sz * inv_det).to_array();
        let (v, w) = ((v * inv_det).to_array(), (w * inv_det).to_array());
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let t = t[lane];
            if !(t >= 0. && t < *best) {
                continue;
            }
            *best = t;
            let raw_triangle = base_triangle + packet * 4 + lane;
            let weights = Vec3::new(1. - v[lane] - w[lane], v[lane], w[lane]).max(Vec3::ZERO);
            *hit = Some(Hit {
                object: ray.object,
                instance: ray.instance,
                triangle: source_triangles
                    .and_then(|map| map.get(raw_triangle).copied())
                    .map_or(raw_triangle, |orig| orig as usize),
                raw_triangle,
                position: ray.world_start + t * ray.world_ray,
                barycentric: weights / weights.element_sum(),
                cloud_sphere: None,
            });
        }
    }
}

impl RenderList {
    /// Map a draw-list `draw_index` (such as [`Hit::instance`] returned by [`Self::pick`] or
    /// [`crate::three::Raycaster::intersect_list`]) back to its 0-based index within the owning
    /// [`crate::three::InstancedMesh::transforms`] slice (`0` for single-mesh draws).
    #[inline]
    pub fn local_instance_index(&self, draw_index: usize) -> Option<usize> {
        let row = (*self.rows.get(draw_index)? & super::lod::ROW_MASK) as usize;
        self.table.local_instance_index(row)
    }

    /// Return the quantized GPU UV phase translation for `draw_index` (matching `unpackUnorm2x16`),
    /// or `Vec2::ZERO` when unused.
    #[cfg(feature = "instance-uv-phase")]
    #[inline]
    pub fn uv_phase_at(&self, draw_index: usize) -> glam::Vec2 {
        let Some(&packed_row) = self.rows.get(draw_index) else {
            return glam::Vec2::ZERO;
        };
        let row = (packed_row & super::lod::ROW_MASK) as usize;
        self.table.uv_phase_at(row)
    }

    /// Exact two-sided triangle and analytical sphere picking in normalized device
    /// coordinates (Y up). The ray is clipped to the camera range and uses the selected LOD.
    /// Clustered geometries prune ray tests against cluster AABBs in local space via 4-wide SIMD
    /// and remap [`Hit::triangle`] back to the original source triangle index.
    pub fn pick(&self, ndc: Vec2) -> Option<Hit> {
        if !ndc.is_finite()
            || ndc.abs().max_element() > 1.
            || (self.objects.is_empty() && !self.has_clouds())
        {
            return None;
        }
        let inverse = self.clip.inverse();
        let start = inverse.project_point3(ndc.extend(1.));
        let ray = inverse.project_point3(ndc.extend(0.)) - start;
        let mut best = 1.;
        let mut hit = None;
        let inv_ray = [1.0 / ray.x, 1.0 / ray.y, 1.0 / ray.z];
        let use_table_boxes = !self.rows.is_empty() && !self.table.is_empty();
        let table_boxes = self.table.boxes();
        for b in &self.batches {
            for index in b.instances.clone() {
                let draw_idx = index as usize;
                if use_table_boxes {
                    let row = (self.rows[draw_idx] & super::lod::ROW_MASK) as usize;
                    if row < table_boxes.len() {
                        let c = Vec3::from(table_boxes.center(row));
                        let h = Vec3::from(table_boxes.half(row));
                        if !intersects_inv(start - c, inv_ray, h, best) {
                            continue;
                        }
                    }
                }
                let Some(inst) = self.instance_at(draw_idx) else {
                    continue;
                };
                crate::three::raycast_geometry(
                    &b.geometry,
                    inst.world(),
                    (self.objects[draw_idx], draw_idx),
                    start,
                    ray,
                    &mut best,
                    &mut hit,
                );
            }
        }
        #[cfg(feature = "clouds")]
        for b in &self.cloud_batches {
            for index in b.instances.clone() {
                crate::three::raycast_cloud_inst(
                    &b.cloud.data,
                    self.cloud_instances[index as usize],
                    (self.cloud_objects[index as usize], index as usize),
                    start,
                    ray,
                    &mut best,
                    &mut hit,
                );
            }
        }
        hit
    }
}
