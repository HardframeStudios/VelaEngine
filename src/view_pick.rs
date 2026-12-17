//! Ray picking for [`RenderList`]: 4-wide SIMD cluster AABB slab batch culling,
//! division-free 4-wide SIMD Möller–Trumbore mesh picking (reporting original source
//! triangle indices even on clustered/virtualized geometries), and analytical
//! sphere-cloud picking.

use crate::{cloud, scene::Object, simd, view::RenderList};
use glam::{Vec2, Vec3};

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

/// Slab test using a hoisted reciprocal direction `inv_d` (caller guarantees non-zero `d`).
#[inline]
pub fn intersects_inv(p: Vec3, inv_d: [f32; 3], h: Vec3, far: f32) -> bool {
    let ax = (-h.x - p.x) * inv_d[0];
    let bx = (h.x - p.x) * inv_d[0];
    let ay = (-h.y - p.y) * inv_d[1];
    let by = (h.y - p.y) * inv_d[1];
    let az = (-h.z - p.z) * inv_d[2];
    let bz = (h.z - p.z) * inv_d[2];
    let near = 0.0_f32.max(ax.min(bx)).max(ay.min(by)).max(az.min(bz));
    let tmax = far.min(ax.max(bx)).min(ay.max(by)).min(az.max(bz));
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
                vmaxq_f32, vminq_f32, vmulq_f32, vsubq_f32,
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

            let near = vmaxq_f32(
                vmaxq_f32(vdupq_n_f32(0.0), vminq_f32(x0, x1)),
                vmaxq_f32(vminq_f32(y0, y1), vminq_f32(z0, z1)),
            );
            let tmax = vminq_f32(
                vminq_f32(vdupq_n_f32(far), vmaxq_f32(x0, x1)),
                vminq_f32(vmaxq_f32(y0, y1), vmaxq_f32(z0, z1)),
            );
            let ok = vcleq_f32(near, tmax);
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

            let near = _mm_max_ps(
                _mm_max_ps(_mm_set1_ps(0.0), _mm_min_ps(x0, x1)),
                _mm_max_ps(_mm_min_ps(y0, y1), _mm_min_ps(z0, z1)),
            );
            let tmax = _mm_min_ps(
                _mm_min_ps(_mm_set1_ps(far), _mm_max_ps(x0, x1)),
                _mm_min_ps(_mm_max_ps(y0, y1), _mm_max_ps(z0, z1)),
            );
            _mm_movemask_ps(_mm_cmple_ps(near, tmax)) as u8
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

            let near = f32x4_max(
                f32x4_max(f32x4_splat(0.0), f32x4_min(x0, x1)),
                f32x4_max(f32x4_min(y0, y1), f32x4_min(z0, z1)),
            );
            let tmax = f32x4_min(
                f32x4_min(f32x4_splat(far), f32x4_max(x0, x1)),
                f32x4_min(f32x4_max(y0, y1), f32x4_max(z0, z1)),
            );
            i32x4_bitmask(f32x4_le(near, tmax)) as u8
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

/// Exact scalar two-sided Möller–Trumbore test for one triangle.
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
    let (o, d) = (ray.local_origin, ray.local_dir);
    let [a, b, c] = ids.map(|i| Vec3::from(vertices[i as usize].position));
    let (e1, e2) = (b - a, c - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det == 0. {
        return;
    }
    let inv_det = 1.0 / det;
    let s = o - a;
    let u = s.dot(h) * inv_det;
    const EDGE: f32 = 8. * f32::EPSILON;
    if !(-EDGE..=1.0 + EDGE).contains(&u) {
        return;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv_det;
    if v < -EDGE || u + v > 1. + EDGE {
        return;
    }
    let t = e2.dot(q) * inv_det;
    if t >= 0. && t < *best {
        *best = t;
        let triangle = source_triangles
            .and_then(|map| map.get(raw_triangle).copied())
            .map_or(raw_triangle, |orig| orig as usize);
        *hit = Some(Hit {
            object: ray.object,
            instance: ray.instance,
            triangle,
            raw_triangle,
            position: ray.world_start + t * ray.world_ray,
            barycentric: {
                let w = Vec3::new(1. - u - v, u, v).max(Vec3::ZERO);
                w / w.element_sum()
            },
            cloud_sphere: None,
        });
    }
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
                vdupq_n_u32, veorq_u32, vld1q_f32, vld1q_u32, vmulq_f32, vnegq_f32,
                vreinterpretq_f32_u32, vreinterpretq_u32_f32, vsubq_f32,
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

            let hx = vsubq_f32(vmulq_f32(dy, e2z), vmulq_f32(dz, e2y));
            let hy = vsubq_f32(vmulq_f32(dz, e2x), vmulq_f32(dx, e2z));
            let hz = vsubq_f32(vmulq_f32(dx, e2y), vmulq_f32(dy, e2x));

            let det = vaddq_f32(
                vaddq_f32(vmulq_f32(e1x, hx), vmulq_f32(e1y, hy)),
                vmulq_f32(e1z, hz),
            );
            let sign = vandq_u32(vreinterpretq_u32_f32(det), vdupq_n_u32(0x8000_0000));
            let abs_det = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(det), sign));
            let eps = vmulq_f32(abs_det, vdupq_n_f32(1e-5));
            let neg_eps = vnegq_f32(eps);

            let sx = vsubq_f32(ox, vld1q_f32(p.ax.as_ptr()));
            let sy = vsubq_f32(oy, vld1q_f32(p.ay.as_ptr()));
            let sz = vsubq_f32(oz, vld1q_f32(p.az.as_ptr()));
            let u_raw = vaddq_f32(
                vaddq_f32(vmulq_f32(sx, hx), vmulq_f32(sy, hy)),
                vmulq_f32(sz, hz),
            );
            let su = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(u_raw), sign));

            let ok_det = vcgtq_f32(abs_det, vdupq_n_f32(0.0));
            let ok_u = vandq_u32(
                vcgeq_f32(su, neg_eps),
                vcleq_f32(su, vaddq_f32(abs_det, eps)),
            );
            let mask_u = vandq_u32(ok_det, ok_u);
            if vaddvq_u32(vandq_u32(mask_u, vld1q_u32(BITS.as_ptr()))) == 0 {
                return 0;
            }

            let qx = vsubq_f32(vmulq_f32(sy, e1z), vmulq_f32(sz, e1y));
            let qy = vsubq_f32(vmulq_f32(sz, e1x), vmulq_f32(sx, e1z));
            let qz = vsubq_f32(vmulq_f32(sx, e1y), vmulq_f32(sy, e1x));

            let v_raw = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, qx), vmulq_f32(dy, qy)),
                vmulq_f32(dz, qz),
            );
            let sv = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_raw), sign));
            let t_raw = vaddq_f32(
                vaddq_f32(vmulq_f32(e2x, qx), vmulq_f32(e2y, qy)),
                vmulq_f32(e2z, qz),
            );
            let st = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(t_raw), sign));

            let ok_v = vandq_u32(
                vcgeq_f32(sv, neg_eps),
                vcleq_f32(vaddq_f32(su, sv), vaddq_f32(abs_det, eps)),
            );
            let ok_t = vandq_u32(
                vcgeq_f32(st, neg_eps),
                vcleq_f32(st, vaddq_f32(vmulq_f32(vdupq_n_f32(best), abs_det), eps)),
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

/// Test a contiguous slice of triangles against a ray using 4-wide division-free SIMD
/// pre-filtering (0 divisions on misses) and exact scalar verification on hits.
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
    let mut offset = 0usize;
    let n = triangles.len();
    while offset + 4 <= n {
        let mut pkt = TriPacket4 {
            ax: [0.0; 4],
            ay: [0.0; 4],
            az: [0.0; 4],
            e1x: [0.0; 4],
            e1y: [0.0; 4],
            e1z: [0.0; 4],
            e2x: [0.0; 4],
            e2y: [0.0; 4],
            e2z: [0.0; 4],
        };
        for lane in 0..4 {
            let [i0, i1, i2] = triangles[offset + lane];
            let a = vertices[i0 as usize].position;
            let b = vertices[i1 as usize].position;
            let c = vertices[i2 as usize].position;
            pkt.ax[lane] = a[0];
            pkt.ay[lane] = a[1];
            pkt.az[lane] = a[2];
            pkt.e1x[lane] = b[0] - a[0];
            pkt.e1y[lane] = b[1] - a[1];
            pkt.e1z[lane] = b[2] - a[2];
            pkt.e2x[lane] = c[0] - a[0];
            pkt.e2y[lane] = c[1] - a[1];
            pkt.e2z[lane] = c[2] - a[2];
        }
        let mut mask = filter_triangles_x4(ray.local_origin, ray.local_dir, *best, &pkt);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let idx = offset + lane;
            pick_triangle_scalar(
                vertices,
                triangles[idx],
                base_triangle + idx,
                source_triangles,
                ray,
                best,
                hit,
            );
        }
        offset += 4;
    }
    while offset < n {
        pick_triangle_scalar(
            vertices,
            triangles[offset],
            base_triangle + offset,
            source_triangles,
            ray,
            best,
            hit,
        );
        offset += 1;
    }
}

impl RenderList {
    /// Exact two-sided triangle and analytical sphere picking in normalized device
    /// coordinates (Y up). The ray is clipped to the camera range and uses the selected LOD.
    /// Clustered geometries prune ray tests against cluster AABBs in local space via 4-wide SIMD
    /// and remap [`Hit::triangle`] back to the original source triangle index.
    pub fn pick(&self, ndc: Vec2) -> Option<Hit> {
        if !ndc.is_finite()
            || ndc.abs().max_element() > 1.
            || (self.objects.is_empty() && self.cloud_objects.is_empty())
        {
            return None;
        }
        let inverse = self.clip.inverse();
        let start = inverse.project_point3(ndc.extend(1.));
        let ray = inverse.project_point3(ndc.extend(0.)) - start;
        let mut best = 1.;
        let mut hit = None;
        for b in &self.batches {
            let vertices = b.geometry.vertices();
            let all_tris = b.geometry.indices().as_chunks::<3>().0;
            let clusters = b.geometry.clusters();
            for index in b.instances.clone() {
                let Some(inst) = self.instance_at(index as usize) else {
                    continue;
                };
                let inv = inst.world().inverse();
                let o = inv.transform_point3(start);
                let d = inv.transform_vector3(ray);
                let bounds = b.geometry.bounds();
                let non_zero_dir = d.x != 0. && d.y != 0. && d.z != 0.;
                let inv_d = if non_zero_dir {
                    let r = simd::rcp_nr_x4([d.x, d.y, d.z, 1.0]);
                    [r[0], r[1], r[2]]
                } else {
                    [0.0; 3]
                };
                // Slab test before the triangle walk, including axis-parallel rays.
                let p = o - bounds.center;
                let box_hit = if non_zero_dir {
                    intersects_inv(p, inv_d, bounds.half_size, best)
                } else {
                    intersects(p, d, bounds.half_size, best)
                };
                if !box_hit {
                    continue;
                }
                let pick_ray = PickRay {
                    local_origin: o,
                    local_dir: d,
                    world_start: start,
                    world_ray: ray,
                    object: self.objects[index as usize],
                    instance: index as usize,
                };
                if let Some(clusters) = clusters {
                    let boxes = clusters.boxes();
                    let src_map = clusters.source_triangles.as_deref();
                    let n_clusters = clusters.ranges.len().min(boxes.len());
                    let mut ci = 0usize;
                    if non_zero_dir {
                        while ci + 4 <= n_clusters {
                            let mut mask = ray_boxes_x4(o, inv_d, best, boxes, ci);
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let cidx = ci + lane;
                                let [first_index, index_count] = clusters.ranges[cidx];
                                let tri_start = (first_index / 3) as usize;
                                let tri_count = (index_count / 3) as usize;
                                if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count)
                                {
                                    pick_triangles_mapped(
                                        vertices, slice, tri_start, src_map, pick_ray, &mut best,
                                        &mut hit,
                                    );
                                }
                            }
                            ci += 4;
                        }
                    }
                    while ci < n_clusters {
                        let c = Vec3::from(boxes.center(ci));
                        let h = Vec3::from(boxes.half(ci));
                        let hit_box = if non_zero_dir {
                            intersects_inv(o - c, inv_d, h, best)
                        } else {
                            intersects(o - c, d, h, best)
                        };
                        if hit_box {
                            let [first_index, index_count] = clusters.ranges[ci];
                            let tri_start = (first_index / 3) as usize;
                            let tri_count = (index_count / 3) as usize;
                            if let Some(slice) = all_tris.get(tri_start..tri_start + tri_count) {
                                pick_triangles_mapped(
                                    vertices, slice, tri_start, src_map, pick_ray, &mut best,
                                    &mut hit,
                                );
                            }
                        }
                        ci += 1;
                    }
                } else {
                    pick_triangles_mapped(
                        vertices, all_tris, 0, None, pick_ray, &mut best, &mut hit,
                    );
                }
            }
        }
        for b in &self.cloud_batches {
            let data = &b.cloud.data;
            let b_center = data.bounds.center;
            let b_rad = data.radius;
            let b_rad2 = b_rad * b_rad;
            for index in b.instances.clone() {
                let inst = self.cloud_instances[index as usize];
                let (o_local, d_local) = inst.inverse_ray(start, ray);
                if b_rad > 0.0 {
                    let inside = (o_local - b_center).length_squared() <= b_rad2;
                    if !inside
                        && cloud::intersect_sphere(o_local, d_local, b_center, b_rad, best)
                            .is_none()
                    {
                        continue;
                    }
                }
                for (idx, s) in data.spheres.iter().enumerate() {
                    let r = s.core_radius();
                    if let Some(t) =
                        cloud::intersect_sphere(o_local, d_local, s.center_vec(), r, best)
                    {
                        best = t;
                        let w_center = inst.transform_point(s.center_vec());
                        let w_radius = r * inst.scale().abs();
                        hit = Some(Hit {
                            object: self.cloud_objects[index as usize],
                            instance: index as usize,
                            triangle: idx,
                            raw_triangle: idx,
                            position: start + t * ray,
                            barycentric: Vec3::X,
                            cloud_sphere: Some((w_center, w_radius)),
                        });
                    }
                }
            }
        }
        hit
    }
}
