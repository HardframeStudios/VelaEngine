//! Ray picking for [`RenderList`]: 4-wide SIMD cluster AABB slab batch culling,
//! division-free 4-wide SIMD Möller–Trumbore mesh picking (reporting original source
//! triangle indices even on clustered/virtualized geometries), and analytical
//! sphere-cloud picking.

use crate::{scene::Object, simd, view::RenderList};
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

/// Slab test using a hoisted reciprocal direction, including ±infinity for parallel axes.
#[inline]
pub fn intersects_inv(p: Vec3, inv_d: [f32; 3], h: Vec3, mut far: f32) -> bool {
    let mut near = 0.0_f32;
    for axis in 0..3 {
        // Order the planes first. On a parallel face, min/max with the running
        // bound ignores the one unordered product (0 * infinity).
        let inv = inv_d[axis];
        let half = h[axis].copysign(inv);
        near = near.max((-half - p[axis]) * inv);
        far = far.min((half - p[axis]) * inv);
    }
    near <= far * (1. + 8. * f32::EPSILON)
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

            // Propagate NaN within a parallel slab, then prefer the other bound.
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
                _mm_add_ps, _mm_and_ps, _mm_cmple_ps, _mm_loadu_ps, _mm_max_ps, _mm_min_ps,
                _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps, _mm_sub_ps, _mm_xor_ps,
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

            // Order the faces by direction. SSE min/max keep the second operand
            // on NaN, so a parallel face leaves the running interval unchanged.
            let sign = _mm_set1_ps(-0.0);
            let hx = _mm_xor_ps(hx, _mm_and_ps(ix, sign));
            let hy = _mm_xor_ps(hy, _mm_and_ps(iy, sign));
            let hz = _mm_xor_ps(hz, _mm_and_ps(iz, sign));
            let x0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cx, hx), ox), ix);
            let x1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cx, hx), ox), ix);
            let y0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cy, hy), oy), iy);
            let y1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cy, hy), oy), iy);
            let z0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(cz, hz), oz), iz);
            let z1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(cz, hz), oz), iz);

            let near = _mm_max_ps(z0, _mm_max_ps(y0, _mm_max_ps(x0, _mm_set1_ps(0.0))));
            let tmax = _mm_min_ps(z1, _mm_min_ps(y1, _mm_min_ps(x1, _mm_set1_ps(far))));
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
                f32x4_add, f32x4_le, f32x4_max, f32x4_min, f32x4_mul, f32x4_pmax, f32x4_pmin,
                f32x4_splat, f32x4_sub, i32x4_bitmask, v128_load,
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

            // Wasm pmin/pmax keep the first operand on unordered comparisons.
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

/// Precomputed Woop–Benthin–Wald (2013) watertight ray shear in local triangle space.
#[derive(Clone, Copy, Debug)]
pub struct WbwRay {
    pub origin: [f32; 3],
    pub kx: usize,
    pub ky: usize,
    pub kz: usize,
    pub sx: f32,
    pub sy: f32,
    pub sz: f32,
}

impl WbwRay {
    #[inline]
    pub fn new(origin: Vec3, dir: Vec3) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let d = dir.to_array();
        let ad = d.map(f32::abs);
        let kz = if ad[0] >= ad[1] && ad[0] >= ad[2] {
            0
        } else if ad[1] >= ad[2] {
            1
        } else {
            2
        };
        let dz = d[kz];
        if dz == 0. {
            return None;
        }
        let sz = dz.recip();
        if !sz.is_finite() {
            return None;
        }
        let (mut kx, mut ky) = ((kz + 1) % 3, (kz + 2) % 3);
        if dz < 0. {
            core::mem::swap(&mut kx, &mut ky);
        }
        Some(Self {
            origin: origin.to_array(),
            kx,
            ky,
            kz,
            sx: d[kx] * sz,
            sy: d[ky] * sz,
            sz,
        })
    }
}

/// Exact scalar two-sided watertight (Woop–Benthin–Wald 2013) test for one triangle.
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
    let Some(wbw) = WbwRay::new(ray.local_origin, ray.local_dir) else {
        return;
    };
    let [a, b, c] = ids.map(|i| Vec3::from(vertices[i as usize].position));
    let pa = (a - ray.local_origin).to_array();
    let pb = (b - ray.local_origin).to_array();
    let pc = (c - ray.local_origin).to_array();
    let (kx, ky, kz) = (wbw.kx, wbw.ky, wbw.kz);
    let (ax, ay) = (pa[kx] - wbw.sx * pa[kz], pa[ky] - wbw.sy * pa[kz]);
    let (bx, by) = (pb[kx] - wbw.sx * pb[kz], pb[ky] - wbw.sy * pb[kz]);
    let (cx, cy) = (pc[kx] - wbw.sx * pc[kz], pc[ky] - wbw.sy * pc[kz]);
    let (u, v, w) = (cx * by - cy * bx, ax * cy - ay * cx, bx * ay - by * ax);
    if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
        return;
    }
    let det = u + v + w;
    let inv_det = det.recip();
    let (t, bary) = if u == 0. || v == 0. || w == 0. || !det.is_finite() || !inv_det.is_finite() {
        let (ax, ay) = (f64::from(ax), f64::from(ay));
        let (bx, by) = (f64::from(bx), f64::from(by));
        let (cx, cy) = (f64::from(cx), f64::from(cy));
        let (u64, v64, w64) = (cx * by - cy * bx, ax * cy - ay * cx, bx * ay - by * ax);
        if (u64 < 0. || v64 < 0. || w64 < 0.) && (u64 > 0. || v64 > 0. || w64 > 0.) {
            return;
        }
        let det64 = u64 + v64 + w64;
        if det64 == 0. || !det64.is_finite() {
            return;
        }
        let inv64 = det64.recip();
        let (ba, bb, bc) = (u64 * inv64, v64 * inv64, w64 * inv64);
        let t = ((ba * f64::from(pa[kz]) + bb * f64::from(pb[kz]) + bc * f64::from(pc[kz]))
            * f64::from(wbw.sz)) as f32;
        (t, Vec3::new(ba as f32, bb as f32, bc as f32))
    } else {
        let (ba, bb, bc) = (u * inv_det, v * inv_det, w * inv_det);
        let t = (ba * pa[kz] + bb * pb[kz] + bc * pc[kz]) * wbw.sz;
        (t, Vec3::new(ba, bb, bc))
    };
    if t.is_finite() && t >= 0. && t < *best {
        let t = t.max(0.);
        *best = t;
        let triangle = source_triangles
            .and_then(|map| map.get(raw_triangle).copied())
            .map_or(raw_triangle, |orig| orig as usize);
        let bary = bary.max(Vec3::ZERO);
        let sum = bary.element_sum();
        *hit = Some(Hit {
            object: ray.object,
            instance: ray.instance,
            triangle,
            raw_triangle,
            position: ray.world_start + t * ray.world_ray,
            barycentric: if sum > 0. { bary / sum } else { Vec3::X },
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

/// Axis-permuted SoA vertex packet `(kx, ky, kz)` for 4-wide watertight SIMD pre-filtering.
pub struct WbwPacket4 {
    pub ax: [f32; 4],
    pub ay: [f32; 4],
    pub az: [f32; 4],
    pub bx: [f32; 4],
    pub by: [f32; 4],
    pub bz: [f32; 4],
    pub cx: [f32; 4],
    pub cy: [f32; 4],
    pub cz: [f32; 4],
}

/// 4-wide division-free watertight SIMD Woop–Benthin–Wald pre-filter (0 divisions on misses).
///
/// Mirrors [`pick_triangle_scalar`] bit-for-bit on edge functions `(u, v, w)` without FMA
/// contraction, and rejects triangles wholly behind `0` or beyond `best`.
#[inline]
pub fn filter_wbw_x4(wbw: &WbwRay, best: f32, p: &WbwPacket4) -> u8 {
    let z_lim = best * (1.0 + 8.0 * f32::EPSILON) + f32::EPSILON;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; every array in `WbwPacket4` has length 4.
        unsafe {
            use core::arch::aarch64::{
                vaddvq_u32, vandq_u32, vbicq_u32, vcgeq_f32, vcgtq_f32, vcleq_f32, vcltq_f32,
                vdupq_n_f32, vld1q_f32, vld1q_u32, vmaxnmq_f32, vminnmq_f32, vmulq_f32, vorrq_u32,
                vsubq_f32,
            };
            const BITS: [u32; 4] = [1, 2, 4, 8];
            let bits = vld1q_u32(BITS.as_ptr());
            let zero = vdupq_n_f32(0.0);
            let voz = vdupq_n_f32(wbw.origin[wbw.kz]);
            let vsz = vdupq_n_f32(wbw.sz);
            let dza = vsubq_f32(vld1q_f32(p.az.as_ptr()), voz);
            let dzb = vsubq_f32(vld1q_f32(p.bz.as_ptr()), voz);
            let dzc = vsubq_f32(vld1q_f32(p.cz.as_ptr()), voz);
            let paz = vmulq_f32(dza, vsz);
            let pbz = vmulq_f32(dzb, vsz);
            let pcz = vmulq_f32(dzc, vsz);
            let min_z = vminnmq_f32(paz, vminnmq_f32(pbz, pcz));
            let max_z = vmaxnmq_f32(paz, vmaxnmq_f32(pbz, pcz));
            let ok_z = vandq_u32(vcgeq_f32(max_z, zero), vcleq_f32(min_z, vdupq_n_f32(z_lim)));
            if vaddvq_u32(vandq_u32(ok_z, bits)) == 0 {
                return 0;
            }
            let vox = vdupq_n_f32(wbw.origin[wbw.kx]);
            let voy = vdupq_n_f32(wbw.origin[wbw.ky]);
            let vsx = vdupq_n_f32(wbw.sx);
            let vsy = vdupq_n_f32(wbw.sy);
            let ax = vsubq_f32(
                vsubq_f32(vld1q_f32(p.ax.as_ptr()), vox),
                vmulq_f32(vsx, dza),
            );
            let ay = vsubq_f32(
                vsubq_f32(vld1q_f32(p.ay.as_ptr()), voy),
                vmulq_f32(vsy, dza),
            );
            let bx = vsubq_f32(
                vsubq_f32(vld1q_f32(p.bx.as_ptr()), vox),
                vmulq_f32(vsx, dzb),
            );
            let by = vsubq_f32(
                vsubq_f32(vld1q_f32(p.by.as_ptr()), voy),
                vmulq_f32(vsy, dzb),
            );
            let cx = vsubq_f32(
                vsubq_f32(vld1q_f32(p.cx.as_ptr()), vox),
                vmulq_f32(vsx, dzc),
            );
            let cy = vsubq_f32(
                vsubq_f32(vld1q_f32(p.cy.as_ptr()), voy),
                vmulq_f32(vsy, dzc),
            );
            let u = vsubq_f32(vmulq_f32(cx, by), vmulq_f32(cy, bx));
            let v = vsubq_f32(vmulq_f32(ax, cy), vmulq_f32(ay, cx));
            let w = vsubq_f32(vmulq_f32(bx, ay), vmulq_f32(by, ax));
            let any_neg = vorrq_u32(
                vorrq_u32(vcltq_f32(u, zero), vcltq_f32(v, zero)),
                vcltq_f32(w, zero),
            );
            let any_pos = vorrq_u32(
                vorrq_u32(vcgtq_f32(u, zero), vcgtq_f32(v, zero)),
                vcgtq_f32(w, zero),
            );
            let ok = vbicq_u32(ok_z, vandq_u32(any_neg, any_pos));
            vaddvq_u32(vandq_u32(ok, bits)) as u8
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; every array in `WbwPacket4` has length 4.
        unsafe {
            use core::arch::x86_64::{
                _mm_and_ps, _mm_andnot_ps, _mm_cmpge_ps, _mm_cmpgt_ps, _mm_cmple_ps, _mm_cmplt_ps,
                _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movemask_ps, _mm_mul_ps, _mm_or_ps,
                _mm_set1_ps, _mm_setzero_ps, _mm_sub_ps,
            };
            let zero = _mm_setzero_ps();
            let voz = _mm_set1_ps(wbw.origin[wbw.kz]);
            let vsz = _mm_set1_ps(wbw.sz);
            let dza = _mm_sub_ps(_mm_loadu_ps(p.az.as_ptr()), voz);
            let dzb = _mm_sub_ps(_mm_loadu_ps(p.bz.as_ptr()), voz);
            let dzc = _mm_sub_ps(_mm_loadu_ps(p.cz.as_ptr()), voz);
            let paz = _mm_mul_ps(dza, vsz);
            let pbz = _mm_mul_ps(dzb, vsz);
            let pcz = _mm_mul_ps(dzc, vsz);
            let min_z = _mm_min_ps(paz, _mm_min_ps(pbz, pcz));
            let max_z = _mm_max_ps(paz, _mm_max_ps(pbz, pcz));
            let ok_z = _mm_and_ps(
                _mm_cmpge_ps(max_z, zero),
                _mm_cmple_ps(min_z, _mm_set1_ps(z_lim)),
            );
            if _mm_movemask_ps(ok_z) == 0 {
                return 0;
            }
            let vox = _mm_set1_ps(wbw.origin[wbw.kx]);
            let voy = _mm_set1_ps(wbw.origin[wbw.ky]);
            let vsx = _mm_set1_ps(wbw.sx);
            let vsy = _mm_set1_ps(wbw.sy);
            let ax = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.ax.as_ptr()), vox),
                _mm_mul_ps(vsx, dza),
            );
            let ay = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.ay.as_ptr()), voy),
                _mm_mul_ps(vsy, dza),
            );
            let bx = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.bx.as_ptr()), vox),
                _mm_mul_ps(vsx, dzb),
            );
            let by = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.by.as_ptr()), voy),
                _mm_mul_ps(vsy, dzb),
            );
            let cx = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.cx.as_ptr()), vox),
                _mm_mul_ps(vsx, dzc),
            );
            let cy = _mm_sub_ps(
                _mm_sub_ps(_mm_loadu_ps(p.cy.as_ptr()), voy),
                _mm_mul_ps(vsy, dzc),
            );
            let u = _mm_sub_ps(_mm_mul_ps(cx, by), _mm_mul_ps(cy, bx));
            let v = _mm_sub_ps(_mm_mul_ps(ax, cy), _mm_mul_ps(ay, cx));
            let w = _mm_sub_ps(_mm_mul_ps(bx, ay), _mm_mul_ps(by, ax));
            let any_neg = _mm_or_ps(
                _mm_or_ps(_mm_cmplt_ps(u, zero), _mm_cmplt_ps(v, zero)),
                _mm_cmplt_ps(w, zero),
            );
            let any_pos = _mm_or_ps(
                _mm_or_ps(_mm_cmpgt_ps(u, zero), _mm_cmpgt_ps(v, zero)),
                _mm_cmpgt_ps(w, zero),
            );
            _mm_movemask_ps(_mm_andnot_ps(_mm_and_ps(any_neg, any_pos), ok_z)) as u8
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with wasm32 `simd128`; every array in `WbwPacket4` has length 4.
        unsafe {
            use core::arch::wasm32::{
                f32x4_ge, f32x4_gt, f32x4_le, f32x4_lt, f32x4_max, f32x4_min, f32x4_mul,
                f32x4_splat, f32x4_sub, i32x4_bitmask, v128_and, v128_andnot, v128_load, v128_or,
            };
            let zero = f32x4_splat(0.0);
            let voz = f32x4_splat(wbw.origin[wbw.kz]);
            let vsz = f32x4_splat(wbw.sz);
            let dza = f32x4_sub(v128_load(p.az.as_ptr().cast()), voz);
            let dzb = f32x4_sub(v128_load(p.bz.as_ptr().cast()), voz);
            let dzc = f32x4_sub(v128_load(p.cz.as_ptr().cast()), voz);
            let paz = f32x4_mul(dza, vsz);
            let pbz = f32x4_mul(dzb, vsz);
            let pcz = f32x4_mul(dzc, vsz);
            let min_z = f32x4_min(paz, f32x4_min(pbz, pcz));
            let max_z = f32x4_max(paz, f32x4_max(pbz, pcz));
            let ok_z = v128_and(f32x4_ge(max_z, zero), f32x4_le(min_z, f32x4_splat(z_lim)));
            if i32x4_bitmask(ok_z) == 0 {
                return 0;
            }
            let vox = f32x4_splat(wbw.origin[wbw.kx]);
            let voy = f32x4_splat(wbw.origin[wbw.ky]);
            let vsx = f32x4_splat(wbw.sx);
            let vsy = f32x4_splat(wbw.sy);
            let ax = f32x4_sub(
                f32x4_sub(v128_load(p.ax.as_ptr().cast()), vox),
                f32x4_mul(vsx, dza),
            );
            let ay = f32x4_sub(
                f32x4_sub(v128_load(p.ay.as_ptr().cast()), voy),
                f32x4_mul(vsy, dza),
            );
            let bx = f32x4_sub(
                f32x4_sub(v128_load(p.bx.as_ptr().cast()), vox),
                f32x4_mul(vsx, dzb),
            );
            let by = f32x4_sub(
                f32x4_sub(v128_load(p.by.as_ptr().cast()), voy),
                f32x4_mul(vsy, dzb),
            );
            let cx = f32x4_sub(
                f32x4_sub(v128_load(p.cx.as_ptr().cast()), vox),
                f32x4_mul(vsx, dzc),
            );
            let cy = f32x4_sub(
                f32x4_sub(v128_load(p.cy.as_ptr().cast()), voy),
                f32x4_mul(vsy, dzc),
            );
            let u = f32x4_sub(f32x4_mul(cx, by), f32x4_mul(cy, bx));
            let v = f32x4_sub(f32x4_mul(ax, cy), f32x4_mul(ay, cx));
            let w = f32x4_sub(f32x4_mul(bx, ay), f32x4_mul(by, ax));
            let any_neg = v128_or(
                v128_or(f32x4_lt(u, zero), f32x4_lt(v, zero)),
                f32x4_lt(w, zero),
            );
            let any_pos = v128_or(
                v128_or(f32x4_gt(u, zero), f32x4_gt(v, zero)),
                f32x4_gt(w, zero),
            );
            i32x4_bitmask(v128_andnot(ok_z, v128_and(any_neg, any_pos))) as u8
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = (wbw, z_lim, p);
        0x0F
    }
}

/// 4-wide division-free SIMD candidate pre-filter over [`TriPacket4`] (0 divisions on misses).
#[inline]
pub fn filter_triangles_x4(o: Vec3, d: Vec3, best: f32, p: &TriPacket4) -> u8 {
    let Some(wbw) = WbwRay::new(o, d) else {
        return 0;
    };
    let axis = |k: usize| match k {
        0 => (&p.ax, &p.e1x, &p.e2x),
        1 => (&p.ay, &p.e1y, &p.e2y),
        _ => (&p.az, &p.e1z, &p.e2z),
    };
    let (ax, e1x, e2x) = axis(wbw.kx);
    let (ay, e1y, e2y) = axis(wbw.ky);
    let (az, e1z, e2z) = axis(wbw.kz);
    let pkt = WbwPacket4 {
        ax: *ax,
        ay: *ay,
        az: *az,
        bx: core::array::from_fn(|i| ax[i] + e1x[i]),
        by: core::array::from_fn(|i| ay[i] + e1y[i]),
        bz: core::array::from_fn(|i| az[i] + e1z[i]),
        cx: core::array::from_fn(|i| ax[i] + e2x[i]),
        cy: core::array::from_fn(|i| ay[i] + e2y[i]),
        cz: core::array::from_fn(|i| az[i] + e2z[i]),
    };
    filter_wbw_x4(&wbw, best, &pkt)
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
    let Some(wbw) = WbwRay::new(ray.local_origin, ray.local_dir) else {
        return;
    };
    let (kx, ky, kz) = (wbw.kx, wbw.ky, wbw.kz);
    let mut offset = 0usize;
    let n = triangles.len();
    while offset + 4 <= n {
        let mut pkt = WbwPacket4 {
            ax: [0.0; 4],
            ay: [0.0; 4],
            az: [0.0; 4],
            bx: [0.0; 4],
            by: [0.0; 4],
            bz: [0.0; 4],
            cx: [0.0; 4],
            cy: [0.0; 4],
            cz: [0.0; 4],
        };
        for lane in 0..4 {
            let [i0, i1, i2] = triangles[offset + lane];
            let a = vertices[i0 as usize].position;
            let b = vertices[i1 as usize].position;
            let c = vertices[i2 as usize].position;
            pkt.ax[lane] = a[kx];
            pkt.ay[lane] = a[ky];
            pkt.az[lane] = a[kz];
            pkt.bx[lane] = b[kx];
            pkt.by[lane] = b[ky];
            pkt.bz[lane] = b[kz];
            pkt.cx[lane] = c[kx];
            pkt.cy[lane] = c[ky];
            pkt.cz[lane] = c[kz];
        }
        let mut mask = filter_wbw_x4(&wbw, *best, &pkt);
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
    /// Layer bitmask of mesh draw slot `draw_index` (defaults to `u32::MAX` when unavailable).
    #[inline]
    pub fn instance_layers_at(&self, draw_index: usize) -> u32 {
        if let Some(&layers) = self.layers.get(draw_index) {
            return layers;
        }
        if let Some(&row_word) = self.rows.get(draw_index) {
            let row = (row_word & crate::view::lod::ROW_MASK) as usize;
            if let Some(&kind_idx) = self.table.kind.get(row)
                && let Some(kind) = self.table.kinds.kinds.get(kind_idx as usize)
            {
                return kind.layers;
            }
        }
        u32::MAX
    }

    /// Materialize per-instance mesh layer masks for [`Self::snapshot`].
    pub fn snapshot_layers(&self) -> Vec<u32> {
        if !self.layers.is_empty() {
            self.layers.clone()
        } else {
            (0..self.rows.len())
                .map(|i| self.instance_layers_at(i))
                .collect()
        }
    }

    /// Populate per-instance sphere-cloud layer masks matching [`Self::cloud_objects`].
    #[cfg(feature = "clouds")]
    pub fn sync_cloud_layers(&mut self, scene: &crate::scene::Scene) {
        self.cloud_layers.clear();
        if self.cloud_objects.is_empty() {
            return;
        }
        self.cloud_layers.reserve(self.cloud_objects.len());
        for &id in &self.cloud_objects {
            let layers = scene
                .get::<crate::cloud::SphereCloud>(id)
                .map_or(u32::MAX, |c| c.layers);
            self.cloud_layers.push(layers);
        }
    }

    /// Layer bitmask of sphere-cloud draw slot `draw_index`.
    #[cfg(feature = "clouds")]
    #[inline]
    pub fn cloud_layers_at(&self, draw_index: usize, fallback: u32) -> u32 {
        self.cloud_layers
            .get(draw_index)
            .copied()
            .unwrap_or(fallback)
    }

    /// Exact two-sided watertight triangle and analytical sphere picking in normalized device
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
        let span = inverse.project_point3(ndc.extend(0.)) - start;
        let len = span.length();
        if !(len > 1e-9 && len.is_finite()) {
            return None;
        }
        let ray = span / len;
        let mut best = len;
        let mut hit = None;
        for b in &self.batches {
            for index in b.instances.clone() {
                let Some(inst) = self.instance_at(index as usize) else {
                    continue;
                };
                crate::three::raycast_geometry(
                    &b.geometry,
                    inst.world(),
                    (self.objects[index as usize], index as usize),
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
