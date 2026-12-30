//! Allocation-free SIMD scene raycasting for [`super::Raycaster`].
//!
//! Uses 4-wide SoA ray-AABB slab pre-culling in parent space (ARM NEON / x86 SSE2 / WASM SIMD128)
//! so `InstancedMesh` queries avoid per-instance matrix inversions on misses and maintain a
//! shrinking `t_max` bound with zero heap allocations.

#[cfg(feature = "clouds")]
use super::raycast_cloud_inst;
use super::{InstancedMesh, Raycaster, raycast_geometry};
#[cfg(feature = "clouds")]
use crate::cloud::{CloudInstance, SphereCloud};
use crate::{
    geometry::{Bounds, Mesh},
    scene::Scene,
    view::Hit,
};
use glam::{Affine3A, Vec3};

#[inline]
pub fn slab_scalar_axis_safe(
    o: Vec3,
    d: Vec3,
    inv_d: [f32; 3],
    c: Vec3,
    h: Vec3,
    best: f32,
) -> bool {
    let mut tmin = 0.0_f32;
    let mut tmax = best;
    let oa = o.to_array();
    let da = d.to_array();
    let ca = c.to_array();
    let ha = h.to_array();
    for axis in 0..3 {
        let lo = ca[axis] - ha[axis];
        let hi = ca[axis] + ha[axis];
        if da[axis] == 0.0 {
            if oa[axis] < lo || oa[axis] > hi {
                return false;
            }
        } else {
            let t0 = (lo - oa[axis]) * inv_d[axis];
            let t1 = (hi - oa[axis]) * inv_d[axis];
            tmin = tmin.max(t0.min(t1));
            tmax = tmax.min(t0.max(t1));
        }
    }
    tmin <= tmax
}

/// Four AABBs stored in Structure-of-Arrays form for 4-wide SIMD slab intersection.
#[derive(Clone, Copy, Default)]
pub struct AabbPacket4 {
    pub cx: [f32; 4],
    pub cy: [f32; 4],
    pub cz: [f32; 4],
    pub hx: [f32; 4],
    pub hy: [f32; 4],
    pub hz: [f32; 4],
}

/// 4-wide branchless ray-AABB slab test for rays with all three direction components non-zero.
/// Returns a 4-bit mask where bit `lane` is 1 iff the ray hits box `lane` within `[0, best]`.
#[inline]
pub fn slab_x4_nonzero(o: Vec3, inv_d: [f32; 3], pkt: &AabbPacket4, best: f32) -> u8 {
    let AabbPacket4 {
        cx,
        cy,
        cz,
        hx,
        hy,
        hz,
    } = *pkt;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: All inputs are fixed-size stack `[f32; 4]` arrays; NEON is baseline on aarch64.
        unsafe {
            let ox = vdupq_n_f32(o.x);
            let oy = vdupq_n_f32(o.y);
            let oz = vdupq_n_f32(o.z);
            let ix = vdupq_n_f32(inv_d[0]);
            let iy = vdupq_n_f32(inv_d[1]);
            let iz = vdupq_n_f32(inv_d[2]);

            let vcx = vld1q_f32(cx.as_ptr());
            let vhx = vld1q_f32(hx.as_ptr());
            let vcy = vld1q_f32(cy.as_ptr());
            let vhy = vld1q_f32(hy.as_ptr());
            let vcz = vld1q_f32(cz.as_ptr());
            let vhz = vld1q_f32(hz.as_ptr());

            let x0 = vmulq_f32(vsubq_f32(vsubq_f32(vcx, vhx), ox), ix);
            let x1 = vmulq_f32(vsubq_f32(vaddq_f32(vcx, vhx), ox), ix);
            let y0 = vmulq_f32(vsubq_f32(vsubq_f32(vcy, vhy), oy), iy);
            let y1 = vmulq_f32(vsubq_f32(vaddq_f32(vcy, vhy), oy), iy);
            let z0 = vmulq_f32(vsubq_f32(vsubq_f32(vcz, vhz), oz), iz);
            let z1 = vmulq_f32(vsubq_f32(vaddq_f32(vcz, vhz), oz), iz);

            let tmin = vmaxnmq_f32(
                vmaxnmq_f32(vdupq_n_f32(0.0), vminnmq_f32(x0, x1)),
                vmaxnmq_f32(vminnmq_f32(y0, y1), vminnmq_f32(z0, z1)),
            );
            let tmax = vminnmq_f32(
                vminnmq_f32(vdupq_n_f32(best), vmaxnmq_f32(x0, x1)),
                vminnmq_f32(vmaxnmq_f32(y0, y1), vmaxnmq_f32(z0, z1)),
            );
            let hit = vcleq_f32(tmin, tmax);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            vaddvq_u32(vandq_u32(hit, lane_bits)) as u8
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: All inputs are fixed-size stack `[f32; 4]` arrays; SSE2 is baseline on x86_64.
        unsafe {
            let ox = _mm_set1_ps(o.x);
            let oy = _mm_set1_ps(o.y);
            let oz = _mm_set1_ps(o.z);
            let ix = _mm_set1_ps(inv_d[0]);
            let iy = _mm_set1_ps(inv_d[1]);
            let iz = _mm_set1_ps(inv_d[2]);

            let vcx = _mm_loadu_ps(cx.as_ptr());
            let vhx = _mm_loadu_ps(hx.as_ptr());
            let vcy = _mm_loadu_ps(cy.as_ptr());
            let vhy = _mm_loadu_ps(hy.as_ptr());
            let vcz = _mm_loadu_ps(cz.as_ptr());
            let vhz = _mm_loadu_ps(hz.as_ptr());

            let x0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(vcx, vhx), ox), ix);
            let x1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(vcx, vhx), ox), ix);
            let y0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(vcy, vhy), oy), iy);
            let y1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(vcy, vhy), oy), iy);
            let z0 = _mm_mul_ps(_mm_sub_ps(_mm_sub_ps(vcz, vhz), oz), iz);
            let z1 = _mm_mul_ps(_mm_sub_ps(_mm_add_ps(vcz, vhz), oz), iz);

            // Second operand is finite (`0.0`/`best`) so NaN inputs propagate cleanly to `cmple`.
            let tmin = _mm_max_ps(
                _mm_max_ps(_mm_min_ps(x0, x1), _mm_setzero_ps()),
                _mm_max_ps(_mm_min_ps(y0, y1), _mm_min_ps(z0, z1)),
            );
            let tmax = _mm_min_ps(
                _mm_min_ps(_mm_max_ps(x0, x1), _mm_set1_ps(best)),
                _mm_min_ps(_mm_max_ps(y0, y1), _mm_max_ps(z0, z1)),
            );
            _mm_movemask_ps(_mm_cmple_ps(tmin, tmax)) as u8
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut mask = 0u8;
        for lane in 0..4 {
            let x0 = (cx[lane] - hx[lane] - o.x) * inv_d[0];
            let x1 = (cx[lane] + hx[lane] - o.x) * inv_d[0];
            let y0 = (cy[lane] - hy[lane] - o.y) * inv_d[1];
            let y1 = (cy[lane] + hy[lane] - o.y) * inv_d[1];
            let z0 = (cz[lane] - hz[lane] - o.z) * inv_d[2];
            let z1 = (cz[lane] + hz[lane] - o.z) * inv_d[2];
            let tmin = 0.0_f32.max(x0.min(x1)).max(y0.min(y1)).max(z0.min(z1));
            let tmax = best.min(x0.max(x1)).min(y0.max(y1)).min(z0.max(z1));
            if tmin <= tmax {
                mask |= 1u8 << lane;
            }
        }
        mask
    }
}

/// Transform `bounds` by `local` and return `(center, half_extent)`.
#[inline]
pub fn transformed_aabb(local: &Affine3A, bounds: Bounds) -> (Vec3, Vec3) {
    let c = local.transform_point3(bounds.center);
    let m = local.matrix3;
    let h = m.x_axis.abs() * bounds.half_size.x
        + m.y_axis.abs() * bounds.half_size.y
        + m.z_axis.abs() * bounds.half_size.z;
    (c, h.into())
}

/// Pre-cull an [`InstancedMesh`]'s transforms in parent space with 4-wide SIMD ray-AABB slabs and
/// invoke `visit(inst_idx, world, best)` only for candidate hits within `[0, *best]`.
pub fn visit_instanced_candidates(
    im: &InstancedMesh,
    parent_world: Affine3A,
    start: Vec3,
    dir: Vec3,
    best: &mut f32,
    mut visit: impl FnMut(usize, Affine3A, &mut f32),
) {
    if !parent_world.is_finite() || parent_world.matrix3.determinant() == 0.0 {
        return;
    }
    let parent_inv = parent_world.inverse();
    let po = parent_inv.transform_point3(start);
    let pd = parent_inv.transform_vector3(dir);
    let bounds = im.mesh.geometry().bounds();
    let non_zero = pd.x != 0.0 && pd.y != 0.0 && pd.z != 0.0;
    let inv_d = [
        if pd.x != 0.0 { 1.0 / pd.x } else { 0.0 },
        if pd.y != 0.0 { 1.0 / pd.y } else { 0.0 },
        if pd.z != 0.0 { 1.0 / pd.z } else { 0.0 },
    ];
    let locals = &im.transforms;
    let n = locals.len();
    let mut i = 0usize;
    if non_zero {
        while i + 4 <= n {
            let mut pkt = AabbPacket4::default();
            for lane in 0..4 {
                let (c, h) = transformed_aabb(&locals[i + lane], bounds);
                pkt.cx[lane] = c.x;
                pkt.cy[lane] = c.y;
                pkt.cz[lane] = c.z;
                pkt.hx[lane] = h.x;
                pkt.hy[lane] = h.y;
                pkt.hz[lane] = h.z;
            }
            let mut mask = slab_x4_nonzero(po, inv_d, &pkt, *best);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = i + lane;
                let world = parent_world * locals[idx];
                if world.is_finite() && world.matrix3.determinant() != 0.0 {
                    visit(idx, world, best);
                }
            }
            i += 4;
        }
    }
    while i < n {
        let (c, h) = transformed_aabb(&locals[i], bounds);
        if slab_scalar_axis_safe(po, pd, inv_d, c, h, *best) {
            let world = parent_world * locals[i];
            if world.is_finite() && world.matrix3.determinant() != 0.0 {
                visit(i, world, best);
            }
        }
        i += 1;
    }
}

impl Raycaster {
    /// Allocation-free nearest-hit scene query returning the closest hit with the exact
    /// mesh-local `instance` index (unlike [`crate::view::RenderList::pick`], whose index
    /// addresses the extracted render list).
    ///
    /// Uses 4-wide SIMD parent-space AABB slab pre-culling and a shrinking `t_max` bound so
    /// moving-door or instanced-scene picks avoid collecting and sorting all hits.
    pub fn intersect_scene_nearest(&self, scene: &Scene) -> Option<Hit> {
        if !self.origin.is_finite() || !self.near.is_finite() || self.far.is_nan() {
            return None;
        }
        let dir = self.direction.try_normalize()?;
        if !dir.is_finite() {
            return None;
        }
        let near = self.near.max(0.0);
        let mut best = (self.far - near).max(0.0);
        if best <= 0.0 {
            return None;
        }
        let start = self.origin + dir * near;
        let mut hit = None;

        if let Some(meshes) = scene.components.get::<Mesh>() {
            for (&id, mesh) in meshes.ids.iter().zip(&meshes.values) {
                if mesh.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() || world.matrix3.determinant() == 0.0 {
                    continue;
                }
                raycast_geometry(
                    mesh.geometry(),
                    world,
                    (id, 0),
                    start,
                    dir,
                    &mut best,
                    &mut hit,
                );
            }
        }
        if let Some(instanced) = scene.components.get::<InstancedMesh>() {
            for (&id, im) in instanced.ids.iter().zip(&instanced.values) {
                if im.mesh.layers & self.layers == 0 || im.is_empty() {
                    continue;
                }
                let Some(&parent_world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let geom = im.mesh.geometry();
                visit_instanced_candidates(
                    im,
                    parent_world,
                    start,
                    dir,
                    &mut best,
                    |idx, world, best| {
                        raycast_geometry(geom, world, (id, idx), start, dir, best, &mut hit);
                    },
                );
            }
        }
        #[cfg(feature = "clouds")]
        if let Some(clouds) = scene.components.get::<SphereCloud>() {
            for (&id, c) in clouds.ids.iter().zip(&clouds.values) {
                if c.layers & self.layers == 0 {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                if !world.is_finite() || world.matrix3.determinant() == 0.0 {
                    continue;
                }
                let inst = CloudInstance::from_affine(world);
                raycast_cloud_inst(&c.data, inst, (id, 0), start, dir, &mut best, &mut hit);
            }
        }
        hit
    }
}
