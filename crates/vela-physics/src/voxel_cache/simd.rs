//! 4-wide SIMD (NEON / SSE2) block projection and wall-over-floor support queries for [`PatchBlock4`].
use super::{PatchBlock4, PatchResolve};
use glam::{Vec3, Vec3A};

/// Packed sphere sweep parameters for [`resolve_lane`].
#[derive(Clone, Copy, Debug)]
pub struct SphereSweep {
    pub old_p: Vec3,
    pub radius: f32,
    pub neg_tol: f32,
    pub max_back_pen: f32,
}

/// Running resolution accumulator for [`resolve_lane`].
#[derive(Clone, Copy, Debug)]
pub struct ResolveAcc {
    pub p: Vec3,
    pub normal_sum: Vec3,
    pub hits: u32,
}

/// Resolve one active patch lane `k` against sphere `(old_p -> p, r)` with rounded AABB edge/corner
/// clamping on the front side (`d_now > 0`) and one-sided face recovery when penetrated (`d_now <= 0`).
#[inline(always)]
pub fn resolve_lane(blk: &PatchBlock4, k: usize, sweep: SphereSweep, acc: &mut ResolveAcc) {
    let r = sweep.radius;
    let min = Vec3::new(blk.min_x[k], blk.min_y[k], blk.min_z[k]);
    let max = Vec3::new(blk.max_x[k], blk.max_y[k], blk.max_z[k]);
    let lo = acc.p.min(sweep.old_p);
    let hi = acc.p.max(sweep.old_p);
    if hi.x + r < min.x
        || lo.x - r > max.x
        || hi.y + r < min.y
        || lo.y - r > max.y
        || hi.z + r < min.z
        || lo.z - r > max.z
    {
        return;
    }
    let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
    let d = blk.d[k];
    let d_old = n.dot(sweep.old_p) - d;
    if d_old < sweep.neg_tol {
        return;
    }
    let d_now = n.dot(acc.p) - d;
    if d_now < -sweep.max_back_pen || d_now >= r {
        return;
    }
    if d_now > 0.0 {
        let q = acc.p.clamp(min, max);
        let diff = acc.p - q;
        let dist2 = diff.length_squared();
        if dist2 >= r * r {
            return;
        }
        if dist2 > 1e-10 {
            let dist = dist2.sqrt();
            let dir = diff / dist;
            if dir.dot(n) > 0.0 {
                let push = r - dist;
                acc.p += dir * push;
                acc.normal_sum += dir;
                acc.hits += 1;
            }
            return;
        }
    }
    let push = r - d_now;
    acc.p += n * push;
    acc.normal_sum += n;
    acc.hits += 1;
}

/// Scalar reference block resolver (used as portable fallback and SIMD parity reference).
#[inline]
pub fn resolve_blocks_scalar(
    blocks: &[PatchBlock4],
    old_p: Vec3,
    p: Vec3,
    r: f32,
    neg_tol: f32,
    max_back_pen: f32,
) -> PatchResolve {
    let sweep = SphereSweep {
        old_p,
        radius: r,
        neg_tol,
        max_back_pen,
    };
    let mut acc = ResolveAcc {
        p,
        normal_sum: Vec3::ZERO,
        hits: 0,
    };
    for blk in blocks {
        let mut bits = blk.active_mask & 0xF;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            resolve_lane(blk, k, sweep, &mut acc);
        }
    }
    PatchResolve {
        position: acc.p,
        normal: (acc.hits > 0).then(|| acc.normal_sum.normalize_or(Vec3::Y)),
        hits: acc.hits,
    }
}

/// Evaluate 4-wide SIMD AABB + signed-plane early-reject and rounded-AABB one-sided projection.
#[inline]
pub fn resolve_blocks_with_limit(
    blocks: &[PatchBlock4],
    old_p: Vec3,
    p: Vec3,
    r: f32,
    neg_tol: f32,
    max_back_pen: f32,
) -> PatchResolve {
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    ))]
    let (sweep, mut acc) = (
        SphereSweep {
            old_p,
            radius: r,
            neg_tol,
            max_back_pen,
        },
        ResolveAcc {
            p,
            normal_sum: Vec3::ZERO,
            hits: 0,
        },
    );

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; every `PatchBlock4` field is 16-byte aligned `[f32; 4]`.
        unsafe {
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let vr = vdupq_n_f32(r);
            let vneg = vdupq_n_f32(neg_tol);
            let vback = vdupq_n_f32(-max_back_pen);
            let vox = vdupq_n_f32(old_p.x);
            let voy = vdupq_n_f32(old_p.y);
            let voz = vdupq_n_f32(old_p.z);
            let mut slo = acc.p.min(old_p) - Vec3::splat(r);
            let mut shi = acc.p.max(old_p) + Vec3::splat(r);
            let mut vslox = vdupq_n_f32(slo.x);
            let mut vsloy = vdupq_n_f32(slo.y);
            let mut vsloz = vdupq_n_f32(slo.z);
            let mut vshix = vdupq_n_f32(shi.x);
            let mut vshiy = vdupq_n_f32(shi.y);
            let mut vshiz = vdupq_n_f32(shi.z);
            let mut vpx = vdupq_n_f32(acc.p.x);
            let mut vpy = vdupq_n_f32(acc.p.y);
            let mut vpz = vdupq_n_f32(acc.p.z);
            for blk in blocks {
                let mx = vandq_u32(
                    vcgeq_f32(vshix, vld1q_f32(blk.min_x.as_ptr())),
                    vcleq_f32(vslox, vld1q_f32(blk.max_x.as_ptr())),
                );
                let my = vandq_u32(
                    vcgeq_f32(vshiy, vld1q_f32(blk.min_y.as_ptr())),
                    vcleq_f32(vsloy, vld1q_f32(blk.max_y.as_ptr())),
                );
                let mz = vandq_u32(
                    vcgeq_f32(vshiz, vld1q_f32(blk.min_z.as_ptr())),
                    vcleq_f32(vsloz, vld1q_f32(blk.max_z.as_ptr())),
                );
                let aabb_m = vandq_u32(vandq_u32(mx, my), mz);
                if vmaxvq_u32(aabb_m) == 0 {
                    continue;
                }
                let nx = vld1q_f32(blk.nx.as_ptr());
                let ny = vld1q_f32(blk.ny.as_ptr());
                let nz = vld1q_f32(blk.nz.as_ptr());
                let vd = vld1q_f32(blk.d.as_ptr());
                let d_old = vsubq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(nx, vox), ny, voy), nz, voz),
                    vd,
                );
                let d_now = vsubq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(nx, vpx), ny, vpy), nz, vpz),
                    vd,
                );
                let plane_ok = vandq_u32(
                    vcgeq_f32(d_old, vneg),
                    vandq_u32(vcgeq_f32(d_now, vback), vcltq_f32(d_now, vr)),
                );
                let m = vandq_u32(aabb_m, plane_ok);
                if vmaxvq_u32(m) == 0 {
                    continue;
                }
                let mut bits = vaddvq_u32(vandq_u32(m, lane_bits)) & (blk.active_mask & 0xF);
                let prev_hits = acc.hits;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    resolve_lane(blk, k, sweep, &mut acc);
                }
                if acc.hits != prev_hits {
                    slo = acc.p.min(old_p) - Vec3::splat(r);
                    shi = acc.p.max(old_p) + Vec3::splat(r);
                    vslox = vdupq_n_f32(slo.x);
                    vsloy = vdupq_n_f32(slo.y);
                    vsloz = vdupq_n_f32(slo.z);
                    vshix = vdupq_n_f32(shi.x);
                    vshiy = vdupq_n_f32(shi.y);
                    vshiz = vdupq_n_f32(shi.z);
                    vpx = vdupq_n_f32(acc.p.x);
                    vpy = vdupq_n_f32(acc.p.y);
                    vpz = vdupq_n_f32(acc.p.z);
                }
            }
        }
        PatchResolve {
            position: acc.p,
            normal: (acc.hits > 0).then(|| acc.normal_sum.normalize_or(Vec3::Y)),
            hits: acc.hits,
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; every `PatchBlock4` field is 16-byte aligned `[f32; 4]`.
        unsafe {
            let vr = _mm_set1_ps(r);
            let vneg = _mm_set1_ps(neg_tol);
            let vback = _mm_set1_ps(-max_back_pen);
            let vox = _mm_set1_ps(old_p.x);
            let voy = _mm_set1_ps(old_p.y);
            let voz = _mm_set1_ps(old_p.z);
            let mut slo = acc.p.min(old_p) - Vec3::splat(r);
            let mut shi = acc.p.max(old_p) + Vec3::splat(r);
            let mut vslox = _mm_set1_ps(slo.x);
            let mut vsloy = _mm_set1_ps(slo.y);
            let mut vsloz = _mm_set1_ps(slo.z);
            let mut vshix = _mm_set1_ps(shi.x);
            let mut vshiy = _mm_set1_ps(shi.y);
            let mut vshiz = _mm_set1_ps(shi.z);
            let mut vpx = _mm_set1_ps(acc.p.x);
            let mut vpy = _mm_set1_ps(acc.p.y);
            let mut vpz = _mm_set1_ps(acc.p.z);
            for blk in blocks {
                let mx = _mm_and_ps(
                    _mm_cmpge_ps(vshix, _mm_load_ps(blk.min_x.as_ptr())),
                    _mm_cmple_ps(vslox, _mm_load_ps(blk.max_x.as_ptr())),
                );
                let my = _mm_and_ps(
                    _mm_cmpge_ps(vshiy, _mm_load_ps(blk.min_y.as_ptr())),
                    _mm_cmple_ps(vsloy, _mm_load_ps(blk.max_y.as_ptr())),
                );
                let mz = _mm_and_ps(
                    _mm_cmpge_ps(vshiz, _mm_load_ps(blk.min_z.as_ptr())),
                    _mm_cmple_ps(vsloz, _mm_load_ps(blk.max_z.as_ptr())),
                );
                let aabb_m = _mm_and_ps(_mm_and_ps(mx, my), mz);
                if _mm_movemask_ps(aabb_m) == 0 {
                    continue;
                }
                let nx = _mm_load_ps(blk.nx.as_ptr());
                let ny = _mm_load_ps(blk.ny.as_ptr());
                let nz = _mm_load_ps(blk.nz.as_ptr());
                let vd = _mm_load_ps(blk.d.as_ptr());
                let d_old = _mm_sub_ps(
                    _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(nx, vox), _mm_mul_ps(ny, voy)),
                        _mm_mul_ps(nz, voz),
                    ),
                    vd,
                );
                let d_now = _mm_sub_ps(
                    _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(nx, vpx), _mm_mul_ps(ny, vpy)),
                        _mm_mul_ps(nz, vpz),
                    ),
                    vd,
                );
                let plane_ok = _mm_and_ps(
                    _mm_cmpge_ps(d_old, vneg),
                    _mm_and_ps(_mm_cmpge_ps(d_now, vback), _mm_cmplt_ps(d_now, vr)),
                );
                let mut bits =
                    _mm_movemask_ps(_mm_and_ps(aabb_m, plane_ok)) as u32 & (blk.active_mask & 0xF);
                let prev_hits = acc.hits;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    resolve_lane(blk, k, sweep, &mut acc);
                }
                if acc.hits != prev_hits {
                    slo = acc.p.min(old_p) - Vec3::splat(r);
                    shi = acc.p.max(old_p) + Vec3::splat(r);
                    vslox = _mm_set1_ps(slo.x);
                    vsloy = _mm_set1_ps(slo.y);
                    vsloz = _mm_set1_ps(slo.z);
                    vshix = _mm_set1_ps(shi.x);
                    vshiy = _mm_set1_ps(shi.y);
                    vshiz = _mm_set1_ps(shi.z);
                    vpx = _mm_set1_ps(acc.p.x);
                    vpy = _mm_set1_ps(acc.p.y);
                    vpz = _mm_set1_ps(acc.p.z);
                }
            }
        }
        PatchResolve {
            position: acc.p,
            normal: (acc.hits > 0).then(|| acc.normal_sum.normalize_or(Vec3::Y)),
            hits: acc.hits,
        }
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    resolve_blocks_scalar(blocks, old_p, p, r, neg_tol, max_back_pen)
}

/// Accumulator tracking the best wall-over-floor support candidate around a sphere.
#[derive(Clone, Copy, Debug)]
pub struct SupportBest {
    pub wall_dist2: f32,
    pub wall: Option<(Vec3A, f32)>,
    pub floor_dist2: f32,
    pub floor: Option<(Vec3A, f32)>,
    /// Minimum vertical crest rise `(top_y - p.y)` required to treat a steep face as a climbable wall.
    pub min_wall_rise: f32,
}

impl Default for SupportBest {
    fn default() -> Self {
        Self {
            wall_dist2: f32::INFINITY,
            wall: None,
            floor_dist2: f32::INFINITY,
            floor: None,
            min_wall_rise: 0.0,
        }
    }
}

impl SupportBest {
    #[inline(always)]
    pub fn with_min_wall_rise(min_wall_rise: f32) -> Self {
        Self {
            min_wall_rise: min_wall_rise.max(0.0),
            ..Self::default()
        }
    }

    #[inline(always)]
    pub fn consider(&mut self, normal: Vec3, dist2: f32, top_y: f32, p_y: f32, wall_normal_y: f32) {
        if normal.y.abs() < wall_normal_y {
            let rise = (top_y - p_y).max(0.0);
            if rise >= self.min_wall_rise && dist2 < self.wall_dist2 {
                self.wall_dist2 = dist2;
                self.wall = Some((Vec3A::from(normal), rise));
            }
        } else if normal.y >= wall_normal_y && dist2 < self.floor_dist2 {
            self.floor_dist2 = dist2;
            self.floor = Some((Vec3A::from(normal), 0.0));
        }
    }

    #[inline(always)]
    pub fn finish(self) -> Option<(Vec3A, f32)> {
        self.wall.or(self.floor)
    }
}

/// SIMD 4-wide support query over `PatchBlock4` slices (wall-over-floor priority, unclamped `top_y`).
#[inline]
pub fn query_support_blocks(
    blocks: &[PatchBlock4],
    p: Vec3,
    skin: f32,
    wall_normal_y: f32,
    best: &mut SupportBest,
) {
    let skin2 = skin * skin;

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; every `PatchBlock4` field is 16-byte aligned `[f32; 4]`.
        unsafe {
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let vpx = vdupq_n_f32(p.x);
            let vpy = vdupq_n_f32(p.y);
            let vpz = vdupq_n_f32(p.z);
            let vskin2 = vdupq_n_f32(skin2);
            let vneg_skin = vdupq_n_f32(-skin);
            let vskin = vdupq_n_f32(skin);
            for blk in blocks {
                let qx = vmaxq_f32(
                    vminq_f32(vpx, vld1q_f32(blk.max_x.as_ptr())),
                    vld1q_f32(blk.min_x.as_ptr()),
                );
                let qy = vmaxq_f32(
                    vminq_f32(vpy, vld1q_f32(blk.max_y.as_ptr())),
                    vld1q_f32(blk.min_y.as_ptr()),
                );
                let qz = vmaxq_f32(
                    vminq_f32(vpz, vld1q_f32(blk.max_z.as_ptr())),
                    vld1q_f32(blk.min_z.as_ptr()),
                );
                let dx = vsubq_f32(vpx, qx);
                let dy = vsubq_f32(vpy, qy);
                let dz = vsubq_f32(vpz, qz);
                let d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                let nx = vld1q_f32(blk.nx.as_ptr());
                let ny = vld1q_f32(blk.ny.as_ptr());
                let nz = vld1q_f32(blk.nz.as_ptr());
                let d_plane = vsubq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(nx, vpx), ny, vpy), nz, vpz),
                    vld1q_f32(blk.d.as_ptr()),
                );
                let m = vandq_u32(
                    vcleq_f32(d2, vskin2),
                    vandq_u32(vcgeq_f32(d_plane, vneg_skin), vcleq_f32(d_plane, vskin)),
                );
                if vmaxvq_u32(m) == 0 {
                    continue;
                }
                let mut d2_arr = [0.0f32; 4];
                vst1q_f32(d2_arr.as_mut_ptr(), d2);
                let mut bits = vaddvq_u32(vandq_u32(m, lane_bits)) & blk.active_mask;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
                    best.consider(n, d2_arr[k], blk.top_y[k], p.y, wall_normal_y);
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; every `PatchBlock4` field is 16-byte aligned `[f32; 4]`.
        unsafe {
            let vpx = _mm_set1_ps(p.x);
            let vpy = _mm_set1_ps(p.y);
            let vpz = _mm_set1_ps(p.z);
            let vskin2 = _mm_set1_ps(skin2);
            let vneg_skin = _mm_set1_ps(-skin);
            let vskin = _mm_set1_ps(skin);
            for blk in blocks {
                let qx = _mm_max_ps(
                    _mm_min_ps(vpx, _mm_load_ps(blk.max_x.as_ptr())),
                    _mm_load_ps(blk.min_x.as_ptr()),
                );
                let qy = _mm_max_ps(
                    _mm_min_ps(vpy, _mm_load_ps(blk.max_y.as_ptr())),
                    _mm_load_ps(blk.min_y.as_ptr()),
                );
                let qz = _mm_max_ps(
                    _mm_min_ps(vpz, _mm_load_ps(blk.max_z.as_ptr())),
                    _mm_load_ps(blk.min_z.as_ptr()),
                );
                let dx = _mm_sub_ps(vpx, qx);
                let dy = _mm_sub_ps(vpy, qy);
                let dz = _mm_sub_ps(vpz, qz);
                let d2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                    _mm_mul_ps(dz, dz),
                );
                let nx = _mm_load_ps(blk.nx.as_ptr());
                let ny = _mm_load_ps(blk.ny.as_ptr());
                let nz = _mm_load_ps(blk.nz.as_ptr());
                let d_plane = _mm_sub_ps(
                    _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(nx, vpx), _mm_mul_ps(ny, vpy)),
                        _mm_mul_ps(nz, vpz),
                    ),
                    _mm_load_ps(blk.d.as_ptr()),
                );
                let m = _mm_and_ps(
                    _mm_cmple_ps(d2, vskin2),
                    _mm_and_ps(
                        _mm_cmpge_ps(d_plane, vneg_skin),
                        _mm_cmple_ps(d_plane, vskin),
                    ),
                );
                let mut bits = (_mm_movemask_ps(m) as u32) & blk.active_mask;
                if bits == 0 {
                    continue;
                }
                let mut d2_arr = [0.0f32; 4];
                _mm_storeu_ps(d2_arr.as_mut_ptr(), d2);
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
                    best.consider(n, d2_arr[k], blk.top_y[k], p.y, wall_normal_y);
                }
            }
        }
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    for blk in blocks {
        let mut bits = blk.active_mask;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let min = Vec3::new(blk.min_x[k], blk.min_y[k], blk.min_z[k]);
            let max = Vec3::new(blk.max_x[k], blk.max_y[k], blk.max_z[k]);
            let q = p.clamp(min, max);
            let d2 = (p - q).length_squared();
            if d2 > skin2 {
                continue;
            }
            let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
            let d_plane = n.dot(p) - blk.d[k];
            if d_plane >= -skin && d_plane <= skin {
                best.consider(n, d2, blk.top_y[k], p.y, wall_normal_y);
            }
        }
    }
}

/// Four dynamic collider AABBs packed in 16-byte-aligned SoA form for SIMD broadphase culling.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct DynamicBlock4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    pub indices: [u32; 4],
    pub active_mask: u32,
}

impl Default for DynamicBlock4 {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4],
            max_z: [f32::NEG_INFINITY; 4],
            indices: [0; 4],
            active_mask: 0,
        }
    }
}

/// SIMD 4-wide (NEON / SSE2 / scalar) broadphase over [`DynamicBlock4`]s, invoking `visit(dynamic_index)`
/// only for colliders whose AABB overlaps the sphere `[p - r, p + r]`.
#[inline(always)]
pub fn visit_dynamic_blocks(
    blocks: &[DynamicBlock4],
    p: Vec3,
    r: f32,
    mut visit: impl FnMut(usize),
) {
    if blocks.is_empty() {
        return;
    }
    let lo = p - Vec3::splat(r);
    let hi = p + Vec3::splat(r);

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; every `DynamicBlock4` row is 16-byte aligned `[f32; 4]`.
        unsafe {
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let lox = vdupq_n_f32(lo.x);
            let hix = vdupq_n_f32(hi.x);
            let loy = vdupq_n_f32(lo.y);
            let hiy = vdupq_n_f32(hi.y);
            let loz = vdupq_n_f32(lo.z);
            let hiz = vdupq_n_f32(hi.z);
            for blk in blocks {
                let mx = vandq_u32(
                    vcgeq_f32(hix, vld1q_f32(blk.min_x.as_ptr())),
                    vcleq_f32(lox, vld1q_f32(blk.max_x.as_ptr())),
                );
                let my = vandq_u32(
                    vcgeq_f32(hiy, vld1q_f32(blk.min_y.as_ptr())),
                    vcleq_f32(loy, vld1q_f32(blk.max_y.as_ptr())),
                );
                let mz = vandq_u32(
                    vcgeq_f32(hiz, vld1q_f32(blk.min_z.as_ptr())),
                    vcleq_f32(loz, vld1q_f32(blk.max_z.as_ptr())),
                );
                let m = vandq_u32(mx, vandq_u32(my, mz));
                if vmaxvq_u32(m) == 0 {
                    continue;
                }
                let mut bits = vaddvq_u32(vandq_u32(m, lane_bits)) & blk.active_mask;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    // SAFETY: `bits` is masked by `blk.active_mask <= 0xF`, so `k < 4`.
                    visit(*blk.indices.get_unchecked(k) as usize);
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled; every `DynamicBlock4` row is 16-byte aligned `[f32; 4]`.
        unsafe {
            let lox = _mm_set1_ps(lo.x);
            let hix = _mm_set1_ps(hi.x);
            let loy = _mm_set1_ps(lo.y);
            let hiy = _mm_set1_ps(hi.y);
            let loz = _mm_set1_ps(lo.z);
            let hiz = _mm_set1_ps(hi.z);
            for blk in blocks {
                let mx = _mm_and_ps(
                    _mm_cmpge_ps(hix, _mm_load_ps(blk.min_x.as_ptr())),
                    _mm_cmple_ps(lox, _mm_load_ps(blk.max_x.as_ptr())),
                );
                let my = _mm_and_ps(
                    _mm_cmpge_ps(hiy, _mm_load_ps(blk.min_y.as_ptr())),
                    _mm_cmple_ps(loy, _mm_load_ps(blk.max_y.as_ptr())),
                );
                let mz = _mm_and_ps(
                    _mm_cmpge_ps(hiz, _mm_load_ps(blk.min_z.as_ptr())),
                    _mm_cmple_ps(loz, _mm_load_ps(blk.max_z.as_ptr())),
                );
                let mut bits =
                    (_mm_movemask_ps(_mm_and_ps(mx, _mm_and_ps(my, mz))) as u32) & blk.active_mask;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    // SAFETY: `bits` is masked by `blk.active_mask <= 0xF`, so `k < 4`.
                    visit(*blk.indices.get_unchecked(k) as usize);
                }
            }
        }
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        for blk in blocks {
            let mut bits = blk.active_mask;
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if hi.x >= blk.min_x[k]
                    && lo.x <= blk.max_x[k]
                    && hi.y >= blk.min_y[k]
                    && lo.y <= blk.max_y[k]
                    && hi.z >= blk.min_z[k]
                    && lo.z <= blk.max_z[k]
                {
                    visit(blk.indices[k] as usize);
                }
            }
        }
    }
}
