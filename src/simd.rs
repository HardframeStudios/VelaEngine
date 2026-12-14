//! Data-parallel culling kernels over structure-of-arrays boxes.
//!
//! Each test is written once as a generic kernel and instantiated for SSE2 and
//! AVX2 (`x86_64`), NEON (`aarch64`) and plain scalar code. There is no fused
//! multiply-add and the evaluation order is fixed, so every path returns the
//! same bits as the scalar reference on every CPU. A NaN coordinate fails every
//! test: retained tables use a NaN center for rows that must never draw.
use glam::{Affine3A, Vec3, Vec4};

/// Instruction set behind the dispatching kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Scalar,
    Sse2,
    Avx2,
    Neon,
}
impl Level {
    pub const ALL: [Self; 4] = [Self::Scalar, Self::Sse2, Self::Avx2, Self::Neon];
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "SSE2 x4",
            Self::Avx2 => "AVX2 x8",
            Self::Neon => "NEON x4",
        }
    }
    /// Whether this CPU can run the level.
    pub fn available(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Sse2 => cfg!(target_arch = "x86_64"),
            Self::Avx2 => avx2(),
            Self::Neon => cfg!(target_arch = "aarch64"),
        }
    }
}
/// The widest level available on this CPU. Detection is cached by the standard library.
pub fn level() -> Level {
    if avx2() {
        Level::Avx2
    } else if cfg!(target_arch = "x86_64") {
        Level::Sse2
    } else if cfg!(target_arch = "aarch64") {
        Level::Neon
    } else {
        Level::Scalar
    }
}
pub fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Axis-aligned boxes as six parallel streams: centers and half sizes.
#[derive(Clone, Copy, Debug)]
pub struct Boxes<'a> {
    pub cx: &'a [f32],
    pub cy: &'a [f32],
    pub cz: &'a [f32],
    pub hx: &'a [f32],
    pub hy: &'a [f32],
    pub hz: &'a [f32],
}
impl Boxes<'_> {
    /// Number of complete boxes: the shortest stream.
    pub fn len(&self) -> usize {
        self.cx
            .len()
            .min(self.cy.len())
            .min(self.cz.len())
            .min(self.hx.len())
            .min(self.hy.len())
            .min(self.hz.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn center(&self, i: usize) -> [f32; 3] {
        [self.cx[i], self.cy[i], self.cz[i]]
    }
    pub fn half(&self, i: usize) -> [f32; 3] {
        [self.hx[i], self.hy[i], self.hz[i]]
    }
}

/// Mutable axis-aligned boxes as six parallel streams: centers and half sizes.
#[derive(Debug)]
pub struct BoxesMut<'a> {
    pub cx: &'a mut [f32],
    pub cy: &'a mut [f32],
    pub cz: &'a mut [f32],
    pub hx: &'a mut [f32],
    pub hy: &'a mut [f32],
    pub hz: &'a mut [f32],
}
impl BoxesMut<'_> {
    /// Number of complete boxes: the shortest stream.
    pub fn len(&self) -> usize {
        self.cx
            .len()
            .min(self.cy.len())
            .min(self.cz.len())
            .min(self.hx.len())
            .min(self.hy.len())
            .min(self.hz.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Up to four boxes that share one basis, as per-axis intervals: the light-space
/// boxes of shadow cascades. `abs` holds the component-wise absolute `rows`.
#[derive(Clone, Copy, Debug)]
pub struct Slabs4 {
    pub rows: [Vec3; 3],
    pub abs: [Vec3; 3],
    pub min: [[f32; 4]; 3],
    pub max: [[f32; 4]; 3],
    /// Bit `k` enables box `k`.
    pub active: u8,
}

/// Scalar reference of [`cull_boxes`]: conservative box test against six inward planes.
#[inline]
pub fn box_in_planes(planes: &[Vec4; 6], c: [f32; 3], h: [f32; 3]) -> bool {
    let mut inside = true;
    for p in planes {
        let d = ((p.x * c[0] + p.y * c[1]) + (p.z * c[2] + p.w))
            + ((p.x.abs() * h[0] + p.y.abs() * h[1]) + p.z.abs() * h[2]);
        inside &= d >= 0.0;
    }
    inside
}
/// Whether a box lies entirely inside six inward planes: nothing of it can be culled.
#[inline]
pub fn box_inside_planes(planes: &[Vec4; 6], c: [f32; 3], h: [f32; 3]) -> bool {
    let mut inside = true;
    for p in planes {
        let d = ((p.x * c[0] + p.y * c[1]) + (p.z * c[2] + p.w))
            - ((p.x.abs() * h[0] + p.y.abs() * h[1]) + p.z.abs() * h[2]);
        inside &= d >= 0.0;
    }
    inside
}
/// Scalar reference of [`cull_boxes_slabs`]: bit `k` is set when the box overlaps slab box `k`.
#[inline]
pub fn box_in_slabs(s: &Slabs4, c: [f32; 3], h: [f32; 3]) -> u8 {
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for a in 0..3 {
        let (r, e) = (s.rows[a], s.abs[a]);
        let center = (r.x * c[0] + r.y * c[1]) + r.z * c[2];
        let extent = (e.x * h[0] + e.y * h[1]) + e.z * h[2];
        lo[a] = center - extent;
        hi[a] = center + extent;
    }
    let mut mask = 0;
    for k in 0..4 {
        let hit = (0..3).all(|a| hi[a] >= s.min[a][k] && lo[a] <= s.max[a][k]);
        mask |= u8::from(hit) << k;
    }
    mask & s.active
}
/// Scalar reference of [`transform_boxes`]: transform one box `(c, h)` by `world`.
#[inline]
pub fn transform_box(world: &Affine3A, c: [f32; 3], h: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let (x, y, z, t) = (
        world.matrix3.x_axis,
        world.matrix3.y_axis,
        world.matrix3.z_axis,
        world.translation,
    );
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    (
        [
            (((x.x * c[0]) + (y.x * c[1])) + (z.x * c[2])) + t.x,
            (((x.y * c[0]) + (y.y * c[1])) + (z.y * c[2])) + t.y,
            (((x.z * c[0]) + (y.z * c[1])) + (z.z * c[2])) + t.z,
        ],
        [
            ((ax.x * h[0]) + (ay.x * h[1])) + (az.x * h[2]),
            ((ax.y * h[0]) + (ay.y * h[1])) + (az.y * h[2]),
            ((ax.z * h[0]) + (ay.z * h[1])) + (az.z * h[2]),
        ],
    )
}

/// One register of `N` floats.
///
/// # Safety
/// Every method requires a CPU that supports the instruction set of `Self`.
/// `load` also requires `N` readable floats at `src`.
pub trait Lanes: Copy {
    const N: usize;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn splat(v: f32) -> Self;
    /// # Safety
    /// See [`Lanes`]. `src` must point to `N` readable floats.
    unsafe fn load(src: *const f32) -> Self;
    /// # Safety
    /// See [`Lanes`]. `dst` must point to `N` writable floats.
    unsafe fn store(self, dst: *mut f32);
    /// # Safety
    /// See [`Lanes`].
    unsafe fn add(self, o: Self) -> Self;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn sub(self, o: Self) -> Self;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn mul(self, o: Self) -> Self;
    /// Bit `i` is set when lane `i` of `self` is `>=` lane `i` of `o`. False for NaN.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn ge(self, o: Self) -> u32;
}
/// Scalar lanes: the reference instantiation and the fallback for other targets.
impl Lanes for f32 {
    const N: usize = 1;
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        v
    }
    #[inline(always)]
    unsafe fn load(src: *const f32) -> Self {
        // SAFETY: the caller provides one readable float.
        unsafe { *src }
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f32) {
        // SAFETY: the caller provides one writable float.
        unsafe { *dst = self }
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    unsafe fn ge(self, o: Self) -> u32 {
        u32::from(self >= o)
    }
}
#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::Lanes;
    use core::arch::x86_64::{
        __m128, __m256, _CMP_GE_OQ, _mm_add_ps, _mm_cmpge_ps, _mm_loadu_ps, _mm_movemask_ps,
        _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps, _mm256_add_ps, _mm256_cmp_ps,
        _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    impl Lanes for __m128 {
        const N: usize = 4;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: SSE2 as above; the caller provides four readable floats; unaligned load.
            unsafe { _mm_loadu_ps(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: SSE2 as above; the caller provides four writable floats; unaligned store.
            unsafe { _mm_storeu_ps(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn ge(self, o: Self) -> u32 {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_movemask_ps(_mm_cmpge_ps(self, o)) as u32 }
        }
    }
    impl Lanes for __m256 {
        const N: usize = 8;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: AVX as above; the caller provides eight readable floats; unaligned load.
            unsafe { _mm256_loadu_ps(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: AVX as above; the caller provides eight writable floats; unaligned store.
            unsafe { _mm256_storeu_ps(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn ge(self, o: Self) -> u32 {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(self, o)) as u32 }
        }
    }
}
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::Lanes;
    use core::arch::aarch64::{
        float32x4_t, vaddq_f32, vaddvq_u32, vandq_u32, vcgeq_f32, vdupq_n_f32, vld1q_f32,
        vld1q_u32, vmulq_f32, vst1q_f32, vsubq_f32,
    };
    pub const LANE_BITS: [u32; 4] = [1, 2, 4, 8];
    impl Lanes for float32x4_t {
        const N: usize = 4;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vdupq_n_f32(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: the caller provides four readable floats.
            unsafe { vld1q_f32(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: NEON is mandatory on aarch64; the caller provides four writable floats.
            unsafe { vst1q_f32(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vaddq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vsubq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vmulq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn ge(self, o: Self) -> u32 {
            // SAFETY: NEON is mandatory on aarch64; `LANE_BITS` is four readable `u32`.
            unsafe { vaddvq_u32(vandq_u32(vcgeq_f32(self, o), vld1q_u32(LANE_BITS.as_ptr()))) }
        }
    }
}

/// Generic body of [`cull_boxes`]. Sets bit `i` of `bits` for every box inside
/// all six planes and returns their number.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_boxes_lanes<V: Lanes>(
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut Vec<u64>,
) -> usize {
    let n = boxes.len();
    bits.clear();
    bits.resize(n.div_ceil(64), 0);
    let mut count = 0;
    let mut i = 0;
    // SAFETY: the caller vouches for the instruction set. Every load reads `V::N`
    // floats starting at `i`, and `i + V::N <= n <=` the length of each stream.
    unsafe {
        let zero = V::splat(0.0);
        let p = planes.map(|p| {
            [
                V::splat(p.x),
                V::splat(p.y),
                V::splat(p.z),
                V::splat(p.w),
                V::splat(p.x.abs()),
                V::splat(p.y.abs()),
                V::splat(p.z.abs()),
            ]
        });
        while i + V::N <= n {
            let (cx, cy, cz) = (
                V::load(boxes.cx.as_ptr().add(i)),
                V::load(boxes.cy.as_ptr().add(i)),
                V::load(boxes.cz.as_ptr().add(i)),
            );
            let (hx, hy, hz) = (
                V::load(boxes.hx.as_ptr().add(i)),
                V::load(boxes.hy.as_ptr().add(i)),
                V::load(boxes.hz.as_ptr().add(i)),
            );
            let mut inside = u32::MAX >> (32 - V::N);
            for q in &p {
                let d = q[0]
                    .mul(cx)
                    .add(q[1].mul(cy))
                    .add(q[2].mul(cz).add(q[3]))
                    .add(q[4].mul(hx).add(q[5].mul(hy)).add(q[6].mul(hz)));
                inside &= d.ge(zero);
            }
            bits[i / 64] |= u64::from(inside) << (i % 64);
            count += inside.count_ones() as usize;
            i += V::N;
        }
    }
    while i < n {
        let inside = box_in_planes(planes, boxes.center(i), boxes.half(i));
        bits[i / 64] |= u64::from(inside) << (i % 64);
        count += usize::from(inside);
        i += 1;
    }
    count
}
/// Generic body of [`cull_boxes_slabs`]. `bits[k]` receives the boxes that overlap slab box `k`.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_boxes_slabs_lanes<V: Lanes>(
    slabs: &Slabs4,
    boxes: Boxes<'_>,
    bits: &mut [Vec<u64>; 4],
) {
    let n = boxes.len();
    for b in bits.iter_mut() {
        b.clear();
        b.resize(n.div_ceil(64), 0);
    }
    let mut i = 0;
    // SAFETY: the caller vouches for the instruction set. Every load reads `V::N`
    // floats starting at `i`, and `i + V::N <= n <=` the length of each stream.
    unsafe {
        let rows = slabs
            .rows
            .map(|r| [V::splat(r.x), V::splat(r.y), V::splat(r.z)]);
        let abs = slabs
            .abs
            .map(|r| [V::splat(r.x), V::splat(r.y), V::splat(r.z)]);
        while i + V::N <= n {
            let c = [
                V::load(boxes.cx.as_ptr().add(i)),
                V::load(boxes.cy.as_ptr().add(i)),
                V::load(boxes.cz.as_ptr().add(i)),
            ];
            let h = [
                V::load(boxes.hx.as_ptr().add(i)),
                V::load(boxes.hy.as_ptr().add(i)),
                V::load(boxes.hz.as_ptr().add(i)),
            ];
            let mut lo = c;
            let mut hi = c;
            for a in 0..3 {
                let center = rows[a][0]
                    .mul(c[0])
                    .add(rows[a][1].mul(c[1]))
                    .add(rows[a][2].mul(c[2]));
                let extent = abs[a][0]
                    .mul(h[0])
                    .add(abs[a][1].mul(h[1]))
                    .add(abs[a][2].mul(h[2]));
                lo[a] = center.sub(extent);
                hi[a] = center.add(extent);
            }
            for (k, out) in bits.iter_mut().enumerate() {
                if slabs.active & (1 << k) == 0 {
                    continue;
                }
                let mut hit = u32::MAX >> (32 - V::N);
                for a in 0..3 {
                    hit &= hi[a].ge(V::splat(slabs.min[a][k]));
                    hit &= V::splat(slabs.max[a][k]).ge(lo[a]);
                }
                out[i / 64] |= u64::from(hit) << (i % 64);
            }
            i += V::N;
        }
    }
    while i < n {
        let mask = box_in_slabs(slabs, boxes.center(i), boxes.half(i));
        for (k, out) in bits.iter_mut().enumerate() {
            out[i / 64] |= u64::from((mask >> k) & 1) << (i % 64);
        }
        i += 1;
    }
}
/// Generic body of [`transform_boxes`]: move every box of `src` into `dst` by `world`.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn transform_boxes_lanes<V: Lanes>(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    let n = src.len().min(dst.len());
    let (x, y, z, t) = (
        world.matrix3.x_axis,
        world.matrix3.y_axis,
        world.matrix3.z_axis,
        world.translation,
    );
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    let mut i = 0;
    // SAFETY: the caller vouches for the instruction set. Every load/store accesses
    // `V::N` floats starting at `i`, and `i + V::N <= n <=` every stream length.
    // `src` and `dst` are disjoint borrows (shared vs mutable slices).
    unsafe {
        let (xx, xy, xz) = (V::splat(x.x), V::splat(x.y), V::splat(x.z));
        let (yx, yy, yz) = (V::splat(y.x), V::splat(y.y), V::splat(y.z));
        let (zx, zy, zz) = (V::splat(z.x), V::splat(z.y), V::splat(z.z));
        let (tx, ty, tz) = (V::splat(t.x), V::splat(t.y), V::splat(t.z));
        let (axx, axy, axz) = (V::splat(ax.x), V::splat(ax.y), V::splat(ax.z));
        let (ayx, ayy, ayz) = (V::splat(ay.x), V::splat(ay.y), V::splat(ay.z));
        let (azx, azy, azz) = (V::splat(az.x), V::splat(az.y), V::splat(az.z));
        while i + V::N <= n {
            let (cx, cy, cz) = (
                V::load(src.cx.as_ptr().add(i)),
                V::load(src.cy.as_ptr().add(i)),
                V::load(src.cz.as_ptr().add(i)),
            );
            let (hx, hy, hz) = (
                V::load(src.hx.as_ptr().add(i)),
                V::load(src.hy.as_ptr().add(i)),
                V::load(src.hz.as_ptr().add(i)),
            );
            xx.mul(cx)
                .add(yx.mul(cy))
                .add(zx.mul(cz))
                .add(tx)
                .store(dst.cx.as_mut_ptr().add(i));
            xy.mul(cx)
                .add(yy.mul(cy))
                .add(zy.mul(cz))
                .add(ty)
                .store(dst.cy.as_mut_ptr().add(i));
            xz.mul(cx)
                .add(yz.mul(cy))
                .add(zz.mul(cz))
                .add(tz)
                .store(dst.cz.as_mut_ptr().add(i));
            axx.mul(hx)
                .add(ayx.mul(hy))
                .add(azx.mul(hz))
                .store(dst.hx.as_mut_ptr().add(i));
            axy.mul(hx)
                .add(ayy.mul(hy))
                .add(azy.mul(hz))
                .store(dst.hy.as_mut_ptr().add(i));
            axz.mul(hx)
                .add(ayz.mul(hy))
                .add(azz.mul(hz))
                .store(dst.hz.as_mut_ptr().add(i));
            i += V::N;
        }
    }
    while i < n {
        let (c, h) = transform_box(world, src.center(i), src.half(i));
        [dst.cx[i], dst.cy[i], dst.cz[i]] = c;
        [dst.hx[i], dst.hy[i], dst.hz[i]] = h;
        i += 1;
    }
}

/// [`cull_boxes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_avx2(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_lanes::<core::arch::x86_64::__m256>(planes, boxes, bits) }
}
/// [`cull_boxes_slabs`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slabs_avx2(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [Vec<u64>; 4]) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slabs_lanes::<core::arch::x86_64::__m256>(slabs, boxes, bits) }
}
/// [`transform_boxes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn transform_boxes_avx2(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { transform_boxes_lanes::<core::arch::x86_64::__m256>(world, src, dst) }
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
        _ => return false,
    }
    true
}
/// Transform object-space boxes into world-space boxes with the widest instruction set.
pub fn transform_boxes(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    transform_boxes_with(level(), world, src, dst);
}
/// Frustum-cull boxes with the widest instruction set of this CPU. Bit `i` of
/// `bits` (resized to fit) is set for every box that touches the inside of all
/// six inward-facing planes. Returns the number of set bits.
pub fn cull_boxes(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    cull_boxes_with(level(), planes, boxes, bits).unwrap_or(0)
}
/// Test boxes against up to four slab boxes at once with the widest instruction
/// set of this CPU. `bits[k]` (resized to fit) receives the boxes overlapping box `k`.
pub fn cull_boxes_slabs(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [Vec<u64>; 4]) {
    cull_boxes_slabs_with(level(), slabs, boxes, bits);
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

#[path = "simd_math.rs"]
pub mod math;
pub use math::*;
