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
    Wasm128,
}
impl Level {
    pub const ALL: [Self; 5] = [
        Self::Scalar,
        Self::Sse2,
        Self::Avx2,
        Self::Neon,
        Self::Wasm128,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "SSE2 x4",
            Self::Avx2 => "AVX2 x8",
            Self::Neon => "NEON x4",
            Self::Wasm128 => "WASM simd128 x4",
        }
    }
    /// Whether this CPU can run the level.
    pub fn available(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Sse2 => cfg!(target_arch = "x86_64"),
            Self::Avx2 => avx2(),
            Self::Neon => cfg!(target_arch = "aarch64"),
            Self::Wasm128 => cfg!(all(target_arch = "wasm32", target_feature = "simd128")),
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
    } else if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
        Level::Wasm128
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
    /// Borrow a sub-range `[range.start..range.end]` of all six streams.
    #[inline]
    pub fn slice(&self, range: core::ops::Range<usize>) -> Boxes<'_> {
        Boxes {
            cx: &self.cx[range.clone()],
            cy: &self.cy[range.clone()],
            cz: &self.cz[range.clone()],
            hx: &self.hx[range.clone()],
            hy: &self.hy[range.clone()],
            hz: &self.hz[range],
        }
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

/// Scalar reference of [`cull_spheres`]: conservative sphere test against six normalized inward planes.
#[inline]
pub fn sphere_in_planes(planes: &[Vec4; 6], c: [f32; 3], r: f32) -> bool {
    let mut inside = true;
    for p in planes {
        let d = ((p.x * c[0] + p.y * c[1]) + (p.z * c[2] + p.w)) + r;
        inside &= d >= 0.0;
    }
    inside
}

#[path = "simd_lanes.rs"]
pub mod lanes;
pub use lanes::*;

/// Minimum box count to split [`cull_boxes`] and [`cull_boxes_slabs`] across scoped threads.
pub const PARALLEL_CULL_BOXES: usize = 65_536;

/// Generic body of [`cull_boxes`] writing into a pre-zeroed `bits` slice (`bits.len() >= boxes.len().div_ceil(64)`).
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_boxes_slice_lanes<V: Lanes>(
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut [u64],
) -> usize {
    let n = boxes.len().min(bits.len().saturating_mul(64));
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
            let mut inside = V::all_true_mask();
            for q in &p {
                let d = q[0]
                    .mul(cx)
                    .add(q[1].mul(cy))
                    .add(q[2].mul(cz).add(q[3]))
                    .add(q[4].mul(hx).add(q[5].mul(hy)).add(q[6].mul(hz)));
                inside = V::and_mask(inside, d.ge_mask(zero));
            }
            let mask_bits = V::movemask(inside);
            bits[i / 64] |= u64::from(mask_bits) << (i % 64);
            count += mask_bits.count_ones() as usize;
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
    // SAFETY: caller upholds `V`.
    unsafe { cull_boxes_slice_lanes::<V>(planes, boxes, bits) }
}
/// Generic body of [`cull_spheres`]. Sets bit `i` of `bits` for every sphere
/// overlapping all six normalized inward planes and returns their number.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_spheres_lanes<V: Lanes>(
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> usize {
    let (cx_s, cy_s, cz_s, r_s) = spheres;
    let n = cx_s.len().min(cy_s.len()).min(cz_s.len()).min(r_s.len());
    bits.clear();
    bits.resize(n.div_ceil(64), 0);
    let mut count = 0;
    let mut i = 0;
    // SAFETY: caller vouches for the instruction set; `i + V::N <= n <=` every stream length.
    unsafe {
        let zero = V::splat(0.0);
        let p = planes.map(|p| [V::splat(p.x), V::splat(p.y), V::splat(p.z), V::splat(p.w)]);
        while i + V::N <= n {
            let cx = V::load(cx_s.as_ptr().add(i));
            let cy = V::load(cy_s.as_ptr().add(i));
            let cz = V::load(cz_s.as_ptr().add(i));
            let r = V::load(r_s.as_ptr().add(i));
            let mut inside = V::all_true_mask();
            for q in &p {
                let d = q[0]
                    .mul(cx)
                    .add(q[1].mul(cy))
                    .add(q[2].mul(cz).add(q[3]))
                    .add(r);
                inside = V::and_mask(inside, d.ge_mask(zero));
            }
            let mask_bits = V::movemask(inside);
            bits[i / 64] |= u64::from(mask_bits) << (i % 64);
            count += mask_bits.count_ones() as usize;
            i += V::N;
        }
    }
    while i < n {
        let inside = sphere_in_planes(planes, [cx_s[i], cy_s[i], cz_s[i]], r_s[i]);
        bits[i / 64] |= u64::from(inside) << (i % 64);
        count += usize::from(inside);
        i += 1;
    }
    count
}
/// Generic body of [`cull_boxes_slabs`] writing into four pre-zeroed `bits` slices.
///
/// # Safety
/// The CPU must support the instruction set of `V`.
#[inline(always)]
pub unsafe fn cull_boxes_slabs_slice_lanes<V: Lanes>(
    slabs: &Slabs4,
    boxes: Boxes<'_>,
    bits: &mut [&mut [u64]; 4],
) {
    let min_words = bits.iter().map(|b| b.len()).min().unwrap_or(0);
    let n = boxes.len().min(min_words.saturating_mul(64));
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
        let slab_min: [[V; 3]; 4] = core::array::from_fn(|k| {
            [
                V::splat(slabs.min[0][k]),
                V::splat(slabs.min[1][k]),
                V::splat(slabs.min[2][k]),
            ]
        });
        let slab_max: [[V; 3]; 4] = core::array::from_fn(|k| {
            [
                V::splat(slabs.max[0][k]),
                V::splat(slabs.max[1][k]),
                V::splat(slabs.max[2][k]),
            ]
        });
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
                let mut hit = hi[0].ge_mask(slab_min[k][0]);
                hit = V::and_mask(hit, slab_max[k][0].ge_mask(lo[0]));
                hit = V::and_mask(hit, hi[1].ge_mask(slab_min[k][1]));
                hit = V::and_mask(hit, slab_max[k][1].ge_mask(lo[1]));
                hit = V::and_mask(hit, hi[2].ge_mask(slab_min[k][2]));
                hit = V::and_mask(hit, slab_max[k][2].ge_mask(lo[2]));
                out[i / 64] |= u64::from(V::movemask(hit)) << (i % 64);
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
    let [b0, b1, b2, b3] = bits;
    let mut slices: [&mut [u64]; 4] = [
        b0.as_mut_slice(),
        b1.as_mut_slice(),
        b2.as_mut_slice(),
        b3.as_mut_slice(),
    ];
    // SAFETY: caller upholds `V`.
    unsafe { cull_boxes_slabs_slice_lanes::<V>(slabs, boxes, &mut slices) }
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

/// [`cull_spheres`] on eight spheres per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_spheres_avx2(
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_spheres_lanes::<core::arch::x86_64::__m256>(planes, spheres, bits) }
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_boxes_lanes::<core::arch::wasm32::v128>(planes, boxes, bits) })
        }
        _ => None,
    }
}
/// Run [`cull_spheres`] at one specific level. `None` when this CPU lacks it.
pub fn cull_spheres_with(
    level: Level,
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> Option<usize> {
    if !level.available() {
        return None;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => Some(unsafe { cull_spheres_lanes::<f32>(planes, spheres, bits) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => {
            Some(unsafe { cull_spheres_lanes::<core::arch::x86_64::__m128>(planes, spheres, bits) })
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => Some(unsafe { cull_spheres_avx2(planes, spheres, bits) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => Some(unsafe {
            cull_spheres_lanes::<core::arch::aarch64::float32x4_t>(planes, spheres, bits)
        }),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_spheres_lanes::<core::arch::wasm32::v128>(planes, spheres, bits) })
        }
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            cull_boxes_slabs_lanes::<core::arch::wasm32::v128>(slabs, boxes, bits)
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            transform_boxes_lanes::<core::arch::wasm32::v128>(world, src, dst)
        },
        _ => return false,
    }
    true
}
/// Transform object-space boxes into world-space boxes with the widest instruction set.
pub fn transform_boxes(world: &Affine3A, src: Boxes<'_>, dst: BoxesMut<'_>) {
    transform_boxes_with(level(), world, src, dst);
}
/// [`cull_boxes_slice_lanes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slice_avx2(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut [u64]) -> usize {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slice_lanes::<core::arch::x86_64::__m256>(planes, boxes, bits) }
}
/// [`cull_boxes_slabs_slice_lanes`] on eight boxes per step.
///
/// # Safety
/// The CPU must support AVX2 (see [`avx2`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn cull_boxes_slabs_slice_avx2(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [&mut [u64]; 4]) {
    // SAFETY: this function is compiled for, and only reachable with, AVX2.
    unsafe { cull_boxes_slabs_slice_lanes::<core::arch::x86_64::__m256>(slabs, boxes, bits) }
}
/// Run [`cull_boxes_slice_lanes`] at one specific level into a pre-zeroed slice.
pub fn cull_boxes_slice_with(
    level: Level,
    planes: &[Vec4; 6],
    boxes: Boxes<'_>,
    bits: &mut [u64],
) -> Option<usize> {
    if !level.available() {
        return None;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => Some(unsafe { cull_boxes_slice_lanes::<f32>(planes, boxes, bits) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => Some(unsafe {
            cull_boxes_slice_lanes::<core::arch::x86_64::__m128>(planes, boxes, bits)
        }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => Some(unsafe { cull_boxes_slice_avx2(planes, boxes, bits) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => Some(unsafe {
            cull_boxes_slice_lanes::<core::arch::aarch64::float32x4_t>(planes, boxes, bits)
        }),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => {
            Some(unsafe { cull_boxes_slice_lanes::<core::arch::wasm32::v128>(planes, boxes, bits) })
        }
        _ => None,
    }
}
/// Run [`cull_boxes_slabs_slice_lanes`] at one specific level into four pre-zeroed slices.
pub fn cull_boxes_slabs_slice_with(
    level: Level,
    slabs: &Slabs4,
    boxes: Boxes<'_>,
    bits: &mut [&mut [u64]; 4],
) -> bool {
    if !level.available() {
        return false;
    }
    match level {
        // SAFETY: scalar lanes need no instruction set.
        Level::Scalar => unsafe { cull_boxes_slabs_slice_lanes::<f32>(slabs, boxes, bits) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Level::Sse2 => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::x86_64::__m128>(slabs, boxes, bits)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `available` detected AVX2 on this CPU.
        Level::Avx2 => unsafe { cull_boxes_slabs_slice_avx2(slabs, boxes, bits) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        Level::Neon => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::aarch64::float32x4_t>(slabs, boxes, bits)
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with wasm32 `simd128`.
        Level::Wasm128 => unsafe {
            cull_boxes_slabs_slice_lanes::<core::arch::wasm32::v128>(slabs, boxes, bits)
        },
        _ => return false,
    }
    true
}
/// Frustum-cull boxes with the widest instruction set of this CPU, splitting across
/// scoped threads on 512-box (8 `u64`-word) boundaries from [`PARALLEL_CULL_BOXES`] boxes.
pub fn cull_boxes(planes: &[Vec4; 6], boxes: Boxes<'_>, bits: &mut Vec<u64>) -> usize {
    let n = boxes.len();
    let lvl = level();
    if n >= PARALLEL_CULL_BOXES {
        let workers = std::thread::available_parallelism()
            .map_or(1, |p| p.get())
            .min(8);
        if workers > 1 {
            let words = n.div_ceil(64);
            bits.clear();
            bits.resize(words, 0);
            let chunk_words = words.div_ceil(workers).div_ceil(8) * 8;
            let mut counts = [0usize; 8];
            std::thread::scope(|scope| {
                for ((ci, dst), out_count) in bits
                    .chunks_mut(chunk_words)
                    .enumerate()
                    .zip(counts.iter_mut())
                {
                    let start = ci * chunk_words * 64;
                    let end = (start + dst.len() * 64).min(n);
                    let sub = boxes.slice(start..end);
                    scope.spawn(move || {
                        *out_count = cull_boxes_slice_with(lvl, planes, sub, dst).unwrap_or(0);
                    });
                }
            });
            return counts.iter().sum();
        }
    }
    cull_boxes_with(lvl, planes, boxes, bits).unwrap_or(0)
}
/// Frustum-cull bounding spheres against six normalized inward-facing planes with
/// the widest instruction set of this CPU. Returns the number of set bits.
pub fn cull_spheres(
    planes: &[Vec4; 6],
    spheres: (&[f32], &[f32], &[f32], &[f32]),
    bits: &mut Vec<u64>,
) -> usize {
    cull_spheres_with(level(), planes, spheres, bits).unwrap_or(0)
}
/// Test boxes against up to four slab boxes at once with the widest instruction
/// set of this CPU, splitting across scoped threads from [`PARALLEL_CULL_BOXES`] boxes.
pub fn cull_boxes_slabs(slabs: &Slabs4, boxes: Boxes<'_>, bits: &mut [Vec<u64>; 4]) {
    let n = boxes.len();
    let lvl = level();
    if n >= PARALLEL_CULL_BOXES {
        let workers = std::thread::available_parallelism()
            .map_or(1, |p| p.get())
            .min(8);
        if workers > 1 {
            let words = n.div_ceil(64);
            for b in bits.iter_mut() {
                b.clear();
                b.resize(words, 0);
            }
            let chunk_words = words.div_ceil(workers).div_ceil(8) * 8;
            let [b0, b1, b2, b3] = bits;
            let mut c0 = b0.chunks_mut(chunk_words);
            let mut c1 = b1.chunks_mut(chunk_words);
            let mut c2 = b2.chunks_mut(chunk_words);
            let mut c3 = b3.chunks_mut(chunk_words);
            std::thread::scope(|scope| {
                let mut ci = 0usize;
                while let (Some(d0), Some(d1), Some(d2), Some(d3)) =
                    (c0.next(), c1.next(), c2.next(), c3.next())
                {
                    let start = ci * chunk_words * 64;
                    let end = (start + d0.len() * 64).min(n);
                    let sub = boxes.slice(start..end);
                    scope.spawn(move || {
                        let mut dst = [d0, d1, d2, d3];
                        cull_boxes_slabs_slice_with(lvl, slabs, sub, &mut dst);
                    });
                    ci += 1;
                }
            });
            return;
        }
    }
    cull_boxes_slabs_with(lvl, slabs, boxes, bits);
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

#[path = "simd_pack.rs"]
pub mod pack;
pub use pack::*;
