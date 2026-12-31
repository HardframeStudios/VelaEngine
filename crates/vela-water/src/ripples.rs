//! Linear shallow-water perturbations with reflecting walls. A one-cell
//! Neumann halo lets the entire interior run as one stencil, including tails.
use crate::Surface;
use glam::{Vec2, Vec3};

#[derive(Clone)]
pub struct Ripples {
    pub width: usize,
    pub height: usize,
    pub spacing: f32,
    pub origin: Vec2,
    pub speed: f32,
    pub damping: f32,
    pub elevation: Vec<f32>,
    pub velocity: Vec<f32>,
    pub next: Vec<f32>,
    /// Optional precomputed 1-stream Neumann neighbor-degree mask (`len == height * (width + 2) - 2`).
    /// Empty when unmasked (zero overhead). When non-empty: `>= 0.0` holds the count of fluid
    /// 4-neighbors for fluid cells, and `-1.0` marks solid obstacles / halo columns.
    pub degree: Vec<f32>,
}
impl Ripples {
    pub fn new(width: usize, height: usize, spacing: f32, depth: f32) -> Option<Self> {
        if width.min(height) < 2
            || !spacing.is_finite()
            || spacing <= 0.
            || !(9.81 * depth).is_finite()
            || depth <= 0.
        {
            return None;
        }
        let n = width.checked_add(2)?.checked_mul(height.checked_add(2)?)?;
        if n > isize::MAX as usize / size_of::<f32>() {
            return None;
        }
        Some(Self {
            width,
            height,
            spacing,
            origin: Vec2::ZERO,
            speed: (9.81 * depth).sqrt(),
            damping: 0.8,
            elevation: vec![0.; n],
            velocity: vec![0.; n],
            next: vec![0.; n],
            degree: Vec::new(),
        })
    }
    pub fn index(&self, x: usize, y: usize) -> usize {
        (y + 1) * (self.width + 2) + x + 1
    }
    pub fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.elevation
            .chunks_exact(self.width + 2)
            .skip(1)
            .take(self.height)
            .map(|r| &r[1..=self.width])
    }
    /// Copy all `width * height` interior elevations (stripping the 1-cell Neumann halo)
    /// into a contiguous row-major slice for `R32Float` GPU upload. Returns `false` if
    /// `dst.len() < width * height`.
    pub fn pack_interior(&self, dst: &mut [f32]) -> bool {
        let total = self.width * self.height;
        if dst.len() < total {
            return false;
        }
        for (y, row) in self.rows().enumerate() {
            let off = y * self.width;
            dst[off..off + self.width].copy_from_slice(row);
        }
        true
    }
    /// Copy interior `[elevation, velocity]` into `WaterPatch::cells`-compatible `[f32; 4]`
    /// records (preserving existing `.z` dye and `.w` foam channels). Returns `false` if
    /// `cells.len() < width * height`.
    pub fn write_water_cells(&self, cells: &mut [[f32; 4]]) -> bool {
        let total = self.width * self.height;
        if cells.len() < total {
            return false;
        }
        let stride = self.width + 2;
        for y in 0..self.height {
            let src_off = (y + 1) * stride + 1;
            let dst_off = y * self.width;
            let h_row = &self.elevation[src_off..src_off + self.width];
            let v_row = &self.velocity[src_off..src_off + self.width];
            let dst_row = &mut cells[dst_off..dst_off + self.width];
            for ((cell, &h), &v) in dst_row.iter_mut().zip(h_row).zip(v_row) {
                cell[0] = h;
                cell[1] = v;
            }
        }
        true
    }
    /// Shift the sliding ripple window by `(dx, dy)` cells in-place with zero heap allocations,
    /// updating `self.origin += Vec2::new(dx as f32, dy as f32) * self.spacing` and zeroing newly
    /// uncovered cells (`new[x, y] = old[x + dx, y + dy]`).
    ///
    /// When a solid obstacle mask is active (`!self.degree.is_empty()`), this also shifts existing
    /// solid cells by `(dx, dy)`, marks newly exposed border cells open-fluid (`0.0`), and
    /// recomputes exact 4-neighbor fluid degree counts so wall reflections stay world-anchored
    /// until the caller refreshes newly uncovered border obstacles via [`Self::set_solid_mask`].
    pub fn shift_cells(&mut self, dx: isize, dy: isize) {
        if dx == 0 && dy == 0 {
            return;
        }
        self.origin += Vec2::new(dx as f32 * self.spacing, dy as f32 * self.spacing);
        let w = self.width;
        let h = self.height;
        let stride = w + 2;
        if dx.unsigned_abs() >= w || dy.unsigned_abs() >= h {
            self.elevation.fill(0.);
            self.velocity.fill(0.);
            self.next.fill(0.);
            if !self.degree.is_empty() {
                self.degree.fill(-1.0);
                for y in 0..h {
                    for x in 0..w {
                        let deg = f32::from(
                            u8::from(x > 0)
                                + u8::from(x + 1 < w)
                                + u8::from(y > 0)
                                + u8::from(y + 1 < h),
                        );
                        self.degree[y * stride + x] = deg;
                    }
                }
            }
            return;
        }
        let shift_buf = |buf: &mut [f32]| {
            let copy_w = w - dx.unsigned_abs();
            let src_x0 = if dx > 0 { 1 + dx as usize } else { 1 };
            let dst_x0 = if dx > 0 { 1 } else { 1 + (-dx) as usize };
            let row_step = |buf: &mut [f32], y: usize| {
                let dst_row = (y + 1) * stride;
                let src_y = y as isize + dy;
                if src_y < 0 || src_y >= h as isize {
                    buf[dst_row + 1..dst_row + 1 + w].fill(0.);
                } else {
                    let src_row = (src_y as usize + 1) * stride;
                    buf.copy_within(
                        src_row + src_x0..src_row + src_x0 + copy_w,
                        dst_row + dst_x0,
                    );
                    if dst_x0 > 1 {
                        buf[dst_row + 1..dst_row + dst_x0].fill(0.);
                    }
                    let tail = dst_x0 + copy_w;
                    if tail < 1 + w {
                        buf[dst_row + tail..dst_row + 1 + w].fill(0.);
                    }
                }
            };
            if dy > 0 || (dy == 0 && dx > 0) {
                for y in 0..h {
                    row_step(buf, y);
                }
            } else {
                for y in (0..h).rev() {
                    row_step(buf, y);
                }
            }
        };
        shift_buf(&mut self.elevation);
        shift_buf(&mut self.velocity);
        if self.degree.is_empty() {
            // Re-mirror outer 1-cell Neumann halo rows and columns.
            for y in 1..=h {
                let row = y * stride;
                self.elevation[row] = self.elevation[row + 1];
                self.elevation[row + w + 1] = self.elevation[row + w];
            }
            self.elevation.copy_within(stride..stride * 2, 0);
            self.elevation
                .copy_within(h * stride..(h + 1) * stride, (h + 1) * stride);
        } else {
            // Shift `self.degree` solid/fluid classification by `(dx, dy)` in-place; newly exposed
            // border cells become open fluid (`0.0`), inter-row halo columns stay `-1.0`.
            let copy_w = w - dx.unsigned_abs();
            let src_x0 = if dx > 0 { dx as usize } else { 0 };
            let dst_x0 = if dx > 0 { 0 } else { (-dx) as usize };
            let shift_deg_row = |deg: &mut [f32], y: usize| {
                let dst_row = y * stride;
                let src_y = y as isize + dy;
                if src_y < 0 || src_y >= h as isize {
                    deg[dst_row..dst_row + w].fill(0.);
                } else {
                    let src_row = src_y as usize * stride;
                    deg.copy_within(
                        src_row + src_x0..src_row + src_x0 + copy_w,
                        dst_row + dst_x0,
                    );
                    if dst_x0 > 0 {
                        deg[dst_row..dst_row + dst_x0].fill(0.);
                    }
                    let tail = dst_x0 + copy_w;
                    if tail < w {
                        deg[dst_row + tail..dst_row + w].fill(0.);
                    }
                }
            };
            if dy > 0 || (dy == 0 && dx > 0) {
                for y in 0..h {
                    shift_deg_row(&mut self.degree, y);
                }
            } else {
                for y in (0..h).rev() {
                    shift_deg_row(&mut self.degree, y);
                }
            }
            // Recompute exact 4-neighbor fluid counts (`0..=4`) for all fluid cells so Neumann
            // zero-flux boundary counts remain exact after shifting.
            for y in 0..h {
                let row = (y + 1) * stride;
                self.elevation[row] = 0.;
                self.elevation[row + w + 1] = 0.;
                for x in 0..w {
                    let di = y * stride + x;
                    if self.degree[di] < 0. {
                        self.elevation[row + 1 + x] = 0.;
                        self.velocity[row + 1 + x] = 0.;
                    } else {
                        let mut deg = 0.0_f32;
                        if x > 0 && self.degree[di - 1] >= 0. {
                            deg += 1.0;
                        }
                        if x + 1 < w && self.degree[di + 1] >= 0. {
                            deg += 1.0;
                        }
                        if y > 0 && self.degree[di - stride] >= 0. {
                            deg += 1.0;
                        }
                        if y + 1 < h && self.degree[di + stride] >= 0. {
                            deg += 1.0;
                        }
                        self.degree[di] = deg;
                    }
                }
            }
            self.elevation[..stride].fill(0.);
            self.elevation[(h + 1) * stride..(h + 2) * stride].fill(0.);
        }
    }

    /// Configure an interior solid obstacle mask (`width * height` bytes, `0` = fluid,
    /// non-zero = solid wall/pillar). Ripples reflect off solid cells with exact Neumann
    /// zero-flux boundaries via a branchless 1-stream SIMD stencil.
    pub fn set_solid_mask(&mut self, solid: &[u8]) -> bool {
        let total = self.width * self.height;
        if solid.len() < total {
            return false;
        }
        let stride = self.width + 2;
        let inner_len = self.height * stride - 2;
        self.degree.clear();
        self.degree.resize(inner_len, -1.0);
        // Zero the outer halo in both ping-pong buffers so `degree` enforces outer Neumann walls
        // without per-substep halo mirroring.
        for x in 0..stride {
            self.elevation[x] = 0.;
            self.next[x] = 0.;
            let bot = (self.height + 1) * stride + x;
            self.elevation[bot] = 0.;
            self.next[bot] = 0.;
        }
        for y in 1..=self.height {
            let row = y * stride;
            self.elevation[row] = 0.;
            self.elevation[row + stride - 1] = 0.;
            self.next[row] = 0.;
            self.next[row + stride - 1] = 0.;
        }
        let is_fluid = |x: isize, y: isize| -> f32 {
            if x < 0 || y < 0 || x >= self.width as isize || y >= self.height as isize {
                return 0.;
            }
            if solid[y as usize * self.width + x as usize] == 0 {
                1.
            } else {
                0.
            }
        };
        for y in 0..self.height {
            for x in 0..self.width {
                let c = self.index(x, y);
                let i = c - (stride + 1);
                if solid[y * self.width + x] != 0 {
                    self.degree[i] = -1.0;
                    self.elevation[c] = 0.;
                    self.velocity[c] = 0.;
                    self.next[c] = 0.;
                } else {
                    let (xi, yi) = (x as isize, y as isize);
                    self.degree[i] = is_fluid(xi - 1, yi)
                        + is_fluid(xi + 1, yi)
                        + is_fluid(xi, yi - 1)
                        + is_fluid(xi, yi + 1);
                }
            }
        }
        true
    }
    /// Remove the interior solid obstacle mask and return to the unmasked fast path.
    pub fn clear_solid_mask(&mut self) {
        self.degree.clear();
    }
    /// Returns `true` if cell `(x, y)` is masked solid (or out of bounds).
    pub fn is_solid(&self, x: usize, y: usize) -> bool {
        if x >= self.width || y >= self.height {
            return true;
        }
        if self.degree.is_empty() {
            return false;
        }
        let stride = self.width + 2;
        self.degree[self.index(x, y) - (stride + 1)] < 0.
    }
    /// Maximum over physical cells only. Bilinear probes are convex
    /// combinations of these heights, so this also bounds every probe.
    pub fn max_elevation(&self) -> f32 {
        let mut peak = glam::Vec4::splat(f32::NEG_INFINITY);
        let mut edge = f32::NEG_INFINITY;
        for row in self.rows() {
            let (blocks, tail) = row.as_chunks::<4>();
            for &v in blocks {
                peak = peak.max(glam::Vec4::from_array(v));
            }
            edge = tail.iter().copied().fold(edge, f32::max);
        }
        peak.max_element().max(edge)
    }
    /// A central impulse with an equal, opposite annulus. Even corner hits
    /// don't add water. Strength is vertical speed, not displacement per tick.
    ///
    /// Returns `false` (no-op) when `point` lies outside `[origin, origin + (width-1, height-1)*spacing]`,
    /// or when `radius <= 0` or any argument is non-finite. Solid-masked cells are skipped.
    pub fn splash(&mut self, point: Vec2, radius: f32, speed: f32) -> bool {
        let p = (point - self.origin) / self.spacing;
        if !p.is_finite()
            || p.min_element() < 0.
            || p.x > (self.width - 1) as f32
            || p.y > (self.height - 1) as f32
            || !radius.is_finite()
            || radius <= 0.
            || !speed.is_finite()
        {
            return false;
        }
        let r = (radius / self.spacing).max(2.);
        let lo = p - Vec2::splat(r);
        let hi = p + Vec2::splat(r);
        let xs = lo.x as usize..=(hi.x as usize).min(self.width - 1);
        let ys = lo.y as usize..=(hi.y as usize).min(self.height - 1);
        let weight = |x: usize, y: usize| {
            (1. - (Vec2::new(x as f32, y as f32) - p).length_squared() / (r * r)).max(0.)
        };
        let masked = !self.degree.is_empty();
        let (mut sum, mut square) = (0., 0.);
        for y in ys.clone() {
            for x in xs.clone() {
                if masked && self.is_solid(x, y) {
                    continue;
                }
                let w = weight(x, y);
                sum += w;
                square += w * w;
            }
        }
        if sum <= 0. {
            return false;
        }
        let mean = square / sum;
        for y in ys {
            for x in xs.clone() {
                if masked && self.is_solid(x, y) {
                    continue;
                }
                let w = weight(x, y);
                let i = self.index(x, y);
                self.velocity[i] += 3. * speed * w * (w - mean);
            }
        }
        true
    }
    /// Add the local height, slope and vertical velocity at a world-space
    /// probe. Outside the patch the underlying surface remains unchanged.
    pub fn overlay(&self, surface: &mut Surface) -> bool {
        let p = (Vec2::new(surface.position.x, surface.position.z) - self.origin) / self.spacing;
        if !p.is_finite()
            || p.min_element() < 0.
            || p.x > (self.width - 1) as f32
            || p.y > (self.height - 1) as f32
        {
            return false;
        }
        let x = (p.x as usize).min(self.width - 2);
        let y = (p.y as usize).min(self.height - 2);
        let i = self.index(x, y);
        let j = i + self.width + 2;
        let t = p - Vec2::new(x as f32, y as f32);
        let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
        let sample = |v: &[f32]| mix(mix(v[i], v[i + 1], t.x), mix(v[j], v[j + 1], t.x), t.y);
        let h = &self.elevation;
        let dx = mix(h[i + 1] - h[i], h[j + 1] - h[j], t.y);
        let dz = mix(h[j] - h[i], h[j + 1] - h[i + 1], t.x);
        let lift = sample(h);
        surface.position.y += lift;
        surface.depth = (surface.depth + lift).max(0.);
        surface.velocity.y += sample(&self.velocity);
        surface.normal = (surface.normal
            - Vec3::new(dx, 0., dz) * (surface.normal.y / self.spacing))
            .normalize_or_zero();
        true
    }
    /// Symplectic Euler with automatic CFL substepping (`c * dt / dx <= 0.68`).
    ///
    /// Returns the number of substeps executed, or `0` (no-op) when `dt <= 0`, `dt` is
    /// non-finite, or the required substep count exceeds `256`.
    pub fn step(&mut self, dt: f32) -> usize {
        let count = (dt * self.speed / self.spacing / 0.68).ceil() as usize;
        if !(1..=256).contains(&count) || !dt.is_finite() || dt <= 0. {
            return 0;
        }
        let dt = dt / count as f32;
        let k = (self.speed / self.spacing).powi(2) * dt;
        let damping = (-self.damping.max(0.) * dt).exp();
        let stride = self.width + 2;
        let interior = stride + 1..(self.height + 1) * stride - 1;
        if self.degree.is_empty() {
            for _ in 0..count {
                let h = &mut self.elevation;
                for row in h.chunks_exact_mut(stride).skip(1).take(self.height) {
                    row[0] = row[1];
                    row[stride - 1] = row[stride - 2];
                }
                h.copy_within(stride..stride * 2, 0);
                h.copy_within(
                    self.height * stride..(self.height + 1) * stride,
                    (self.height + 1) * stride,
                );
                // The two halo columns between successive rows are overwritten
                // before reads; their computed values never feed a physical cell.
                stencil(
                    h,
                    &mut self.velocity[interior.clone()],
                    &mut self.next[interior.clone()],
                    stride,
                    k,
                    damping,
                    dt,
                );
                std::mem::swap(&mut self.next, &mut self.elevation);
            }
        } else {
            let params = StencilParams {
                stride,
                k,
                damping,
                dt,
            };
            for _ in 0..count {
                stencil_masked(
                    &self.elevation,
                    &self.degree,
                    &mut self.velocity[interior.clone()],
                    &mut self.next[interior.clone()],
                    params,
                );
                std::mem::swap(&mut self.next, &mut self.elevation);
            }
        }
        count
    }
}

/// Advance a contiguous run starting at `stride + 1` in a halo-padded field.
/// The velocity and destination slices are the run itself, without end halos.
pub fn stencil(
    h: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    stride: usize,
    k: f32,
    damping: f32,
    dt: f32,
) {
    assert_eq!(velocity.len(), out.len());
    let n = velocity.len();
    assert!(stride > 0 && h.len() > n && stride <= (h.len() - n - 1) / 2);

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    let done = {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        // SAFETY: NEON enabled; for `i + 8 <= n`, `p = h + i + stride + 1`, the reads span
        // `[i + 1 .. i + 8 + 2*stride]` which fits inside `h` by the assertion above.
        unsafe {
            let vk = vdupq_n_f32(k);
            let vdamp = vdupq_n_f32(damping);
            let vdt = vdupq_n_f32(dt);
            let v4 = vdupq_n_f32(4.);
            let hp = h.as_ptr().add(stride + 1);
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            while i + 8 <= n {
                let p0 = hp.add(i);
                let p1 = hp.add(i + 4);
                let c0 = vld1q_f32(p0);
                let c1 = vld1q_f32(p1);
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let s1 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p1.sub(1)), vld1q_f32(p1.add(1))),
                    vaddq_f32(vld1q_f32(p1.sub(stride)), vld1q_f32(p1.add(stride))),
                );
                let lap0 = vsubq_f32(s0, vmulq_f32(v4, c0));
                let lap1 = vsubq_f32(s1, vmulq_f32(v4, c1));
                let sp0 = vmulq_f32(vaddq_f32(vld1q_f32(vp.add(i)), vmulq_f32(lap0, vk)), vdamp);
                let sp1 = vmulq_f32(
                    vaddq_f32(vld1q_f32(vp.add(i + 4)), vmulq_f32(lap1, vk)),
                    vdamp,
                );
                vst1q_f32(vp.add(i), sp0);
                vst1q_f32(vp.add(i + 4), sp1);
                vst1q_f32(op.add(i), vaddq_f32(c0, vmulq_f32(sp0, vdt)));
                vst1q_f32(op.add(i + 4), vaddq_f32(c1, vmulq_f32(sp1, vdt)));
                i += 8;
            }
            while i + 4 <= n {
                let p0 = hp.add(i);
                let c0 = vld1q_f32(p0);
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let lap0 = vsubq_f32(s0, vmulq_f32(v4, c0));
                let sp0 = vmulq_f32(vaddq_f32(vld1q_f32(vp.add(i)), vmulq_f32(lap0, vk)), vdamp);
                vst1q_f32(vp.add(i), sp0);
                vst1q_f32(op.add(i), vaddq_f32(c0, vmulq_f32(sp0, vdt)));
                i += 4;
            }
        }
        i
    };

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    let done = {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        // SAFETY: AVX2 enabled; reads/writes fit inside `h`, `velocity`, `out` by the assertion above.
        unsafe {
            let vk = _mm256_set1_ps(k);
            let vdamp = _mm256_set1_ps(damping);
            let vdt = _mm256_set1_ps(dt);
            let v4 = _mm256_set1_ps(4.);
            let hp = h.as_ptr().add(stride + 1);
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            while i + 8 <= n {
                let p0 = hp.add(i);
                let c0 = _mm256_loadu_ps(p0);
                let x = _mm256_add_ps(_mm256_loadu_ps(p0.sub(1)), _mm256_loadu_ps(p0.add(1)));
                let z = _mm256_add_ps(
                    _mm256_loadu_ps(p0.sub(stride)),
                    _mm256_loadu_ps(p0.add(stride)),
                );
                let lap = _mm256_sub_ps(_mm256_add_ps(x, z), _mm256_mul_ps(v4, c0));
                let sp = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_mul_ps(lap, vk)),
                    vdamp,
                );
                _mm256_storeu_ps(vp.add(i), sp);
                _mm256_storeu_ps(op.add(i), _mm256_add_ps(c0, _mm256_mul_ps(sp, vdt)));
                i += 8;
            }
        }
        i
    };

    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    let done = {
        use std::arch::x86_64::*;
        let (speeds, _) = velocity.as_chunks_mut::<4>();
        let (heights, _) = out.as_chunks_mut::<4>();
        // SAFETY: SSE2 enabled; reads/writes fit inside `h`, `velocity`, `out` by the assertion above.
        unsafe {
            let (vk, vdamp, vdt, v4) = (
                _mm_set1_ps(k),
                _mm_set1_ps(damping),
                _mm_set1_ps(dt),
                _mm_set1_ps(4.),
            );
            for (i, (v, next)) in speeds.iter_mut().zip(heights).enumerate() {
                let p = h.as_ptr().add(4 * i + stride + 1);
                let center = _mm_loadu_ps(p);
                let x = _mm_add_ps(_mm_loadu_ps(p.sub(1)), _mm_loadu_ps(p.add(1)));
                let z = _mm_add_ps(_mm_loadu_ps(p.sub(stride)), _mm_loadu_ps(p.add(stride)));
                let lap = _mm_sub_ps(_mm_add_ps(x, z), _mm_mul_ps(v4, center));
                let speed = _mm_mul_ps(
                    _mm_add_ps(_mm_loadu_ps(v.as_ptr()), _mm_mul_ps(lap, vk)),
                    vdamp,
                );
                _mm_storeu_ps(v.as_mut_ptr(), speed);
                _mm_storeu_ps(
                    next.as_mut_ptr(),
                    _mm_add_ps(center, _mm_mul_ps(speed, vdt)),
                );
            }
        }
        speeds.len() * 4
    };

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    let done = 0;

    scalar(
        &h[done..],
        &mut velocity[done..],
        &mut out[done..],
        stride,
        k,
        damping,
        dt,
    );
}
pub fn scalar(
    h: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    stride: usize,
    k: f32,
    damping: f32,
    dt: f32,
) {
    for (i, (v, next)) in velocity.iter_mut().zip(out).enumerate() {
        let j = i + stride + 1;
        let lap = (h[j - 1] + h[j + 1]) + (h[j - stride] + h[j + stride]) - 4. * h[j];
        *v = (*v + lap * k) * damping;
        *next = h[j] + *v * dt;
    }
}

/// Scalar step constants shared by [`stencil_masked`].
#[derive(Clone, Copy, Debug)]
pub struct StencilParams {
    pub stride: usize,
    pub k: f32,
    pub damping: f32,
    pub dt: f32,
}

/// Branchless 1-stream precomputed-degree masked wave stencil (`NEON 8x` / `AVX2 8x` / `SSE2 4x` / scalar).
///
/// For fluid cells (`degree[i] >= 0.0`), `lap = h_L + h_R + h_U + h_D - degree[i] * h_c`,
/// which is algebraically identical to exact Neumann reflection off all solid neighbors and
/// outer boundaries (since every solid/halo cell stays at `h = 0.0`). Solid cells (`degree[i] < 0.0`)
/// are branchlessly zeroed.
pub fn stencil_masked(
    h: &[f32],
    degree: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    params: StencilParams,
) {
    let StencilParams { stride, .. } = params;
    let n = out.len();
    assert_eq!(velocity.len(), n);
    assert_eq!(degree.len(), n);
    assert!(stride > 0 && h.len() > n && stride <= (h.len() - n - 1) / 2);

    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    ))]
    let StencilParams { k, damping, dt, .. } = params;
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; the assertions above guarantee that
        // `hp.add(i) +/- 1` and `hp.add(i) +/- stride` stay within `h` for all `i < n`,
        // and `dp`, `vp`, `op` each have length `n`.
        unsafe {
            let hp = h.as_ptr().add(stride + 1);
            let dp = degree.as_ptr();
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            let vk = vdupq_n_f32(k);
            let vdamp = vdupq_n_f32(damping);
            let vdt = vdupq_n_f32(dt);
            let zero = vdupq_n_f32(0.);
            let mut i = 0usize;
            while i + 8 <= n {
                let p0 = hp.add(i);
                let hc0 = vld1q_f32(p0);
                let d0 = vld1q_f32(dp.add(i));
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let lap0 = vfmsq_f32(s0, hc0, d0);
                let m0 = vcgeq_f32(d0, zero);
                let vel0 = vbslq_f32(
                    m0,
                    vmulq_f32(vfmaq_f32(vld1q_f32(vp.add(i)), lap0, vk), vdamp),
                    zero,
                );
                let nxt0 = vbslq_f32(m0, vfmaq_f32(hc0, vel0, vdt), zero);
                vst1q_f32(vp.add(i), vel0);
                vst1q_f32(op.add(i), nxt0);

                let p1 = hp.add(i + 4);
                let hc1 = vld1q_f32(p1);
                let d1 = vld1q_f32(dp.add(i + 4));
                let s1 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p1.sub(1)), vld1q_f32(p1.add(1))),
                    vaddq_f32(vld1q_f32(p1.sub(stride)), vld1q_f32(p1.add(stride))),
                );
                let lap1 = vfmsq_f32(s1, hc1, d1);
                let m1 = vcgeq_f32(d1, zero);
                let vel1 = vbslq_f32(
                    m1,
                    vmulq_f32(vfmaq_f32(vld1q_f32(vp.add(i + 4)), lap1, vk), vdamp),
                    zero,
                );
                let nxt1 = vbslq_f32(m1, vfmaq_f32(hc1, vel1, vdt), zero);
                vst1q_f32(vp.add(i + 4), vel1);
                vst1q_f32(op.add(i + 4), nxt1);
                i += 8;
            }
            while i + 4 <= n {
                let p0 = hp.add(i);
                let hc0 = vld1q_f32(p0);
                let d0 = vld1q_f32(dp.add(i));
                let s0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(p0.sub(1)), vld1q_f32(p0.add(1))),
                    vaddq_f32(vld1q_f32(p0.sub(stride)), vld1q_f32(p0.add(stride))),
                );
                let lap0 = vfmsq_f32(s0, hc0, d0);
                let m0 = vcgeq_f32(d0, zero);
                let vel0 = vbslq_f32(
                    m0,
                    vmulq_f32(vfmaq_f32(vld1q_f32(vp.add(i)), lap0, vk), vdamp),
                    zero,
                );
                let nxt0 = vbslq_f32(m0, vfmaq_f32(hc0, vel0, vdt), zero);
                vst1q_f32(vp.add(i), vel0);
                vst1q_f32(op.add(i), nxt0);
                i += 4;
            }
            if i < n {
                scalar_masked(
                    &h[i..],
                    &degree[i..],
                    &mut velocity[i..],
                    &mut out[i..],
                    params,
                );
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: AVX2 enabled by cfg; assertions guarantee all stencil offsets are in bounds.
        unsafe {
            let hp = h.as_ptr().add(stride + 1);
            let dp = degree.as_ptr();
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            let vk = _mm256_set1_ps(k);
            let vdamp = _mm256_set1_ps(damping);
            let vdt = _mm256_set1_ps(dt);
            let zero = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let p0 = hp.add(i);
                let hc = _mm256_loadu_ps(p0);
                let d0 = _mm256_loadu_ps(dp.add(i));
                let s = _mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(p0.sub(1)), _mm256_loadu_ps(p0.add(1))),
                    _mm256_add_ps(
                        _mm256_loadu_ps(p0.sub(stride)),
                        _mm256_loadu_ps(p0.add(stride)),
                    ),
                );
                let lap = _mm256_sub_ps(s, _mm256_mul_ps(hc, d0));
                let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(d0, zero);
                let vel = _mm256_and_ps(
                    mask,
                    _mm256_mul_ps(
                        _mm256_add_ps(_mm256_loadu_ps(vp.add(i)), _mm256_mul_ps(lap, vk)),
                        vdamp,
                    ),
                );
                let nxt = _mm256_and_ps(mask, _mm256_add_ps(hc, _mm256_mul_ps(vel, vdt)));
                _mm256_storeu_ps(vp.add(i), vel);
                _mm256_storeu_ps(op.add(i), nxt);
                i += 8;
            }
            if i < n {
                scalar_masked(
                    &h[i..],
                    &degree[i..],
                    &mut velocity[i..],
                    &mut out[i..],
                    params,
                );
            }
        }
    }

    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; assertions guarantee all stencil offsets are in bounds.
        unsafe {
            let hp = h.as_ptr().add(stride + 1);
            let dp = degree.as_ptr();
            let vp = velocity.as_mut_ptr();
            let op = out.as_mut_ptr();
            let vk = _mm_set1_ps(k);
            let vdamp = _mm_set1_ps(damping);
            let vdt = _mm_set1_ps(dt);
            let zero = _mm_setzero_ps();
            let mut i = 0usize;
            while i + 4 <= n {
                let p0 = hp.add(i);
                let hc = _mm_loadu_ps(p0);
                let d0 = _mm_loadu_ps(dp.add(i));
                let s = _mm_add_ps(
                    _mm_add_ps(_mm_loadu_ps(p0.sub(1)), _mm_loadu_ps(p0.add(1))),
                    _mm_add_ps(_mm_loadu_ps(p0.sub(stride)), _mm_loadu_ps(p0.add(stride))),
                );
                let lap = _mm_sub_ps(s, _mm_mul_ps(hc, d0));
                let mask = _mm_cmpge_ps(d0, zero);
                let vel = _mm_and_ps(
                    mask,
                    _mm_mul_ps(
                        _mm_add_ps(_mm_loadu_ps(vp.add(i)), _mm_mul_ps(lap, vk)),
                        vdamp,
                    ),
                );
                let nxt = _mm_and_ps(mask, _mm_add_ps(hc, _mm_mul_ps(vel, vdt)));
                _mm_storeu_ps(vp.add(i), vel);
                _mm_storeu_ps(op.add(i), nxt);
                i += 4;
            }
            if i < n {
                scalar_masked(
                    &h[i..],
                    &degree[i..],
                    &mut velocity[i..],
                    &mut out[i..],
                    params,
                );
            }
        }
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    scalar_masked(h, degree, velocity, out, params);
}

#[inline]
pub fn scalar_masked(
    h: &[f32],
    degree: &[f32],
    velocity: &mut [f32],
    out: &mut [f32],
    params: StencilParams,
) {
    let StencilParams {
        stride,
        k,
        damping,
        dt,
    } = params;
    for i in 0..out.len() {
        let d = degree[i];
        if d >= 0. {
            let c = stride + 1 + i;
            let hc = h[c];
            let lap = (h[c - 1] + h[c + 1]) + (h[c - stride] + h[c + stride]) - d * hc;
            let vel = (velocity[i] + lap * k) * damping;
            velocity[i] = vel;
            out[i] = hc + vel * dt;
        } else {
            velocity[i] = 0.;
            out[i] = 0.;
        }
    }
}
