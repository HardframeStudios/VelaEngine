//! Two-dimensional pressure wave equation on a square grid. Interior uses a
//! five-point Laplacian; at each exposed wall face replace outward flux with
//! -Y/c * dp/dt (locally reacting, normalized admittance Y). Centred time
//! difference gives a passive boundary, including at corners. Rigid = Y 0.
//! This is a horizontal section, not a full 3D reverberation prediction.
//! Use >= 12 cells per wavelength for low dispersion. No ray visibility test:
//! interference, diffraction and multiple reflections follow from the PDE.

pub const COURANT: f32 = 0.7; // below 1/sqrt(2)
pub const AIR_DENSITY: f32 = 1.2; // kg/m³
/// Leave roughly half the f32 exponent range for accumulated pressure
/// and the unweighted four-neighbour stencil in a resonant room.
pub const MAX_DRIVE: f32 = 1e18;

/// A thin partition between two air cells. Gains include the local time
/// discretization and all absorbing faces adjoining each cell.
pub struct PanelLink {
    pub a: usize,
    pub b: usize,
    pub gain_a: f32,
    pub gain_b: f32,
}

pub fn admittance(absorption: f32) -> f32 {
    let a = absorption.clamp(0., 1.);
    // Rationalize (1 - r)/(1 + r) so near-rigid faces do not lose
    // the entire numerator when sqrt(1 - a) rounds to one.
    let r = (1. - a).sqrt();
    a / ((1. + r) * (1. + r))
}

/// Normal-incidence [reflection, absorption, transmission] energy fractions
/// for identical absorbing faces in parallel with a limp surface mass (kg/m²).
/// A missing mass means an opaque backing. Not a structural resonance model.
pub fn panel_energy(absorption: f32, mass: Option<f32>, hz: f32, speed: f32) -> [f32; 3] {
    let y = admittance(absorption);
    let rigid = (1. - y) / (1. + y);
    // For unit incident pressure, r + t = rigid and the pressure difference
    // drives the common panel velocity: j*omega*m*v = p_front - p_back.
    let t = mass.map_or(0., |m| {
        let x = std::f64::consts::TAU * f64::from(hz) * f64::from(m)
            / (f64::from(AIR_DENSITY) * f64::from(speed));
        let impedance = 1. + f64::from(y);
        (impedance.powi(-2) / (1. + (0.5 * x * impedance).powi(2))) as f32
    });
    let r = (rigid * rigid + (2. * y - 1.) * t).max(0.);
    [r, (absorption.clamp(0., 1.) - 2. * y * t).max(0.), t]
}

pub struct Room {
    pub width: usize,
    pub height: usize,
    pub spacing: f32,
    pub dt: f32,
    pub pressure: Vec<f32>,
    pub previous: Vec<f32>,
    /// Solid cells contain their normal-incidence energy absorption [0,1].
    pub walls: Vec<Option<f32>>,
    /// Air degree in the discrete Laplacian, not a rounded pressure gain.
    pub center: Vec<f32>,
    pub neighbor: Vec<f32>,
    /// Fraction of the previous pressure increment retained after wall loss.
    pub memory: Vec<f32>,
    pub panels: Vec<PanelLink>,
}
impl Room {
    pub fn new(width: usize, height: usize, spacing: f32, speed: f32) -> Option<Self> {
        let dt = COURANT * spacing / speed;
        if width < 3
            || height < 3
            || !spacing.is_finite()
            || spacing <= 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return None;
        }
        let n = width.checked_mul(height)?;
        // The wall plane has the largest element size of the dense grids.
        std::alloc::Layout::array::<Option<f32>>(n).ok()?;
        let mut room = Self {
            width,
            height,
            spacing,
            dt,
            pressure: vec![0.; n],
            previous: vec![0.; n],
            walls: vec![None; n],
            center: vec![0.; n],
            neighbor: vec![0.; n],
            memory: vec![0.; n],
            panels: Vec::default(),
        };
        room.prepare();
        Some(room)
    }
    /// Call after editing walls. Resets both pressure planes; the perimeter
    /// must remain solid (unspecified perimeter cells become rigid).
    pub fn prepare(&mut self) {
        let w = self.width;
        self.pressure.fill(0.);
        self.previous.fill(0.);
        self.center.fill(0.);
        self.neighbor.fill(0.);
        self.memory.fill(0.);
        self.panels.clear();
        for (i, wall) in self.walls.iter_mut().enumerate() {
            if i < w || i >= (self.height - 1) * w || i % w == 0 || i % w == w - 1 {
                wall.get_or_insert(0.);
            }
            // Invalid absorption falls back to a rigid boundary, not an opening.
            if let Some(alpha) = wall {
                *alpha = if alpha.is_finite() {
                    alpha.clamp(0., 1.)
                } else {
                    0.
                };
            }
        }
        let lambda = f64::from(COURANT).powi(2);
        for (i, wall) in self.walls.iter().enumerate() {
            if wall.is_some() {
                continue;
            }
            let mut air = 0.;
            let mut loss = 0.;
            for j in [i - 1, i + 1, i - w, i + w] {
                if let Some(alpha) = self.walls[j] {
                    loss += 0.5 * f64::from(COURANT) * f64::from(admittance(alpha));
                } else {
                    air += 1.;
                }
            }
            self.center[i] = air;
            // Round once: both 1 ± loss can individually round to 1 in
            // f32 even when the memory ratio is distinguishable from 1.
            self.neighbor[i] = (lambda / (1. + loss)) as f32;
            self.memory[i] = ((1. - loss) / (1. + loss)) as f32;
        }
    }
    /// Like `prepare`, but couple opposite air faces across straight runs of
    /// exactly `thickness` solid cells of the same surface mass (kg/m²).
    /// Return None for fixed walls. Thickness is geometric: panel motion is
    /// lumped, without bending or propagation along the solid.
    pub fn prepare_panels(&mut self, thickness: usize, mass_at: impl Fn(usize) -> Option<f32>) {
        self.prepare();
        let w = self.width;
        if thickness == 0 || thickness >= w.max(self.height) {
            return;
        }
        // Each wall cell participates in at most one run per axis.
        let solids = self.walls.iter().filter(|v| v.is_some()).count();
        self.panels.reserve(2 * (solids / thickness));
        // Only the bounded ratio fits in f32 at very large grid spacings.
        let air_mass = f64::from(AIR_DENSITY) * f64::from(self.spacing);
        for (first, wall) in self.walls.iter().enumerate() {
            if wall.is_none() {
                continue;
            }
            let Some(mass) = mass_at(first).filter(|m| m.is_finite() && *m > 0.) else {
                continue;
            };
            // The sheet is between air-cell centres: retain the two half
            // cells of air inertia in series. Weight <= 1 also preserves
            // the four-neighbour CFL bound at perpendicular junctions.
            let weight = (air_mass / (air_mass + f64::from(mass))) as f32;
            for (stride, pos, extent) in [(1, first % w, w), (w, first / w, self.height)] {
                if pos == 0 || thickness >= extent - pos {
                    continue;
                }
                let a = first - stride;
                let b = first + thickness * stride;
                if self.walls[a].is_some()
                    || self.walls[b].is_some()
                    || (1..thickness).any(|n| {
                        let i = first + n * stride;
                        self.walls[i].is_none() || mass_at(i) != Some(mass)
                    })
                {
                    continue;
                }
                self.panels.push(PanelLink {
                    a,
                    b,
                    gain_a: weight * self.neighbor[a],
                    gain_b: weight * self.neighbor[b],
                });
            }
        }
    }
    pub fn index(&self, [x, y]: [usize; 2]) -> Option<usize> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = y * self.width + x;
        self.walls[i].is_none().then_some(i)
    }
    /// One fixed time step with a soft pressure source. Read any receivers
    /// from `pressure` after the step. Solid cells stay exactly zero.
    /// Nonfinite drives and magnitudes above [`MAX_DRIVE`] inject silence.
    pub fn step(&mut self, source: [usize; 2], drive: f32) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at runtime.
            unsafe { self.stencil_avx2() };
        } else {
            self.stencil();
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        self.stencil_neon();
        #[cfg(not(any(
            all(feature = "simd", target_arch = "x86_64"),
            all(feature = "simd", target_arch = "aarch64", target_feature = "neon")
        )))]
        self.stencil();
        // Equal and opposite flux from the pressure-driven panel acceleration.
        // Keep the sparse pass separate from the vectorized air stencil.
        for link in &self.panels {
            let delta = self.pressure[link.b] - self.pressure[link.a];
            self.previous[link.a] += link.gain_a * delta;
            self.previous[link.b] -= link.gain_b * delta;
        }
        if drive.abs() <= MAX_DRIVE
            && let Some(i) = self.index(source)
        {
            // The source shares the stencil's 1 / (1 + loss) factor.
            // Without it, exchanging a boundary source and a free mic changes gain.
            self.previous[i] += drive * (self.neighbor[i] / (COURANT * COURANT));
        }
        std::mem::swap(&mut self.pressure, &mut self.previous);
    }
    /// Explicit 2x-unrolled NEON FMA stencil (8 cells per loop iteration).
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    pub fn stencil_neon(&mut self) {
        use std::arch::aarch64::*;
        let w = self.width;
        let p = &self.pressure;
        let end = p.len() - w;
        let n = end - w;
        let dst = &mut self.previous[w..end];
        let center = &self.center[w..end];
        let neighbor = &self.neighbor[w..end];
        let memory = &self.memory[w..end];
        let (left, right) = (&p[w - 1..end - 1], &p[w + 1..end + 1]);
        let (up, down) = (&p[..n], &p[2 * w..]);
        let now = &p[w..end];
        let mut i = 0usize;
        // SAFETY: NEON enabled; every slice above has length `>= n` and `dst` is disjoint from all inputs.
        unsafe {
            let lp = left.as_ptr();
            let rp = right.as_ptr();
            let up_p = up.as_ptr();
            let dp = down.as_ptr();
            let np = now.as_ptr();
            let cp = center.as_ptr();
            let nbp = neighbor.as_ptr();
            let mp = memory.as_ptr();
            let out = dst.as_mut_ptr();
            while i + 8 <= n {
                let nb0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(lp.add(i)), vld1q_f32(rp.add(i))),
                    vaddq_f32(vld1q_f32(up_p.add(i)), vld1q_f32(dp.add(i))),
                );
                let nb1 = vaddq_f32(
                    vaddq_f32(vld1q_f32(lp.add(i + 4)), vld1q_f32(rp.add(i + 4))),
                    vaddq_f32(vld1q_f32(up_p.add(i + 4)), vld1q_f32(dp.add(i + 4))),
                );
                let cur0 = vld1q_f32(np.add(i));
                let cur1 = vld1q_f32(np.add(i + 4));
                let lap0 = vfmsq_f32(nb0, vld1q_f32(cp.add(i)), cur0);
                let lap1 = vfmsq_f32(nb1, vld1q_f32(cp.add(i + 4)), cur1);
                let vel0 = vsubq_f32(cur0, vld1q_f32(out.add(i)));
                let vel1 = vsubq_f32(cur1, vld1q_f32(out.add(i + 4)));
                let acc0 = vfmaq_f32(
                    vmulq_f32(vld1q_f32(mp.add(i)), vel0),
                    vld1q_f32(nbp.add(i)),
                    lap0,
                );
                let acc1 = vfmaq_f32(
                    vmulq_f32(vld1q_f32(mp.add(i + 4)), vel1),
                    vld1q_f32(nbp.add(i + 4)),
                    lap1,
                );
                vst1q_f32(out.add(i), vaddq_f32(cur0, acc0));
                vst1q_f32(out.add(i + 4), vaddq_f32(cur1, acc1));
                i += 8;
            }
            while i + 4 <= n {
                let nb0 = vaddq_f32(
                    vaddq_f32(vld1q_f32(lp.add(i)), vld1q_f32(rp.add(i))),
                    vaddq_f32(vld1q_f32(up_p.add(i)), vld1q_f32(dp.add(i))),
                );
                let cur0 = vld1q_f32(np.add(i));
                let lap0 = vfmsq_f32(nb0, vld1q_f32(cp.add(i)), cur0);
                let vel0 = vsubq_f32(cur0, vld1q_f32(out.add(i)));
                let acc0 = vfmaq_f32(
                    vmulq_f32(vld1q_f32(mp.add(i)), vel0),
                    vld1q_f32(nbp.add(i)),
                    lap0,
                );
                vst1q_f32(out.add(i), vaddq_f32(cur0, acc0));
                i += 4;
            }
        }
        for i in i..n {
            let neighbors = (left[i] + right[i]) + (up[i] + down[i]);
            let laplacian = neighbors - center[i] * now[i];
            let velocity = now[i] - dst[i];
            dst[i] = now[i] + (memory[i] * velocity + neighbor[i] * laplacian);
        }
    }
    #[inline(always)]
    pub fn stencil(&mut self) {
        let w = self.width;
        let p = &self.pressure;
        let end = p.len() - w;
        // Prove all stencil ranges once, outside the vectorized loop.
        let n = end - w;
        let dst = &mut self.previous[w..end];
        let center = &self.center[w..end];
        let neighbor = &self.neighbor[w..end];
        let memory = &self.memory[w..end];
        let (left, right) = (&p[w - 1..end - 1], &p[w + 1..end + 1]);
        let (up, down) = (&p[..n], &p[2 * w..]);
        let now = &p[w..end];
        for (i, value) in dst.iter_mut().enumerate() {
            let neighbors = (left[i] + right[i]) + (up[i] + down[i]);
            // Subtract before weighting: both differences vanish for a
            // static uniform field, independently of rounded loss factors.
            let laplacian = neighbors - center[i] * now[i];
            let velocity = now[i] - *value;
            *value = now[i] + (memory[i] * velocity + neighbor[i] * laplacian);
        }
    }
    /// Vectorize the 5-point 2D FDTD acoustic stencil with 8-wide AVX2 SIMD.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub fn stencil_avx2(&mut self) {
        use std::arch::x86_64::*;
        let w = self.width;
        let p = &self.pressure;
        let end = p.len() - w;
        let n = end - w;
        let dst = &mut self.previous[w..end];
        let center = &self.center[w..end];
        let neighbor = &self.neighbor[w..end];
        let memory = &self.memory[w..end];
        let (left, right) = (&p[w - 1..end - 1], &p[w + 1..end + 1]);
        let (up, down) = (&p[..n], &p[2 * w..]);
        let now = &p[w..end];
        let mut i = 0usize;
        // SAFETY: AVX2 is guaranteed by `#[target_feature]`; all slices have length >= `n`,
        // and `i + 8 <= n` ensures every 8-lane unaligned load/store is strictly in bounds.
        unsafe {
            let p_dst = dst.as_mut_ptr();
            let p_now = now.as_ptr();
            let p_l = left.as_ptr();
            let p_r = right.as_ptr();
            let p_u = up.as_ptr();
            let p_d = down.as_ptr();
            let p_c = center.as_ptr();
            let p_nb = neighbor.as_ptr();
            let p_m = memory.as_ptr();
            while i + 8 <= n {
                let vn = _mm256_loadu_ps(p_now.add(i));
                let vp = _mm256_loadu_ps(p_dst.add(i));
                let vl = _mm256_loadu_ps(p_l.add(i));
                let vr = _mm256_loadu_ps(p_r.add(i));
                let vu = _mm256_loadu_ps(p_u.add(i));
                let vd = _mm256_loadu_ps(p_d.add(i));
                let vc = _mm256_loadu_ps(p_c.add(i));
                let vnb = _mm256_loadu_ps(p_nb.add(i));
                let vm = _mm256_loadu_ps(p_m.add(i));

                let neighbors = _mm256_add_ps(_mm256_add_ps(vl, vr), _mm256_add_ps(vu, vd));
                let laplacian = _mm256_sub_ps(neighbors, _mm256_mul_ps(vc, vn));
                let velocity = _mm256_sub_ps(vn, vp);
                let delta =
                    _mm256_add_ps(_mm256_mul_ps(vm, velocity), _mm256_mul_ps(vnb, laplacian));
                _mm256_storeu_ps(p_dst.add(i), _mm256_add_ps(vn, delta));
                i += 8;
            }
        }
        for i in i..n {
            let neighbors = (left[i] + right[i]) + (up[i] + down[i]);
            let laplacian = neighbors - center[i] * now[i];
            let velocity = now[i] - dst[i];
            dst[i] = now[i] + (memory[i] * velocity + neighbor[i] * laplacian);
        }
    }
}
/// Zero-mean Ricker wavelet, peak at t = 1.5 / frequency.
pub fn pulse(time: f32, frequency: f32) -> f32 {
    let t = std::f32::consts::PI * (time * frequency - 1.5);
    // Beyond this support the wavelet is smaller than the least f32
    // subnormal. Reject overflow before squaring or evaluating the tail.
    if !(-11.0..=11.0).contains(&t) {
        return 0.;
    }
    (1. - 2. * t * t) * (-t * t).exp()
}
