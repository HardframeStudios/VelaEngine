//! Persistent multi-core worker pool and 3D Hartree atomic-unit PDE / sampling kernels.
use std::{
    f32::consts::{PI, TAU},
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};
use vela::prelude::*;

pub const GRID: usize = 64;
pub const GRID_SLICE: usize = GRID * GRID;
pub const GRID_CELLS: usize = GRID * GRID * GRID;
pub const NUM_ORBITALS: usize = 4;
pub const WAVE_CELLS: usize = NUM_ORBITALS * GRID_CELLS;

/// 3D Kohn-Sham grid half-extent in true Hartree Bohr radii (a_0 = 1, ħ = m_e = e = 1).
pub const BOHR_HALF: f32 = 27.0;
/// Outer visual mapping radius calibrated to the converged 4-orbital valence ground state.
pub const BOHR_MAX: f32 = 10.5;
pub const WORLD_RADIUS: f32 = 3.06;
pub const NUCLEAR_CAVITY_WORLD: f32 = 0.22;
pub const RADIAL_GAMMA: f32 = 0.75;

pub const DT_QUANTUM: f32 = 0.055;
pub const TDSE_SUBSTEPS: usize = 7;
pub const POISSON_SWEEPS: usize = 6;

/// Monte Carlo samples of a normalized density, not individual electrons.
pub const DENSITY_SAMPLES: usize = 14_336;
/// Filled noble-gas valence shell: equal weights across s, px, py, pz orbitals.
pub const OCCUPATIONS: [f32; NUM_ORBITALS] = [0.25; NUM_ORBITALS];

#[derive(Clone, Copy, Debug)]
pub struct Rng(pub u64);
impl Rng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
    }
    #[inline]
    pub fn signed(&mut self) -> f32 {
        self.f32() * 2.0 - 1.0
    }
    #[inline]
    pub fn unit_dir(&mut self) -> Vec3 {
        let z = self.signed();
        let phi = self.f32() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let (s, c) = phi.sin_cos();
        Vec3::new(r * c, z, r * s)
    }
}

#[inline]
pub fn grid_index(ix: usize, iy: usize, iz: usize) -> usize {
    iz * GRID_SLICE + iy * GRID + ix
}

#[inline]
pub fn index_to_bohr(ix: usize, iy: usize, iz: usize) -> Vec3 {
    let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
    Vec3::new(
        -BOHR_HALF + ix as f32 * dx,
        -BOHR_HALF + iy as f32 * dx,
        -BOHR_HALF + iz as f32 * dx,
    )
}

#[inline]
pub fn bohr_to_world(pos_bohr: Vec3) -> Vec3 {
    let rb = pos_bohr.length();
    if rb <= 1e-6 {
        return Vec3::ZERO;
    }
    let u = (rb / BOHR_MAX).clamp(0.0, 1.15);
    let rw = NUCLEAR_CAVITY_WORLD + (WORLD_RADIUS - NUCLEAR_CAVITY_WORLD) * u.powf(RADIAL_GAMMA);
    (pos_bohr / rb) * rw
}

/// Radial compensation for display brightness only. Sampling uses the raw density.
#[inline]
pub fn shell_balance(r_bohr: f32) -> f32 {
    1.0 + 0.45 * r_bohr * r_bohr
}

#[derive(Clone, Copy, Debug)]
pub struct ElectronState {
    pub pos_bohr: Vec3,
    pub world_pos: Vec3,
    pub density: f32,
    pub rng: Rng,
}

#[derive(Clone, Copy, Debug)]
pub struct NucleonBody {
    pub pos: Vec3,
    pub vel: Vec3,
    pub force: Vec3,
    pub is_proton: bool,
}

/// Sendable raw pointer to a uniquely-owned `Vec<f32>` grid written across disjoint Z-slabs.
#[derive(Clone, Copy)]
pub struct MutFieldPtr(pub *mut f32);
// SAFETY: Callers verify unique ownership (`Arc::get_mut`) before dispatching jobs, assign
// strictly disjoint Z-slabs (and opposite-parity neighbors in Red-Black SOR) to each worker,
// and block on every worker's `replies.recv()` completion before reading or mutating the buffer.
unsafe impl Send for MutFieldPtr {}

impl MutFieldPtr {
    /// # Safety
    /// `index` must lie inside the caller's uniquely owned Z-slab within the target allocation.
    #[inline]
    pub unsafe fn read(self, index: usize) -> f32 {
        // SAFETY: delegated to caller's bounds and synchronization invariant.
        unsafe { *self.0.add(index) }
    }

    /// # Safety
    /// `index` must lie inside the caller's exclusive Z-slab write range.
    #[inline]
    pub unsafe fn write(self, index: usize, value: f32) {
        // SAFETY: delegated to caller's disjoint Z-slab write invariant.
        unsafe { *self.0.add(index) = value }
    }
}

pub enum WorkerJob {
    RedBlackSor {
        z_start: usize,
        z_end: usize,
        color: usize,
        four_pi_dx2: f32,
        omega: f32,
        phi: MutFieldPtr,
        rho: Arc<Vec<f32>>,
    },
    KohnShamPotential {
        z_start: usize,
        z_end: usize,
        cm_bohr: Vec3,
        quad: [f32; 6],
        em_field_au: Vec3,
        phi: Arc<Vec<f32>>,
        rho: Arc<Vec<f32>>,
        v_ks: MutFieldPtr,
    },
    HamiltonianStep {
        z_start: usize,
        z_end: usize,
        dt_signed: f32,
        imaginary_time: bool,
        kin_coeff: f32,
        target: MutFieldPtr,
        source: Arc<Vec<f32>>,
        v_ks: Arc<Vec<f32>>,
    },
    DensityCurrent {
        z_start: usize,
        z_end: usize,
        inv_2dx: f32,
        psi_re: Arc<Vec<f32>>,
        psi_im: Arc<Vec<f32>>,
        out_rho: MutFieldPtr,
        out_vis: MutFieldPtr,
        out_jx: MutFieldPtr,
        out_jy: MutFieldPtr,
        out_jz: MutFieldPtr,
    },
    Electrons {
        worker_id: usize,
        dt_au: f32,
        vis_peak: f32,
        rho: Arc<Vec<f32>>,
        vis_rho: Arc<Vec<f32>>,
        jx: Arc<Vec<f32>>,
        jy: Arc<Vec<f32>>,
        jz: Arc<Vec<f32>>,
        shard: Vec<ElectronState>,
    },
}

pub enum WorkerDone {
    Ack,
    DensityCurrent {
        max_vis: f32,
    },
    Electrons {
        worker_id: usize,
        shard: Vec<ElectronState>,
    },
}

pub struct WorkerPool {
    pub count: usize,
    pub senders: Vec<mpsc::Sender<WorkerJob>>,
    pub replies: mpsc::Receiver<WorkerDone>,
    pub handles: Vec<JoinHandle<()>>,
    /// Interior Z-slabs partitioning `1..(GRID - 1)`.
    pub z_ranges: Vec<(usize, usize)>,
    /// Full Z-slabs partitioning `0..GRID`.
    pub full_z_ranges: Vec<(usize, usize)>,
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.senders.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl WorkerPool {
    pub fn new(threads: usize) -> Self {
        let interior = GRID - 2;
        let count = threads.clamp(1, interior);
        let (done_tx, replies) = mpsc::channel();
        let mut senders = Vec::with_capacity(count);
        let mut handles = Vec::with_capacity(count);
        let mut z_ranges = Vec::with_capacity(count);
        let mut full_z_ranges = Vec::with_capacity(count);

        let per = interior.div_ceil(count);
        let full_per = GRID.div_ceil(count);
        for wid in 0..count {
            let z0 = (1 + wid * per).min(GRID - 1);
            let z1 = (z0 + per).min(GRID - 1);
            z_ranges.push((z0, z1));

            let fz0 = (wid * full_per).min(GRID);
            let fz1 = (fz0 + full_per).min(GRID);
            full_z_ranges.push((fz0, fz1));

            let (tx, rx) = mpsc::channel::<WorkerJob>();
            let reply = done_tx.clone();
            senders.push(tx);
            handles.push(thread::spawn(move || {
                while let Ok(job) = rx.recv() {
                    if reply.send(run_worker_job(job)).is_err() {
                        break;
                    }
                }
            }));
        }

        Self {
            count,
            senders,
            replies,
            handles,
            z_ranges,
            full_z_ranges,
        }
    }
}

pub fn run_worker_job(job: WorkerJob) -> WorkerDone {
    match job {
        WorkerJob::RedBlackSor {
            z_start,
            z_end,
            color,
            four_pi_dx2,
            omega,
            phi,
            rho,
        } => {
            let keep = 1.0 - omega;
            let scale = omega * (1.0 / 6.0);
            for iz in z_start..z_end {
                for iy in 1..(GRID - 1) {
                    let g_row = iz * GRID_SLICE + iy * GRID;
                    let ix_start = 1 + ((1 + iy + iz + color) & 1);
                    let mut ix = ix_start;
                    while ix < GRID - 1 {
                        let g = g_row + ix;
                        // SAFETY: all 6 stencil neighbors have parity `color ^ 1` and are read-only
                        // during this color sweep; `g` lies inside our exclusive Z-slab.
                        unsafe {
                            let nbr = phi.read(g - 1)
                                + phi.read(g + 1)
                                + phi.read(g - GRID)
                                + phi.read(g + GRID)
                                + phi.read(g - GRID_SLICE)
                                + phi.read(g + GRID_SLICE);
                            let cur = phi.read(g);
                            phi.write(g, keep * cur + scale * (nbr + four_pi_dx2 * rho[g]));
                        }
                        ix += 2;
                    }
                }
            }
            WorkerDone::Ack
        }
        WorkerJob::KohnShamPotential {
            z_start,
            z_end,
            cm_bohr,
            quad,
            em_field_au,
            phi,
            rho,
            v_ks,
        } => {
            let [qxx, qyy, qzz, qxy, qxz, qyz] = quad;
            let slater_cx = 0.30 * (3.0 / PI).cbrt();
            let has_field = em_field_au.length_squared() > 0.0;
            const WALL_R2: f32 = 23.5 * 23.5;

            for iz in z_start..z_end {
                for iy in 0..GRID {
                    let row = iz * GRID_SLICE + iy * GRID;
                    for ix in 0..GRID {
                        let p = index_to_bohr(ix, iy, iz);
                        let d = p - cm_bohr;
                        let r2 = d.length_squared();
                        let soft2 = r2 + 0.85 * 0.85;
                        let inv_soft = 1.0 / soft2.sqrt();
                        let rq = d.x * d.x * qxx
                            + d.y * d.y * qyy
                            + d.z * d.z * qzz
                            + 2.0 * (d.x * d.y * qxy + d.x * d.z * qxz + d.y * d.z * qyz);
                        let inv_soft2 = inv_soft * inv_soft;
                        let inv_soft5 = inv_soft2 * inv_soft2 * inv_soft;
                        let v_nuc = -1.16 * inv_soft - 0.85 * rq * inv_soft5;
                        let v_wall = if r2 > WALL_R2 {
                            let wall_u = (r2.sqrt() - 23.5) * (1.0 / 3.5);
                            let u2 = wall_u * wall_u;
                            1.6 * u2 * u2
                        } else {
                            0.0
                        };
                        let g = row + ix;
                        let v_hx = 0.14 * phi[g] - slater_cx * rho[g].max(0.0).cbrt();
                        let v_laser = if has_field { p.dot(em_field_au) } else { 0.0 };
                        // SAFETY: `g` belongs exclusively to this worker's `[z_start..z_end)` slab.
                        unsafe {
                            v_ks.write(g, (v_nuc + v_wall + v_hx + v_laser).clamp(-2.0, 2.0));
                        }
                    }
                }
            }
            WorkerDone::Ack
        }
        WorkerJob::HamiltonianStep {
            z_start,
            z_end,
            dt_signed,
            imaginary_time,
            kin_coeff,
            target,
            source,
            v_ks,
        } => {
            for orb in 0..NUM_ORBITALS {
                let g_base = orb * GRID_CELLS;
                for iz in z_start..z_end {
                    for iy in 1..(GRID - 1) {
                        let g_row = g_base + iz * GRID_SLICE + iy * GRID;
                        let v_row = iz * GRID_SLICE + iy * GRID;
                        for ix in 1..(GRID - 1) {
                            let g = g_row + ix;
                            let sc = source[g];
                            let lap = source[g - 1]
                                + source[g + 1]
                                + source[g - GRID]
                                + source[g + GRID]
                                + source[g - GRID_SLICE]
                                + source[g + GRID_SLICE]
                                - 6.0 * sc;
                            let h_psi = -kin_coeff * lap + v_ks[v_row + ix] * sc;
                            // SAFETY: `g` lies inside our exclusive Z-slab of `target`, and `target`
                            // is never aliased with `source` (separate `psi_re`/`psi_im` or `wave_scratch`).
                            unsafe {
                                let next = if imaginary_time {
                                    sc - dt_signed * h_psi
                                } else {
                                    target.read(g) + dt_signed * h_psi
                                };
                                target.write(g, next);
                            }
                        }
                    }
                }
            }
            WorkerDone::Ack
        }
        WorkerJob::DensityCurrent {
            z_start,
            z_end,
            inv_2dx,
            psi_re,
            psi_im,
            out_rho,
            out_vis,
            out_jx,
            out_jy,
            out_jz,
        } => {
            let mut max_vis = 1e-9_f32;
            for iz in z_start..z_end {
                for iy in 1..(GRID - 1) {
                    let v_row = iz * GRID_SLICE + iy * GRID;
                    for ix in 1..(GRID - 1) {
                        let vi = v_row + ix;
                        let r_bohr = index_to_bohr(ix, iy, iz).length();
                        let sb = shell_balance(r_bohr);
                        let mut d_sum = 0.0_f32;
                        let mut cx = 0.0_f32;
                        let mut cy = 0.0_f32;
                        let mut cz = 0.0_f32;
                        for (orb, f) in OCCUPATIONS.into_iter().enumerate() {
                            let g = orb * GRID_CELLS + vi;
                            let pr = psi_re[g];
                            let pi = psi_im[g];
                            d_sum += f * (pr * pr + pi * pi);
                            let gpr_x = (psi_re[g + 1] - psi_re[g - 1]) * inv_2dx;
                            let gpr_y = (psi_re[g + GRID] - psi_re[g - GRID]) * inv_2dx;
                            let gpr_z = (psi_re[g + GRID_SLICE] - psi_re[g - GRID_SLICE]) * inv_2dx;
                            let gpi_x = (psi_im[g + 1] - psi_im[g - 1]) * inv_2dx;
                            let gpi_y = (psi_im[g + GRID] - psi_im[g - GRID]) * inv_2dx;
                            let gpi_z = (psi_im[g + GRID_SLICE] - psi_im[g - GRID_SLICE]) * inv_2dx;
                            cx += f * (pr * gpi_x - pi * gpr_x);
                            cy += f * (pr * gpi_y - pi * gpr_y);
                            cz += f * (pr * gpi_z - pi * gpr_z);
                        }
                        let vis = d_sum * sb;
                        // SAFETY: `vi` belongs exclusively to this worker's `[z_start..z_end)` slab.
                        unsafe {
                            out_rho.write(vi, d_sum);
                            out_vis.write(vi, vis);
                            out_jx.write(vi, cx);
                            out_jy.write(vi, cy);
                            out_jz.write(vi, cz);
                        }
                        if vis > max_vis {
                            max_vis = vis;
                        }
                    }
                }
            }
            WorkerDone::DensityCurrent { max_vis }
        }
        WorkerJob::Electrons {
            worker_id,
            dt_au,
            vis_peak,
            rho,
            vis_rho,
            jx,
            jy,
            jz,
            mut shard,
        } => {
            let inv_dx = (GRID - 1) as f32 / (2.0 * BOHR_HALF);
            let inv_peak = 1.0 / vis_peak.max(1e-9);
            let stride = (0.24 * dt_au).sqrt();
            for e in &mut shard {
                let sample = |field: &[f32]| sample_scalar_trilinear(e.pos_bohr, inv_dx, field);
                let current = Vec3::new(sample(&jx), sample(&jy), sample(&jz));
                // Advect by the probability current, then locally resample with a
                // symmetric Metropolis proposal. Neither step has a preferred axis.
                let v = current / sample(&rho).max(1e-10);
                let advected = e.pos_bohr + v.clamp_length_max(4.0) * dt_au;
                if advected.length_squared() < BOHR_MAX * BOHR_MAX {
                    e.pos_bohr = advected;
                }
                let trial = e.pos_bohr + e.rng.unit_dir() * stride;
                if trial.length_squared() < BOHR_MAX * BOHR_MAX
                    && e.rng.f32() * sample_scalar_trilinear(e.pos_bohr, inv_dx, &rho)
                        <= sample_scalar_trilinear(trial, inv_dx, &rho)
                {
                    e.pos_bohr = trial;
                }
                let final_vis = sample_scalar_trilinear(e.pos_bohr, inv_dx, &vis_rho);
                e.density = (final_vis * inv_peak).clamp(0.0, 1.0);
                e.world_pos = bohr_to_world(e.pos_bohr);
            }
            WorkerDone::Electrons { worker_id, shard }
        }
    }
}

#[inline]
pub fn sample_scalar_trilinear(p_bohr: Vec3, inv_dx: f32, field: &[f32]) -> f32 {
    let max_c = (GRID - 2) as f32 - 0.001;
    let fx = ((p_bohr.x + BOHR_HALF) * inv_dx).clamp(1.0, max_c);
    let fy = ((p_bohr.y + BOHR_HALF) * inv_dx).clamp(1.0, max_c);
    let fz = ((p_bohr.z + BOHR_HALF) * inv_dx).clamp(1.0, max_c);
    let (ix, iy, iz) = (fx as usize, fy as usize, fz as usize);
    let (tx, ty, tz) = (fx - ix as f32, fy - iy as f32, fz - iz as f32);

    let g = grid_index(ix, iy, iz);
    let c00 = field[g] * (1.0 - tx) + field[g + 1] * tx;
    let c10 = field[g + GRID] * (1.0 - tx) + field[g + GRID + 1] * tx;
    let c01 = field[g + GRID_SLICE] * (1.0 - tx) + field[g + GRID_SLICE + 1] * tx;
    let c11 = field[g + GRID_SLICE + GRID] * (1.0 - tx) + field[g + GRID_SLICE + GRID + 1] * tx;
    (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz
}
