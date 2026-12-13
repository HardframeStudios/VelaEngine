//! Persistent multi-core worker pool and 3D Hartree atomic-unit PDE / Bohmian kernels.
use std::{
    f32::consts::TAU,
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
pub const BOHR_MAX: f32 = 25.8;
pub const WORLD_RADIUS: f32 = 3.06;
pub const NUCLEAR_CAVITY_WORLD: f32 = 0.22;
pub const RADIAL_GAMMA: f32 = 0.75;

pub const DT_QUANTUM: f32 = 0.055;
pub const TDSE_SUBSTEPS: usize = 7;
pub const POISSON_SWEEPS: usize = 6;

/// Monte Carlo samples of a normalized density, not individual electrons.
pub const DENSITY_SAMPLES: usize = 14_336;
/// Filled noble-gas valence shell: two electrons each in s, px, py, pz.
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
    1.0 + 0.085 * r_bohr * r_bohr
}

#[derive(Clone, Copy, Debug)]
pub struct ElectronState {
    pub prev_world: Vec3,
    pub pos_bohr: Vec3,
    pub world_pos: Vec3,
    pub density: f32,
    pub rng: Rng,
}

#[derive(Clone, Copy, Debug)]
pub struct NucleonBody {
    pub prev_pos: Vec3,
    pub pos: Vec3,
    pub vel: Vec3,
    pub force: Vec3,
    pub is_proton: bool,
}

pub enum WorkerJob {
    Poisson {
        worker_id: usize,
        z_start: usize,
        z_end: usize,
        four_pi_dx2: f32,
        omega: f32,
        phi: Arc<Vec<f32>>,
        rho: Arc<Vec<f32>>,
        out: Vec<f32>,
    },
    HamiltonianStep {
        worker_id: usize,
        z_start: usize,
        z_end: usize,
        dt_signed: f32,
        imaginary_time: bool,
        kin_coeff: f32,
        target: Arc<Vec<f32>>,
        source: Arc<Vec<f32>>,
        v_ks: Arc<Vec<f32>>,
        out: Vec<f32>,
    },
    DensityCurrent {
        worker_id: usize,
        z_start: usize,
        z_end: usize,
        inv_2dx: f32,
        psi_re: Arc<Vec<f32>>,
        psi_im: Arc<Vec<f32>>,
        out_rho: Vec<f32>,
        out_vis: Vec<f32>,
        out_jx: Vec<f32>,
        out_jy: Vec<f32>,
        out_jz: Vec<f32>,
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
    Poisson {
        worker_id: usize,
        z_start: usize,
        out: Vec<f32>,
    },
    HamiltonianStep {
        worker_id: usize,
        z_start: usize,
        out: Vec<f32>,
    },
    DensityCurrent {
        worker_id: usize,
        z_start: usize,
        max_vis: f32,
        out_rho: Vec<f32>,
        out_vis: Vec<f32>,
        out_jx: Vec<f32>,
        out_jy: Vec<f32>,
        out_jz: Vec<f32>,
    },
    Electrons {
        worker_id: usize,
        shard: Vec<ElectronState>,
    },
}

pub type DcSlab = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

pub struct WorkerPool {
    pub count: usize,
    pub senders: Vec<mpsc::Sender<WorkerJob>>,
    pub replies: mpsc::Receiver<WorkerDone>,
    pub handles: Vec<JoinHandle<()>>,
    pub z_ranges: Vec<(usize, usize)>,
    pub poisson_slabs: Vec<Vec<f32>>,
    pub wave_slabs: Vec<Vec<f32>>,
    pub dc_slabs: Vec<DcSlab>,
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
        let mut poisson_slabs = Vec::with_capacity(count);
        let mut wave_slabs = Vec::with_capacity(count);
        let mut dc_slabs = Vec::with_capacity(count);

        let per = interior.div_ceil(count);
        for wid in 0..count {
            let z0 = (1 + wid * per).min(GRID - 1);
            let z1 = (z0 + per).min(GRID - 1);
            let cells = (z1 - z0) * GRID_SLICE;
            z_ranges.push((z0, z1));
            poisson_slabs.push(vec![0.0; cells]);
            wave_slabs.push(vec![0.0; NUM_ORBITALS * cells]);
            dc_slabs.push((
                vec![0.0; cells],
                vec![0.0; cells],
                vec![0.0; cells],
                vec![0.0; cells],
                vec![0.0; cells],
            ));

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
            poisson_slabs,
            wave_slabs,
            dc_slabs,
        }
    }
}

pub fn run_worker_job(job: WorkerJob) -> WorkerDone {
    match job {
        WorkerJob::Poisson {
            worker_id,
            z_start,
            z_end,
            four_pi_dx2,
            omega,
            phi,
            rho,
            mut out,
        } => {
            let keep = 1.0 - omega;
            let scale = omega * (1.0 / 6.0);
            for iz in z_start..z_end {
                let dz = iz - z_start;
                for iy in 1..(GRID - 1) {
                    let l_row = dz * GRID_SLICE + iy * GRID;
                    let g_row = iz * GRID_SLICE + iy * GRID;
                    out[l_row] = 0.0;
                    out[l_row + GRID - 1] = 0.0;
                    for ix in 1..(GRID - 1) {
                        let g = g_row + ix;
                        let nbr = phi[g - 1]
                            + phi[g + 1]
                            + phi[g - GRID]
                            + phi[g + GRID]
                            + phi[g - GRID_SLICE]
                            + phi[g + GRID_SLICE];
                        out[l_row + ix] = keep * phi[g] + scale * (nbr + four_pi_dx2 * rho[g]);
                    }
                }
            }
            WorkerDone::Poisson {
                worker_id,
                z_start,
                out,
            }
        }
        WorkerJob::HamiltonianStep {
            worker_id,
            z_start,
            z_end,
            dt_signed,
            imaginary_time,
            kin_coeff,
            target,
            source,
            v_ks,
            mut out,
        } => {
            let slab_cells = (z_end - z_start) * GRID_SLICE;
            out.fill(0.0);
            for orb in 0..NUM_ORBITALS {
                let g_base = orb * GRID_CELLS;
                let l_base = orb * slab_cells;
                for iz in z_start..z_end {
                    let dz = iz - z_start;
                    for iy in 1..(GRID - 1) {
                        let l_row = l_base + dz * GRID_SLICE + iy * GRID;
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
                            out[l_row + ix] = if imaginary_time {
                                sc - dt_signed * h_psi
                            } else {
                                target[g] + dt_signed * h_psi
                            };
                        }
                    }
                }
            }
            WorkerDone::HamiltonianStep {
                worker_id,
                z_start,
                out,
            }
        }
        WorkerJob::DensityCurrent {
            worker_id,
            z_start,
            z_end,
            inv_2dx,
            psi_re,
            psi_im,
            mut out_rho,
            mut out_vis,
            mut out_jx,
            mut out_jy,
            mut out_jz,
        } => {
            out_rho.fill(0.0);
            out_vis.fill(0.0);
            out_jx.fill(0.0);
            out_jy.fill(0.0);
            out_jz.fill(0.0);
            let mut max_vis = 1e-9_f32;
            for iz in z_start..z_end {
                let dz = iz - z_start;
                for iy in 1..(GRID - 1) {
                    let l_row = dz * GRID_SLICE + iy * GRID;
                    let v_row = iz * GRID_SLICE + iy * GRID;
                    for ix in 1..(GRID - 1) {
                        let li = l_row + ix;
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
                        out_rho[li] = d_sum;
                        out_vis[li] = vis;
                        out_jx[li] = cx;
                        out_jy[li] = cy;
                        out_jz[li] = cz;
                        if vis > max_vis {
                            max_vis = vis;
                        }
                    }
                }
            }
            WorkerDone::DensityCurrent {
                worker_id,
                z_start,
                max_vis,
                out_rho,
                out_vis,
                out_jx,
                out_jy,
                out_jz,
            }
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
                e.prev_world = e.world_pos;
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
