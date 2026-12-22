//! Reusable chain-dynamics primitives decoupled from [`super::Colony`], [`super::Field`],
//! fixed `POINTS = 14`, and fixed `HZ = 60`.
//!
//! Includes the SIMD parity length-constraint solver (NEON on aarch64, SSE2 on x86_64,
//! scalar fallback), parallel-transport [`WormFrame`] / [`Spine`] packing, and per-bead
//! pad-traction + zero-sum muscular curvature integration for arbitrary `SpatialWorld`
//! support normals, `dt`, and variable worm lengths/radii.

use glam::Vec3A;

/// Packed GPU spine bead: `[center.xyz + tint, tangent.xyz + avg_link, right.xyz + freq_scale]`.
/// ABI multiplier applied to worm `frequency` when packing `Spine[2][3]` (shared with `crawlers_hdr.glsl` / `crawlers.glsl`).
pub const FREQ_PACK_SCALE: f32 = 0.1;

pub type Spine = [[f32; 4]; 3];

/// Orthonormal parallel-transport frame tracking a chain's twist along its spine.
#[derive(Clone, Copy, Debug)]
pub struct WormFrame {
    pub tangent: Vec3A,
    pub right: Vec3A,
}

impl WormFrame {
    /// Transport `self` onto `tangent` via shortest-arc rotation, guarding against 180° reversal.
    #[inline]
    pub fn transport(self, tangent: Vec3A) -> Self {
        let denom = 1. + self.tangent.dot(tangent);
        let right = if denom > 1e-4 {
            self.right - (self.tangent + tangent) * (self.right.dot(tangent) / denom)
        } else {
            self.right - tangent * self.right.dot(tangent)
        };
        let fallback = if tangent.y.abs() < 0.9 {
            Vec3A::Y
        } else {
            Vec3A::X
        };
        let right = right.normalize_or_zero();
        let right = if right.length_squared() > 0. {
            right
        } else {
            tangent.cross(fallback).normalize()
        };
        Self {
            tangent,
            right: (right - tangent * right.dot(tangent)).normalize(),
        }
    }
}

/// Per-chain visual parameters for [`pack_chain_spines`].
#[derive(Clone, Copy, Debug)]
pub struct SpinePackParams {
    pub alpha: f32,
    pub tint: f32,
    pub frequency: f32,
    pub fallback_axis: Vec3A,
}

/// Interpolate a chain's `previous -> points` pose by `params.alpha`, transport its persistent head
/// [`WormFrame`] along the spine, and write packed [`Spine`] beads into `out` (`out.len() >= points.len()`).
///
/// Updates `head_frame` in place for temporal twist continuity across frames.
pub fn pack_chain_spines(
    previous: &[Vec3A],
    points: &[Vec3A],
    params: SpinePackParams,
    head_frame: &mut Option<WormFrame>,
    out: &mut [Spine],
) -> usize {
    let n = points.len().min(previous.len()).min(out.len());
    if n < 2 {
        return 0;
    }
    let alpha = params.alpha;
    let tint = params.tint;
    let frequency = params.frequency;
    // Tangent convention is head -> tail (`chain[i + 1] - chain[i]`), matching
    // `crawlers.glsl` and `crawlers_hdr.glsl` Hermite midpoints and end caps.
    let head0 = previous[0].lerp(points[0], alpha);
    let head1 = previous[1].lerp(points[1], alpha);
    let mut segment = head1 - head0;
    let mut length = segment.length();
    let mut frame = head_frame.unwrap_or_else(|| {
        let tangent =
            segment.normalize_or(params.fallback_axis.cross(Vec3A::Y).normalize_or(Vec3A::X));
        let side = params.fallback_axis - tangent * params.fallback_axis.dot(tangent);
        let right = if side.length_squared() > 1e-6 {
            side.normalize()
        } else {
            let up = if tangent.y.abs() < 0.9 {
                Vec3A::Y
            } else {
                Vec3A::X
            };
            tangent.cross(up).normalize()
        };
        WormFrame { tangent, right }
    });
    let freq_scale = frequency * FREQ_PACK_SCALE;

    let mut curr_p = head0;
    let mut next_p = head1;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        let next_seg = if i + 1 < n { next_p - curr_p } else { segment };
        let next_len = next_seg.length();
        let tangent = (segment + next_seg).normalize_or(frame.tangent);
        frame = frame.transport(tangent);
        if i == 0 {
            *head_frame = Some(frame);
        }
        *dst = [
            [curr_p.x, curr_p.y, curr_p.z, tint],
            [
                frame.tangent.x,
                frame.tangent.y,
                frame.tangent.z,
                0.5 * (length + next_len),
            ],
            [frame.right.x, frame.right.y, frame.right.z, freq_scale],
        ];
        segment = next_seg;
        length = next_len;
        curr_p = next_p;
        if i + 2 < n {
            next_p = previous[i + 2].lerp(points[i + 2], alpha);
        }
    }
    n
}

/// Solve disjoint distance bonds in alternating parity sweeps (`passes`, typically 5)
/// over an arbitrary-length chain (`points.len() >= 2`, `rest.len() >= points.len() - 1`).
///
/// Batches 4 disjoint bonds at a time using NEON (aarch64) or SSE2 (x86_64) so the CPU
/// computes 4 square roots and reciprocals in one vector op, with an exact scalar tail.
pub fn solve_chain_links(points: &mut [Vec3A], rest: &[f32], passes: usize) {
    let n = points.len();
    if n < 2 || rest.len() < n - 1 {
        return;
    }
    for pass in 0..passes {
        let mut k = pass & 1;

        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON is mandatory on aarch64; `k + 7 < n` guarantees all 8 endpoints
            // (`k..=k+7`) and all 4 bond rest lengths (`k, k+2, k+4, k+6 < n - 1`) exist.
            unsafe {
                let half = vdupq_n_f32(0.5);
                let eps = vdupq_n_f32(f32::EPSILON);
                let xyz_mask = vld1q_u32([u32::MAX, u32::MAX, u32::MAX, 0].as_ptr());
                while k + 7 < n {
                    let ptr = points.as_mut_ptr();
                    let a0 = vld1q_f32(ptr.add(k).cast());
                    let b0 = vld1q_f32(ptr.add(k + 1).cast());
                    let a1 = vld1q_f32(ptr.add(k + 2).cast());
                    let b1 = vld1q_f32(ptr.add(k + 3).cast());
                    let a2 = vld1q_f32(ptr.add(k + 4).cast());
                    let b2 = vld1q_f32(ptr.add(k + 5).cast());
                    let a3 = vld1q_f32(ptr.add(k + 6).cast());
                    let b3 = vld1q_f32(ptr.add(k + 7).cast());
                    let d0 = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(vsubq_f32(b0, a0)),
                        xyz_mask,
                    ));
                    let d1 = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(vsubq_f32(b1, a1)),
                        xyz_mask,
                    ));
                    let d2 = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(vsubq_f32(b2, a2)),
                        xyz_mask,
                    ));
                    let d3 = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(vsubq_f32(b3, a3)),
                        xyz_mask,
                    ));
                    let sq0 = vmulq_f32(d0, d0);
                    let sq1 = vmulq_f32(d1, d1);
                    let sq2 = vmulq_f32(d2, d2);
                    let sq3 = vmulq_f32(d3, d3);
                    let sum01 = vpaddq_f32(sq0, sq1);
                    let sum23 = vpaddq_f32(sq2, sq3);
                    let sqs = vpaddq_f32(sum01, sum23);
                    let lens = vmaxq_f32(vsqrtq_f32(sqs), eps);
                    let rests = vld1q_f32(
                        [
                            *rest.get_unchecked(k),
                            *rest.get_unchecked(k + 2),
                            *rest.get_unchecked(k + 4),
                            *rest.get_unchecked(k + 6),
                        ]
                        .as_ptr(),
                    );
                    let scales = vmulq_f32(vdivq_f32(vsubq_f32(lens, rests), lens), half);
                    let c0 = vmulq_laneq_f32::<0>(d0, scales);
                    let c1 = vmulq_laneq_f32::<1>(d1, scales);
                    let c2 = vmulq_laneq_f32::<2>(d2, scales);
                    let c3 = vmulq_laneq_f32::<3>(d3, scales);
                    vst1q_f32(ptr.add(k).cast(), vaddq_f32(a0, c0));
                    vst1q_f32(ptr.add(k + 1).cast(), vsubq_f32(b0, c0));
                    vst1q_f32(ptr.add(k + 2).cast(), vaddq_f32(a1, c1));
                    vst1q_f32(ptr.add(k + 3).cast(), vsubq_f32(b1, c1));
                    vst1q_f32(ptr.add(k + 4).cast(), vaddq_f32(a2, c2));
                    vst1q_f32(ptr.add(k + 5).cast(), vsubq_f32(b2, c2));
                    vst1q_f32(ptr.add(k + 6).cast(), vaddq_f32(a3, c3));
                    vst1q_f32(ptr.add(k + 7).cast(), vsubq_f32(b3, c3));
                    k += 8;
                }
            }
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is mandatory on x86_64; `k + 7 < n` guarantees all 8 endpoints
            // and 4 rest lengths exist, and `Vec3A` is 16-byte aligned with 4 `f32` lanes.
            unsafe {
                let half = _mm_set1_ps(0.5);
                let eps = _mm_set1_ps(f32::EPSILON);
                let xyz_mask = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));
                while k + 7 < n {
                    let ptr = points.as_mut_ptr();
                    let a0 = _mm_load_ps(ptr.add(k).cast());
                    let b0 = _mm_load_ps(ptr.add(k + 1).cast());
                    let a1 = _mm_load_ps(ptr.add(k + 2).cast());
                    let b1 = _mm_load_ps(ptr.add(k + 3).cast());
                    let a2 = _mm_load_ps(ptr.add(k + 4).cast());
                    let b2 = _mm_load_ps(ptr.add(k + 5).cast());
                    let a3 = _mm_load_ps(ptr.add(k + 6).cast());
                    let b3 = _mm_load_ps(ptr.add(k + 7).cast());
                    let d0 = _mm_and_ps(_mm_sub_ps(b0, a0), xyz_mask);
                    let d1 = _mm_and_ps(_mm_sub_ps(b1, a1), xyz_mask);
                    let d2 = _mm_and_ps(_mm_sub_ps(b2, a2), xyz_mask);
                    let d3 = _mm_and_ps(_mm_sub_ps(b3, a3), xyz_mask);
                    // Transpose 4x3 deltas into SoA (dx, dy, dz) to compute 4 lengths in parallel.
                    let t0 = _mm_unpacklo_ps(d0, d1);
                    let t1 = _mm_unpackhi_ps(d0, d1);
                    let t2 = _mm_unpacklo_ps(d2, d3);
                    let t3 = _mm_unpackhi_ps(d2, d3);
                    let dx = _mm_movelh_ps(t0, t2);
                    let dy = _mm_movehl_ps(t2, t0);
                    let dz = _mm_movelh_ps(t1, t3);
                    let sqs = _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                        _mm_mul_ps(dz, dz),
                    );
                    let lens = _mm_max_ps(_mm_sqrt_ps(sqs), eps);
                    let rests = _mm_setr_ps(
                        *rest.get_unchecked(k),
                        *rest.get_unchecked(k + 2),
                        *rest.get_unchecked(k + 4),
                        *rest.get_unchecked(k + 6),
                    );
                    let scales = _mm_mul_ps(_mm_div_ps(_mm_sub_ps(lens, rests), lens), half);
                    let s0 = _mm_shuffle_ps::<0x00>(scales, scales);
                    let s1 = _mm_shuffle_ps::<0x55>(scales, scales);
                    let s2 = _mm_shuffle_ps::<0xAA>(scales, scales);
                    let s3 = _mm_shuffle_ps::<0xFF>(scales, scales);
                    let c0 = _mm_mul_ps(d0, s0);
                    let c1 = _mm_mul_ps(d1, s1);
                    let c2 = _mm_mul_ps(d2, s2);
                    let c3 = _mm_mul_ps(d3, s3);
                    _mm_store_ps(ptr.add(k).cast(), _mm_add_ps(a0, c0));
                    _mm_store_ps(ptr.add(k + 1).cast(), _mm_sub_ps(b0, c0));
                    _mm_store_ps(ptr.add(k + 2).cast(), _mm_add_ps(a1, c1));
                    _mm_store_ps(ptr.add(k + 3).cast(), _mm_sub_ps(b1, c1));
                    _mm_store_ps(ptr.add(k + 4).cast(), _mm_add_ps(a2, c2));
                    _mm_store_ps(ptr.add(k + 5).cast(), _mm_sub_ps(b2, c2));
                    _mm_store_ps(ptr.add(k + 6).cast(), _mm_add_ps(a3, c3));
                    _mm_store_ps(ptr.add(k + 7).cast(), _mm_sub_ps(b3, c3));
                    k += 8;
                }
            }
        }

        while k + 1 < n {
            // SAFETY: `k + 1 < n` and `rest.len() >= n - 1`.
            unsafe {
                let a = *points.get_unchecked(k);
                let b = *points.get_unchecked(k + 1);
                let delta = b - a;
                let length = delta.length().max(f32::EPSILON);
                let correction = delta * ((length - *rest.get_unchecked(k)) * 0.5 / length);
                *points.get_unchecked_mut(k) = a + correction;
                *points.get_unchecked_mut(k + 1) = b - correction;
            }
            k += 2;
        }
    }
}

/// Fine-grained steering, peristaltic gait, wall-climb, and downhill suppression parameters.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct ChainGaitConfig {
    pub scout_power: i32,
    pub axis_bias: f32,
    pub scout_axis_base: f32,
    pub scout_axis_wave: f32,
    pub goal_softening: f32,
    pub scout_speed_penalty: f32,
    pub probe_freq_scale: f32,
    pub probe_power: i32,
    pub tail_steer_base: f32,
    pub tail_steer_front: f32,
    pub tread_base: f32,
    pub tread_front: f32,
    pub climb_base: f32,
    pub climb_crest: f32,
    pub grip_wave_base: f32,
    pub grip_wave_amp: f32,
    pub grip_front_base: f32,
    pub grip_front_scale: f32,
    pub grip_press_boost: f32,
    pub grip_max: f32,
    pub arch_beads: usize,
    pub arch_amp: f32,
    pub lateral_wave_amp: f32,
    pub vertical_wave_amp: f32,
    /// `goal.y - head.y` threshold where upward wall-climb & adhesion start fading out (negative = downhill).
    /// Set equal to `downhill_climb_zero_dy` (`0.0`) to disable downhill climb suppression.
    pub downhill_climb_start_dy: f32,
    /// `goal.y - head.y` threshold where upward wall-climb & adhesion reach zero (must be `< downhill_climb_start_dy` to activate).
    pub downhill_climb_zero_dy: f32,
}

impl Default for ChainGaitConfig {
    fn default() -> Self {
        Self {
            scout_power: 5,
            axis_bias: 0.28,
            scout_axis_base: 1.05,
            scout_axis_wave: 0.34,
            goal_softening: 0.24,
            scout_speed_penalty: 0.32,
            probe_freq_scale: 0.48,
            probe_power: 3,
            tail_steer_base: 0.15,
            tail_steer_front: 0.85,
            tread_base: 0.72,
            tread_front: 0.68,
            climb_base: 0.58,
            climb_crest: 0.74,
            grip_wave_base: 0.5,
            grip_wave_amp: 0.36,
            grip_front_base: 0.42,
            grip_front_scale: 0.58,
            grip_press_boost: 0.25,
            grip_max: 0.95,
            arch_beads: 4,
            arch_amp: 0.23,
            lateral_wave_amp: 0.20,
            vertical_wave_amp: 0.055,
            downhill_climb_start_dy: -0.25,
            downhill_climb_zero_dy: -0.85,
        }
    }
}

/// Gait & muscle parameters for [`step_chain_locomotion`] on arbitrary worlds / `dt` / lengths.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct ChainLocomotionConfig {
    pub link: f32,
    pub gravity: f32,
    pub speed: f32,
    pub traction: f32,
    pub adhesion: f32,
    pub crest_links: f32,
    pub turn_rate: f32,
    pub contraction: f32,
    pub wave_spacing: f32,
    pub bend: f32,
    pub link_passes: usize,
    pub gait: ChainGaitConfig,
}

impl Default for ChainLocomotionConfig {
    fn default() -> Self {
        Self::from(super::Settings::default())
    }
}

impl From<super::Settings> for ChainLocomotionConfig {
    fn from(s: super::Settings) -> Self {
        Self {
            link: s.link,
            gravity: s.gravity,
            speed: s.speed,
            traction: s.traction,
            adhesion: s.adhesion,
            crest_links: s.crest_links,
            turn_rate: s.turn_rate,
            contraction: s.contraction,
            wave_spacing: s.wave_spacing,
            bend: s.bend,
            link_passes: 5,
            gait: ChainGaitConfig::default(),
        }
    }
}

/// Per-worm persistent locomotion state for [`step_chain_locomotion`].
#[derive(Clone, Copy, Debug)]
pub struct ChainState {
    pub phase: f32,
    pub frequency: f32,
    pub axis: Vec3A,
    pub tint: f32,
    pub heading: Vec3A,
}

/// Per-tick steering and timing inputs for [`step_chain_locomotion`].
#[derive(Clone, Copy, Debug)]
pub struct ChainStepInput {
    pub goal: Vec3A,
    pub time: f32,
    pub dt: f32,
    /// Post-scatter recovery factor in `[0, 1]`.
    pub ready: f32,
    /// Per-worm locomotion speed multiplier (e.g. `1.0` normal, `< 1.0` injured, `> 1.0` sprinting).
    pub speed_scale: f32,
}

impl Default for ChainStepInput {
    fn default() -> Self {
        Self {
            goal: Vec3A::ZERO,
            time: 0.0,
            dt: 1.0 / 60.0,
            ready: 1.0,
            speed_scale: 1.0,
        }
    }
}

impl ChainStepInput {
    #[inline]
    pub const fn new(goal: Vec3A, time: f32, dt: f32, ready: f32) -> Self {
        Self {
            goal,
            time,
            dt,
            ready,
            speed_scale: 1.0,
        }
    }

    #[inline]
    pub const fn with_speed_scale(mut self, speed_scale: f32) -> Self {
        self.speed_scale = speed_scale;
        self
    }
}

/// Integrate one muscular locomotion step (per-bead pad traction against arbitrary
/// `SpatialWorld` supports, zero-sum internal curvature, and SIMD parity link projection)
/// for a variable-length chain with arbitrary `dt`.
///
/// `supports[i]` holds `Some((surface_normal, crest_rise))` for each bead resting on a
/// surface, or `None` if airborne. `rest_out` (`len >= points.len() - 1`) receives the
/// peristaltic rest lengths for use in later constraint passes.
pub fn step_chain_locomotion(
    points: &mut [Vec3A],
    velocities: &[Vec3A],
    supports: &[Option<(Vec3A, f32)>],
    rest_out: &mut [f32],
    state: &mut ChainState,
    input: ChainStepInput,
    cfg: &ChainLocomotionConfig,
) {
    let ChainStepInput {
        goal,
        time,
        dt,
        ready,
        speed_scale,
    } = input;
    let speed_scale = if speed_scale.is_finite() {
        speed_scale.max(0.0)
    } else {
        1.0
    };
    let n = points.len();
    if n < 3 || velocities.len() < n || rest_out.len() < n - 1 || dt <= 0. || !dt.is_finite() {
        return;
    }
    let (sin_step, cos_step) = cfg.wave_spacing.sin_cos();
    let turn = 1. - (-cfg.turn_rate * dt).exp();
    let phase = time * state.frequency + state.phase;
    let (mut s, mut c) = phase.sin_cos();
    let g = &cfg.gait;
    let scout = state.tint.powi(g.scout_power);
    let delta = (goal - points[0]).with_y(0.)
        + state.axis * (g.axis_bias + scout * (g.scout_axis_base + g.scout_axis_wave * c));
    let desired = delta / (g.goal_softening + delta.length_squared()).sqrt();
    state.heading = state.heading.lerp(desired, turn);
    let drive =
        state.heading * (cfg.speed * speed_scale * ready * (1. - g.scout_speed_penalty * scout));
    let probe = (0.5 + 0.5 * (phase * g.probe_freq_scale + state.phase).sin()).powi(g.probe_power);
    let climb_up = if g.downhill_climb_zero_dy < g.downhill_climb_start_dy {
        let dy = goal.y - points[0].y;
        ((dy - g.downhill_climb_zero_dy) / (g.downhill_climb_start_dy - g.downhill_climb_zero_dy))
            .clamp(0., 1.)
    } else {
        1.0
    };

    let inv_last = 1. / (n - 1) as f32;
    let crest_denom = (cfg.crest_links * cfg.link).max(1e-5);
    let mut ahead = points[0];
    for i in 0..n {
        if let Some(rest) = rest_out.get_mut(i) {
            *rest = cfg.link * (1. - cfg.contraction * (0.5 + 0.5 * c));
        }
        let mut speed = velocities[i] - Vec3A::Y * (cfg.gravity * dt);
        if let Some((normal, rise)) = supports.get(i).copied().flatten() {
            let front = 1. - i as f32 * inv_last;
            let press = (-drive.dot(normal)).max(0.) * climb_up;
            let spine = (ahead - points[i]).normalize_or_zero();
            let axial = spine * drive.dot(spine).max(0.);
            let crawl = axial.lerp(drive, g.tail_steer_base + g.tail_steer_front * front);
            let crest = (rise / crest_denom).clamp(0., 1.);
            let tread = crawl * (g.tread_base + g.tread_front * front)
                + Vec3A::Y * (press * (g.climb_base + g.climb_crest * crest));
            let slip = tread - speed;
            let tangent = slip - normal * slip.dot(normal);
            let grip = ((g.grip_wave_base + g.grip_wave_amp * c)
                * (g.grip_front_base + g.grip_front_scale * front)
                + press * g.grip_press_boost)
                .min(g.grip_max);
            speed += (tangent * grip).clamp_length_max(cfg.traction * dt);
            if press > 0. && cfg.adhesion > 0. {
                speed -= normal * (speed.dot(normal) + press * cfg.adhesion);
            }
        }
        ahead = points[i];
        points[i] += speed * dt;
        (s, c) = (cos_step * s - sin_step * c, sin_step * s + cos_step * c);
    }

    // Zero-sum internal curvature redistribution (weights -1/2, +1, -1/2) for arbitrary chain length N.
    let (mut cur_s, mut cur_c) = phase.sin_cos();
    let mut lag_s = cur_s;
    for i in 1..n - 1 {
        let (next_s, next_c) = (
            cos_step * cur_s - sin_step * cur_c,
            sin_step * cur_s + cos_step * cur_c,
        );
        let wi = next_s;
        let w_prev = lag_s;
        lag_s = next_s;
        cur_s = next_s;
        cur_c = next_c;

        let tangent = (points[i - 1] - points[i + 1]).normalize_or(state.heading);
        let side = tangent.cross(Vec3A::Y).normalize_or(state.axis);
        let arch = if i < g.arch_beads {
            g.arch_amp * probe
        } else {
            0.
        };
        let target = (side * (wi * g.lateral_wave_amp)
            + Vec3A::Y * (arch + w_prev * g.vertical_wave_amp))
            * cfg.link;
        let bend = (points[i - 1] + points[i + 1]) * 0.5 - points[i];
        let error = bend - target;
        let correction = (error - tangent * error.dot(tangent)) * cfg.bend;
        points[i] += correction;
        points[i - 1] -= correction * 0.5;
        points[i + 1] -= correction * 0.5;
    }

    solve_chain_links(points, rest_out, cfg.link_passes);
}

/// Tunable radial scatter impulse parameters for [`scatter_chain`] / [`scatter_chains`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct ScatterConfig {
    pub axis_scale: f32,
    pub lift_base: f32,
    pub lift_tint: f32,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub freq_ref: f32,
    pub distance_falloff: f32,
}

impl Default for ScatterConfig {
    fn default() -> Self {
        Self {
            axis_scale: 0.36,
            lift_base: 0.24,
            lift_tint: 0.55,
            freq_base: 0.56,
            freq_scale: 0.13,
            freq_ref: 6.0,
            distance_falloff: 0.28,
        }
    }
}

/// Apply a radial scatter impulse to a single variable-length chain in place.
#[inline]
pub fn scatter_chain(
    points: &[Vec3A],
    velocities: &mut [Vec3A],
    state: &ChainState,
    origin: Vec3A,
    speed: f32,
    cfg: &ScatterConfig,
) {
    if points.is_empty() || !origin.is_finite() || !speed.is_finite() {
        return;
    }
    let mid = points[points.len() / 2];
    let delta = mid - origin;
    let impulse = (delta.with_y(0.).normalize_or(state.axis)
        + state.axis * cfg.axis_scale
        + Vec3A::Y * (cfg.lift_base + state.tint * cfg.lift_tint))
        * (speed * (cfg.freq_base + cfg.freq_scale * (state.frequency - cfg.freq_ref))
            / (1. + cfg.distance_falloff * delta.length_squared()));
    for v in velocities.iter_mut().take(points.len()) {
        *v += impulse;
    }
}

/// Apply a radial scatter impulse across a flat batch of equal-length chains (`SpatialWorld` swarms
/// without `Colony`/`Field`).
pub fn scatter_chains(
    points: &[Vec3A],
    velocities: &mut [Vec3A],
    states: &[ChainState],
    beads_per_chain: usize,
    origin: Vec3A,
    speed: f32,
    cfg: &ScatterConfig,
) {
    if beads_per_chain == 0 || !origin.is_finite() || !speed.is_finite() {
        return;
    }
    for ((pts, vels), state) in points
        .chunks_exact(beads_per_chain)
        .zip(velocities.chunks_exact_mut(beads_per_chain))
        .zip(states)
    {
        scatter_chain(pts, vels, state, origin, speed, cfg);
    }
}

/// Multi-layer stacked-chain contact parameters (normal separation + tangential friction + upper riding thrust).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct StackedContactConfig {
    /// Bead collision diameter (`2 * radius`).
    pub diameter: f32,
    /// Query search radius (`>= diameter`).
    pub query_radius: f32,
    /// Normal separation stiffness (`0.5` = exact symmetric half-overlap separation).
    pub stiffness: f32,
    /// Tangential velocity-difference damping factor (`0.0..=1.0`).
    pub friction: f32,
    /// Riding thrust speed (`speed * ready * dt`) applied to the upper bead along its chain heading.
    pub thrust_step: f32,
    /// Minimum vertical normal component (`|n.y|`) to consider one bead riding on top of another.
    pub ride_normal_y: f32,
}

impl Default for StackedContactConfig {
    fn default() -> Self {
        Self {
            diameter: 0.094,
            query_radius: 0.094,
            stiffness: 0.5,
            friction: 0.28,
            thrust_step: 0.015,
            ride_normal_y: 0.25,
        }
    }
}

/// Project inter-body contacts across stacked variable-length crawler chains using a prebuilt
/// [`crate::SpatialHash3D`], combining normal separation, tangential friction, and upper-worm
/// riding thrust so multi-layer piles crawl over each other instead of sliding apart.
///
/// `chain_of[i]` identifies the chain owning bead `i` (bonded neighbors `|i - j| == 1` in the
/// same chain are skipped). `headings[chain_idx]` provides each chain's horizontal drive heading.
pub fn project_chain_contacts(
    hash: &crate::SpatialHash3D,
    points: &mut [Vec3A],
    previous: &[Vec3A],
    chain_of: &[u32],
    headings: &[Vec3A],
    cfg: &StackedContactConfig,
) -> usize {
    let diameter = cfg.diameter;
    if diameter <= 0. || !diameter.is_finite() {
        return 0;
    }
    let n = points.len().min(previous.len()).min(chain_of.len());
    let stiff = cfg.stiffness.clamp(0.0, 0.5);
    let fric = cfg.friction.clamp(0.0, 1.0);
    let thrust = cfg.thrust_step.max(0.0);
    let ride_y = cfg.ride_normal_y.clamp(0.0, 1.0);
    hash.project_built(
        &mut points[..n],
        diameter,
        cfg.query_radius.max(diameter),
        |i, j, delta, d2| {
            let ci = chain_of[i];
            let cj = chain_of[j];
            if ci == cj && i.abs_diff(j) <= 1 {
                return Vec3A::ZERO;
            }
            let dist = d2.sqrt();
            let normal = if dist > 1e-6 { delta / dist } else { Vec3A::Y };
            let mut push = normal * ((diameter - dist) * stiff);
            // Tangential friction from implicit step velocities (p - prev).
            if fric > 0. {
                let rel_v = delta - (previous[i] - previous[j]);
                let tang = rel_v - normal * rel_v.dot(normal);
                push -= tang * (fric * 0.5);
            }
            // Upper-worm riding thrust: whichever bead sits above pushes forward along its heading.
            if thrust > 0. && normal.y.abs() >= ride_y {
                let upper_chain = if normal.y >= 0. { ci } else { cj } as usize;
                if let Some(&h) = headings.get(upper_chain) {
                    let sign = if normal.y >= 0. { 1.0 } else { -1.0 };
                    let drive = h - normal * h.dot(normal);
                    push += drive * (thrust * 0.5 * sign);
                }
            }
            push
        },
    )
}

/// Optional per-bead overrides for [`project_chain_contacts_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ChainContactOptions<'a> {
    /// Optional per-bead contiguous chunk ID. Adjacent beads `|i - j| == 1` only skip collision
    /// when both belong to the same chain **and** the same chunk (allowing severed halves to collide).
    pub chunk_of: Option<&'a [u32]>,
    /// Optional per-bead friction override (`0.0..=1.0`); pair friction uses the max of both beads.
    pub friction_of: Option<&'a [f32]>,
    /// Optional per-bead dead/corpse mask (`true` suppresses upper-worm riding thrust).
    pub dead_of: Option<&'a [bool]>,
}

/// Extended version of [`project_chain_contacts`] supporting severed chunk discontinuities,
/// per-bead friction overrides, and dead/corpse masks.
pub fn project_chain_contacts_with(
    hash: &crate::SpatialHash3D,
    points: &mut [Vec3A],
    previous: &[Vec3A],
    chain_of: &[u32],
    headings: &[Vec3A],
    cfg: &StackedContactConfig,
    opts: ChainContactOptions<'_>,
) -> usize {
    let diameter = cfg.diameter;
    if diameter <= 0. || !diameter.is_finite() {
        return 0;
    }
    let n = points.len().min(previous.len()).min(chain_of.len());
    let stiff = cfg.stiffness.clamp(0.0, 0.5);
    let default_fric = cfg.friction.clamp(0.0, 1.0);
    let thrust = cfg.thrust_step.max(0.0);
    let ride_y = cfg.ride_normal_y.clamp(0.0, 1.0);
    hash.project_built(
        &mut points[..n],
        diameter,
        cfg.query_radius.max(diameter),
        |i, j, delta, d2| {
            let ci = chain_of[i];
            let cj = chain_of[j];
            if ci == cj && i.abs_diff(j) <= 1 {
                let same_chunk = opts
                    .chunk_of
                    .is_none_or(|chunks| chunks.get(i).copied() == chunks.get(j).copied());
                if same_chunk {
                    return Vec3A::ZERO;
                }
            }
            let dist = d2.sqrt();
            let normal = if dist > 1e-6 { delta / dist } else { Vec3A::Y };
            let mut push = normal * ((diameter - dist) * stiff);
            let fric = match opts.friction_of {
                Some(fs) => {
                    let fi = fs.get(i).copied().unwrap_or(default_fric);
                    let fj = fs.get(j).copied().unwrap_or(default_fric);
                    fi.max(fj).clamp(0.0, 1.0)
                }
                None => default_fric,
            };
            if fric > 0. {
                let rel_v = delta - (previous[i] - previous[j]);
                let tang = rel_v - normal * rel_v.dot(normal);
                push -= tang * (fric * 0.5);
            }
            if thrust > 0. && normal.y.abs() >= ride_y {
                let upper_bead = if normal.y >= 0. { i } else { j };
                let upper_dead = opts
                    .dead_of
                    .and_then(|d| d.get(upper_bead).copied())
                    .unwrap_or(false);
                if !upper_dead {
                    let upper_chain = if normal.y >= 0. { ci } else { cj } as usize;
                    if let Some(&h) = headings.get(upper_chain) {
                        let sign = if normal.y >= 0. { 1.0 } else { -1.0 };
                        let drive = h - normal * h.dot(normal);
                        push += drive * (thrust * 0.5 * sign);
                    }
                }
            }
            push
        },
    )
}
