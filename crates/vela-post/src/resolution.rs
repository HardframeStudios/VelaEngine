//! Per-view GPU budget feedback. No allocations or synchronous readbacks.

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DynamicResolution {
    pub target_ms: f32,
    pub min_scale: f32,
    pub max_scale: f32,
}

impl Default for DynamicResolution {
    fn default() -> Self {
        Self {
            target_ms: 1000. / 60.,
            min_scale: 0.5,
            max_scale: 1.,
        }
    }
}

impl DynamicResolution {
    pub fn clamp(self, scale: f32) -> f32 {
        let max = if self.max_scale.is_finite() {
            self.max_scale.clamp(0.5, 1.)
        } else {
            1.
        };
        let min = if self.min_scale.is_finite() {
            self.min_scale.max(0.5).min(max)
        } else {
            0.5_f32.min(max)
        };
        scale.max(min).min(max)
    }

    /// Bit-exact equality treating NaN fields consistently so invalid configs never loop-reset.
    #[inline]
    pub fn same_config(self, other: Self) -> bool {
        self.target_ms.to_bits() == other.target_ms.to_bits()
            && self.min_scale.to_bits() == other.min_scale.to_bits()
            && self.max_scale.to_bits() == other.max_scale.to_bits()
    }
}

#[derive(Debug)]
pub struct ResolutionController {
    pub scale: f32,
    pub samples: [f32; 16],
    pub count: usize,
    pub overload: u8,
    pub last_ms: Option<f32>,
    pub view: Option<([u32; 2], DynamicResolution)>,
    /// Lowest render scale observed since the last reset.
    pub min_scale_observed: f32,
    /// Highest render scale observed since the last reset.
    pub max_scale_observed: f32,
    /// Number of update ticks spent pinned at `config.min_scale`.
    pub frames_at_min_scale: u64,
    /// Number of times the controller actually changed `scale`.
    pub resize_count: u64,
    /// Accumulated measured GPU frame milliseconds spent pinned at `config.min_scale`.
    pub ms_at_min_scale: f64,
    /// Total update ticks recorded since the last [`Self::reset`] or [`Self::reset_stats`].
    pub total_frames: u64,
    /// Rolling 16-frame history of applied render scales for settling visibility.
    pub scale_history: [f32; 16],
    pub scale_history_len: usize,
    pub scale_history_pos: usize,
}

impl Default for ResolutionController {
    fn default() -> Self {
        Self {
            scale: 1.,
            samples: [0.; 16],
            count: 0,
            overload: 0,
            last_ms: None,
            view: None,
            min_scale_observed: 1.,
            max_scale_observed: 1.,
            frames_at_min_scale: 0,
            resize_count: 0,
            ms_at_min_scale: 0.,
            total_frames: 0,
            scale_history: [1.; 16],
            scale_history_len: 0,
            scale_history_pos: 0,
        }
    }
}

impl ResolutionController {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Clear warmup telemetry counters and rolling scale extremes without altering
    /// the current render `scale`, sample window, or display configuration.
    pub fn reset_stats(&mut self) {
        self.min_scale_observed = self.scale;
        self.max_scale_observed = self.scale;
        self.frames_at_min_scale = 0;
        self.resize_count = 0;
        self.ms_at_min_scale = 0.;
        self.total_frames = 0;
        self.scale_history = [self.scale; 16];
        self.scale_history_len = 0;
        self.scale_history_pos = 0;
    }

    /// `(min_scale, max_scale)` across the rolling window of up to 16 recent frames.
    pub fn rolling_scale_range(&self) -> (f32, f32) {
        if self.scale_history_len == 0 {
            return (self.scale, self.scale);
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &s in &self.scale_history[..self.scale_history_len] {
            lo = lo.min(s);
            hi = hi.max(s);
        }
        (lo, hi)
    }

    #[inline]
    pub fn record_scale_sample(&mut self, min_bound: f32, ms: Option<f32>) {
        self.total_frames += 1;
        self.min_scale_observed = self.min_scale_observed.min(self.scale);
        self.max_scale_observed = self.max_scale_observed.max(self.scale);
        self.scale_history[self.scale_history_pos] = self.scale;
        self.scale_history_pos = (self.scale_history_pos + 1) & 15;
        if self.scale_history_len < self.scale_history.len() {
            self.scale_history_len += 1;
        }
        if (self.scale - min_bound).abs() <= 1e-4 {
            self.frames_at_min_scale += 1;
            if let Some(m) = ms.filter(|v| v.is_finite() && *v > 0.) {
                self.ms_at_min_scale += f64::from(m);
            }
        }
    }

    pub fn is_view(&self, display: [u32; 2], config: DynamicResolution) -> bool {
        self.view
            .is_some_and(|(d, c)| d == display && c.same_config(config))
    }

    /// Supply each fresh GPU duration once. Missing samples hold the current scale.
    /// A changed budget or display starts a fresh window at the upper bound.
    pub fn update(&mut self, display: [u32; 2], config: DynamicResolution, ms: Option<f32>) -> f32 {
        self.update_samples(display, config, ms)
    }

    /// Consume all retired samples in submission order, but count only one display tick.
    pub fn update_samples(
        &mut self,
        display: [u32; 2],
        config: DynamicResolution,
        samples: impl IntoIterator<Item = f32>,
    ) -> f32 {
        let min_bound = config.clamp(0.5);
        if !self.is_view(display, config) {
            self.reset();
            self.view = Some((display, config));
            self.scale = config.clamp(1.);
            self.min_scale_observed = self.scale;
            self.max_scale_observed = self.scale;
            self.record_scale_sample(min_bound, samples.into_iter().last());
            return self.scale;
        }
        let mut latest = None;
        for ms in samples.into_iter().filter(|ms| ms.is_finite() && *ms > 0.) {
            latest = Some(ms);
            if config.target_ms.is_finite() && config.target_ms > 0. {
                self.observe(config, ms);
            }
        }
        self.record_scale_sample(min_bound, latest);
        self.scale
    }

    pub fn observe(&mut self, config: DynamicResolution, ms_val: f32) {
        let budget = config.target_ms;
        self.samples[self.count] = ms_val;
        self.count += 1;
        self.overload = if ms_val > 1.5 * budget {
            self.overload + 1
        } else {
            0
        };
        // React to sustained severe overruns without waiting for the entire window.
        let cost = if self.overload >= 4 {
            ms_val
        } else if self.count == self.samples.len() {
            trimmed_ms(&self.samples)
        } else {
            return;
        };
        self.count = 0;
        self.overload = 0;
        self.last_ms = Some(cost);
        if cost > budget * 1.04 || cost < budget * 0.88 {
            // Pixel cost is quadratic in scale. Rate limit growth more than
            // shrinkage; quantize to avoid reallocating on tiny fluctuations.
            let next = self.scale * (budget / cost).sqrt();
            // Outside the deadband, always cross at least one grid boundary,
            // including when the current scale is a non-grid budget bound.
            let units = self.scale * 32.;
            let rounded = (next * 32.).round();
            let step = if cost > budget {
                rounded.min(units.ceil() - 1.)
            } else {
                rounded.max(units.floor() + 1.)
            } / 32.;
            let next_scale = config.clamp(step.clamp(self.scale - 0.125, self.scale + 0.0625));
            if next_scale != self.scale {
                self.scale = next_scale;
                self.resize_count += 1;
            }
        }
    }
}

/// Drop a single scheduler spike and the fastest sample. Inputs are finite,
/// strictly positive timings. Reduce independent lanes before horizontal sums.
#[inline]
pub fn trimmed_ms(samples: &[f32; 16]) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        // SAFETY: compile-time NEON. Four unaligned loads, each exactly one
        // initialized 4-float row of the borrowed array. No pointer escapes.
        unsafe {
            let [a, b, c, d] = [0, 4, 8, 12].map(|i| vld1q_f32(samples.as_ptr().add(i)));
            let sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
            let lo = vminvq_f32(vminq_f32(vminq_f32(a, b), vminq_f32(c, d)));
            let hi = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
            (sum - hi - lo) / 14.
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is enabled. Each unaligned load covers a complete row
        // inside the array, with no padding or reads beyond the final sample.
        unsafe {
            let [a, b, c, d] = [0, 4, 8, 12].map(|i| _mm_loadu_ps(samples.as_ptr().add(i)));
            let sum = _mm_add_ps(_mm_add_ps(a, b), _mm_add_ps(c, d));
            let lo = _mm_min_ps(_mm_min_ps(a, b), _mm_min_ps(c, d));
            let hi = _mm_max_ps(_mm_max_ps(a, b), _mm_max_ps(c, d));
            let lanes = |v| {
                let mut row = [0.; 4];
                _mm_storeu_ps(row.as_mut_ptr(), v);
                row.into_iter()
            };
            (lanes(sum).sum::<f32>()
                - lanes(hi).fold(0., f32::max)
                - lanes(lo).fold(f32::INFINITY, f32::min))
                / 14.
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    {
        trimmed_scalar(samples)
    }
}

pub fn trimmed_scalar(samples: &[f32; 16]) -> f32 {
    let lo = samples.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = samples.iter().copied().fold(0., f32::max);
    (samples.iter().sum::<f32>() - hi - lo) / 14.
}
