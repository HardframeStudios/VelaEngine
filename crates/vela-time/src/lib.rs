//! Host-driven simulation time. Only `Clock` reads a wall clock; the scheduler,
//! replay and pacing functions consume explicit durations or instants.
use std::time::Duration;

/// The monotonic clock of the engine: [`std::time::Instant`], or `Performance.now()` in a
/// browser, where the one of `std` compiles and panics on the first call.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub use std::time::Instant;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use web_time::Instant;

/// Three.js-style wall-clock timer (`THREE.Clock`) returning frame delta and elapsed seconds.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub auto_start: bool,
    pub running: bool,
    pub start_time: Option<Instant>,
    pub last_time: Option<Instant>,
    /// Seconds from the start to `last_time`. An `f32` moves in steps of 4 ms after 9 hours and
    /// of 16 ms after 37: for a program that runs for days take the exact time since `start_time`.
    pub elapsed: f32,
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock {
    pub fn new() -> Self {
        Self::with_auto_start(true)
    }

    pub fn with_auto_start(auto_start: bool) -> Self {
        Self {
            auto_start,
            running: false,
            start_time: None,
            last_time: None,
            elapsed: 0.0,
        }
    }

    pub fn start(&mut self) {
        let now = Instant::now();
        self.start_time = Some(now);
        self.last_time = Some(now);
        self.elapsed = 0.0;
        self.running = true;
    }

    pub fn stop(&mut self) {
        let _ = self.get_elapsed_time();
        self.running = false;
        self.auto_start = false;
    }

    /// Seconds since the previous call to [`Clock::get_delta`], [`Clock::get_elapsed_time`] or
    /// [`Clock::start`].
    pub fn get_delta(&mut self) -> f32 {
        if self.auto_start && !self.running {
            self.start();
            return 0.0;
        }
        if !self.running {
            return 0.0;
        }
        let now = Instant::now();
        let dt = self.last_time.map_or(0.0, |prev| {
            now.saturating_duration_since(prev).as_secs_f32()
        });
        self.last_time = Some(now);
        if let Some(start) = self.start_time {
            self.elapsed = now.saturating_duration_since(start).as_secs_f32();
        }
        dt
    }

    /// Seconds since [`Clock::start`], as exact as [`Clock::elapsed`]. The next delta counts from here.
    pub fn get_elapsed_time(&mut self) -> f32 {
        let _ = self.get_delta();
        self.elapsed
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Time {
    pub delta: Duration,
    pub elapsed: Duration,
    pub frame: u64,
    pub tick: u64,
    pub alpha: f32,
}
impl Time {
    /// The fixed interval inside FixedUpdate; accepted frame delta elsewhere.
    pub fn delta(&self) -> Duration {
        self.delta
    }
    pub fn delta_seconds(&self) -> f32 {
        self.delta.as_secs_f32()
    }
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
    pub fn frame(&self) -> u64 {
        self.frame
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
    /// Fraction left over for interpolating the last two fixed states in Update.
    pub fn alpha(&self) -> f32 {
        self.alpha
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FixedStep {
    pub fixed: Duration,
    pub max_delta: Duration,
    pub max_steps: u32,
}
impl Default for FixedStep {
    fn default() -> Self {
        Self::new(
            Duration::from_secs_f64(1. / 60.),
            Duration::from_millis(250),
            8,
        )
    }
}
impl FixedStep {
    /// A zero tick interval or zero `max_steps` disables fixed updates.
    pub fn new(fixed: Duration, max_delta: Duration, max_steps: u32) -> Self {
        Self {
            fixed,
            max_delta,
            max_steps,
        }
    }
    pub fn fixed(&self) -> Duration {
        self.fixed
    }
}

/// Tick zero is the initial state. Only *executed* fixed updates advance the tick.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimulationTick(pub u64);

impl Time {
    pub fn simulation_tick(&self) -> SimulationTick {
        SimulationTick(self.tick)
    }
}

/// Render-only fraction between the previous and current fixed state.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Interpolation(pub f32);
impl Interpolation {
    pub fn lerp(self, previous: f32, current: f32) -> f32 {
        previous * (1. - self.0) + current * self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepPlan {
    pub delta: Duration,
    pub clamped: Duration,
    pub steps: u32,
    pub skipped: u128,
    pub interpolation: Interpolation,
}

pub fn duration(nanos: u128) -> Duration {
    let n = nanos.min(Duration::MAX.as_nanos());
    Duration::new((n / 1_000_000_000) as u64, (n % 1_000_000_000) as u32)
}

impl FixedStep {
    /// Consume whole ticks in constant time, dropping excess catch-up work.
    /// Keep `remainder` with the simulation state, not with the wall clock.
    #[inline]
    pub fn advance(self, remainder: &mut Duration, delta: Duration) -> StepPlan {
        let accepted = delta.min(self.max_delta);
        self.plan(remainder, accepted, delta - accepted)
    }

    /// Clamp wall time before scaling it. `clamped` measures discarded wall
    /// time; `delta` and the remainder are always in simulation time.
    #[cfg(feature = "scale")]
    #[inline]
    pub fn advance_scaled(
        self,
        remainder: &mut Duration,
        delta: Duration,
        scale: &mut TimeScale,
    ) -> StepPlan {
        let accepted = delta.min(self.max_delta);
        self.plan(remainder, scale.apply(accepted), delta - accepted)
    }

    #[inline]
    pub fn plan(self, remainder: &mut Duration, delta: Duration, clamped: Duration) -> StepPlan {
        let nanos = remainder.as_nanos() + delta.as_nanos();
        let interval = self.fixed.as_nanos();
        let due = nanos.checked_div(interval).unwrap_or(0);
        let steps = due.min(u128::from(self.max_steps)) as u32;
        let rest = nanos.checked_rem(interval).unwrap_or(0);
        *remainder = duration(rest);
        let alpha = if rest == 0 {
            0.
        } else {
            ((rest as f64 / interval as f64) as f32).min(1.0f32.next_down())
        };
        StepPlan {
            delta,
            clamped,
            steps,
            skipped: due - u128::from(steps),
            interpolation: Interpolation(alpha),
        }
    }
}

/// Unsigned Q16.16 speed. Carry fractional nanoseconds across frames, even
/// through a pause, so splitting a frame doesn't change the scaled duration.
#[cfg(feature = "scale")]
#[derive(Clone, Copy, Debug)]
pub struct TimeScale {
    pub speed: u32,
    pub fraction: u16,
}
#[cfg(feature = "scale")]
impl Default for TimeScale {
    fn default() -> Self {
        Self {
            speed: Self::NORMAL,
            fraction: 0,
        }
    }
}
#[cfg(feature = "scale")]
impl TimeScale {
    pub const NORMAL: u32 = 1 << 16;
    pub const PAUSED: u32 = 0;
    pub fn apply(&mut self, delta: Duration) -> Duration {
        if self.speed == Self::NORMAL {
            return delta;
        }
        // Duration::MAX is < 2^94 ns; the product fits in 126 bits.
        let scaled = delta.as_nanos() * u128::from(self.speed) + u128::from(self.fraction);
        self.fraction = scaled as u16;
        duration(scaled >> 16)
    }
}

/// Input log in tick order. Multiple inputs for one tick retain insertion order.
/// Replay from the same initial state and feed `at(time.simulation_tick())`
/// to the fixed system; rendering frequency never enters the log.
#[cfg(feature = "replay")]
#[derive(Clone, Debug)]
pub struct Replay<T> {
    pub events: Vec<(SimulationTick, T)>,
}
#[cfg(feature = "replay")]
impl<T> Replay<T> {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            events: Vec::with_capacity(count),
        }
    }
    pub fn record(&mut self, tick: SimulationTick, input: T) -> Result<(), T> {
        if self.events.last().is_some_and(|(last, _)| *last > tick) {
            return Err(input);
        }
        self.events.push((tick, input));
        Ok(())
    }
    pub fn at(&self, tick: SimulationTick) -> impl Iterator<Item = &T> {
        let start = self.events.partition_point(|(t, _)| *t < tick);
        self.events[start..]
            .iter()
            .take_while(move |(t, _)| *t == tick)
            .map(|(_, input)| input)
    }
}

/// Visibility policy shared with display event loops. A hidden window waits
/// for a redraw instead of spinning on an unavailable surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramePacing {
    pub hidden: bool,
}
impl FramePacing {
    pub const fn free_running(self, vsync: bool) -> bool {
        !vsync && !self.hidden
    }

    /// First deadline strictly after `now`, anchored to `last` to avoid drift.
    /// Skip missed periods without a catch-up loop. Zero disables the cap.
    #[cfg(feature = "pacing")]
    pub fn deadline(last: Instant, now: Instant, period: Duration) -> Option<Instant> {
        let elapsed = now.saturating_duration_since(last);
        let rest = elapsed.as_nanos().checked_rem(period.as_nanos())?;
        now.max(last).checked_add(period - duration(rest))
    }
}
