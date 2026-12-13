//! Bounded, host-clocked telemetry. Recording a sample never sorts or allocates.
use std::time::Duration;

#[derive(Debug, Default, Copy, Clone)]
pub struct Summary {
    pub samples: usize,
    pub fps: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// A ring of the last `N` samples. `N = 0` does not compile.
pub struct FrameTimes<const N: usize = 120> {
    pub ms: [f64; N],
    /// Slot of the next sample, below `N`.
    pub next: usize,
    /// Valid samples, at most `N`.
    pub count: usize,
}
impl<const N: usize> Default for FrameTimes<N> {
    fn default() -> Self {
        const { assert!(N > 0, "FrameTimes needs at least one slot") };
        Self {
            ms: [0.; N],
            next: 0,
            count: 0,
        }
    }
}
impl<const N: usize> FrameTimes<N> {
    /// Record wall time, not the simulation timestep. Ignore zero-length intervals.
    pub fn record(&mut self, elapsed: Duration) {
        const { assert!(N > 0, "FrameTimes needs at least one slot") };
        if elapsed.is_zero() {
            return;
        }
        self.ms[self.next] = elapsed.as_secs_f64() * 1000.;
        self.next = (self.next + 1) % N;
        self.count = (self.count + 1).min(N);
    }
    /// Milliseconds from oldest to newest, for graphing.
    pub fn history(&self) -> impl Iterator<Item = f64> + '_ {
        self.ms[self.next..self.count]
            .iter()
            .chain(&self.ms[..self.next])
            .copied()
    }
    /// FPS is frames divided by elapsed seconds. p95 uses nearest rank.
    pub fn summary(&self) -> Summary {
        let n = self.count;
        if n == 0 {
            return Summary::default();
        }
        let mut copy = self.ms;
        let window = &mut copy[..n];
        let mean_ms = window.iter().sum::<f64>() / n as f64;
        let max_ms = window.iter().copied().fold(0., f64::max);
        let (_, &mut p95_ms, _) = window.select_nth_unstable_by(n - 1 - n / 20, f64::total_cmp);
        Summary {
            samples: n,
            mean_ms,
            fps: 1000. / mean_ms,
            p95_ms,
            max_ms,
        }
    }
}
