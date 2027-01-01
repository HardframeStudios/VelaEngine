//! Bounded, host-clocked frame times and asynchronous hardware counters.
use std::time::Duration;
pub use vela_hardware::{GpuStats, HardwareMonitor, HardwareStats, ProcessStats};

#[derive(Debug, Default, Copy, Clone)]
pub struct Summary {
    pub samples: usize,
    pub fps: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// Observed model runs on an NPU provider, not device utilization. A driver
/// may also execute parts of a graph on the CPU.
#[derive(Clone, Copy, Debug)]
pub struct NpuStats {
    pub last_inference_ms: f64,
    pub updates: u64,
}

#[cfg(feature = "npu")]
impl NpuStats {
    pub fn from_lighting(pass: &crate::lighting::neural::Lighting) -> Option<Self> {
        let crate::lighting::NeuralStatus::Ready(device) = &pass.status else {
            return None;
        };
        (!pass.paused && pass.stats.using_onnx && device.kind == "NPU").then_some(Self {
            last_inference_ms: pass.stats.last_inference.as_secs_f64() * 1000.,
            updates: pass.stats.uploads,
        })
    }
}

/// Supply measurements from your renderer. CPU and GPU scopes can overlap;
/// neither is a substitute for the actual wall delta between frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameWork {
    pub cpu_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub npu: Option<NpuStats>,
    pub worker_pid: Option<u32>,
}

#[derive(Default)]
pub struct Diagnostics {
    pub frames: FrameTimes,
    pub work: FrameWork,
    pub hardware: HardwareMonitor,
}

pub struct Snapshot<'a> {
    pub frames: Summary,
    pub work: FrameWork,
    pub hardware: Option<&'a HardwareStats>,
}

impl Diagnostics {
    /// Call once per displayed frame, with unscaled wall time, not simulation dt.
    pub fn record(&mut self, wall: Duration, work: FrameWork) {
        self.frames.record(wall);
        self.work = work;
        self.hardware.poll(work.worker_pid);
    }

    /// Borrows the latest OS sample without copying device names or lists.
    pub fn snapshot(&self) -> Snapshot<'_> {
        Snapshot {
            frames: self.frames.summary(),
            work: self.work,
            hardware: self.hardware.latest.as_ref(),
        }
    }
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
