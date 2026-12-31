//! On-demand host counters. Only the sampling thread touches OS APIs. No
//! thread, process enumeration or driver calls just from enabling the feature.
#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
pub mod native;
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct ProcessStats {
    pub pid: u32,
    /// Resident memory, including shared mappings. Do not add this to GPU memory.
    pub resident_bytes: u64,
    /// 100% = one logical CPU. Unavailable until two samples of this process.
    pub cpu_percent: Option<f32>,
    /// Across all GPUs, only where the OS exposes per-process counters.
    pub gpu_percent: Option<f32>,
    pub gpu_bytes: Option<u64>,
    pub disk_read_bytes: u64,
    pub disk_written_bytes: u64,
}

/// Device-wide, not the game's load. Unified memory is not dedicated VRAM.
#[derive(Clone, Debug)]
pub struct GpuStats {
    pub model: Option<String>,
    pub vendor: Option<String>,
    pub usage_percent: Option<f32>,
    pub used_vram_bytes: Option<u64>,
    pub total_vram_bytes: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct HardwareStats {
    pub process: Option<ProcessStats>,
    /// Optional separate inference process. RSS can overlap the game's RSS.
    pub worker: Option<ProcessStats>,
    pub cpu_model: Option<String>,
    pub logical_cpus: usize,
    /// All processes, normalized to the whole machine.
    pub system_cpu_percent: Option<f32>,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub used_swap_bytes: u64,
    pub gpus: Vec<GpuStats>,
}

/// Keep one monitor per application. At most one pending sample; dropping
/// the monitor joins its worker. On the web only frame telemetry is available.
pub struct HardwareMonitor {
    pub enabled: bool,
    pub interval: Duration,
    pub latest: Option<HardwareStats>,
    #[cfg(not(target_arch = "wasm32"))]
    pub sampler: Option<native::Sampler>,
}

impl Default for HardwareMonitor {
    fn default() -> Self {
        Self {
            enabled: cfg!(not(target_arch = "wasm32")),
            interval: Duration::from_millis(500),
            latest: None,
            #[cfg(not(target_arch = "wasm32"))]
            sampler: None,
        }
    }
}

impl HardwareMonitor {
    /// Call from the frame loop. Returns the last completed reading, never
    /// waits for one. Pass `None` for inference running in the game process.
    pub fn poll(&mut self, worker_pid: Option<u32>) -> Option<&HardwareStats> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sampler) = &mut self.sampler
            && (!self.enabled || sampler.stopping)
        {
            self.latest = None;
            sampler.stop();
            if sampler.thread.as_ref().is_some_and(|t| !t.is_finished()) {
                return None;
            }
            self.sampler = None;
        }
        if !self.enabled {
            self.latest = None;
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.sampler.is_none() {
                self.sampler = native::Sampler::start().ok();
            }
            if let Some(sampler) = &mut self.sampler {
                match sampler.poll(self.interval, worker_pid) {
                    Ok(Some(reading)) => self.latest = Some(reading),
                    Ok(None) => {}
                    Err(_) => {
                        self.enabled = false;
                        self.latest = None;
                        self.sampler = None;
                    }
                }
            } else {
                self.enabled = false;
            }
        }
        if let Some(stats) = &mut self.latest {
            stats.worker = stats.worker.filter(|worker| Some(worker.pid) == worker_pid);
        }
        self.latest.as_ref()
    }
}
