//! Publish counters at capture rate, not on every render. Only an explicitly
//! recorded frame history represents FPS; the debugger itself is throttled.
use super::{Frame, Inspector};
use crate::diagnostics::{ProcessStats, Snapshot};

impl Inspector {
    pub fn publish_frame(&mut self, mut frame: Frame, paused: bool) -> u64 {
        let diagnostics = &mut self.diagnostics;
        diagnostics.hardware.poll(diagnostics.work.worker_pid);
        diagnostics.snapshot().write_metrics(&mut frame);
        self.recorder.publish(frame, paused)
    }
}

impl Snapshot<'_> {
    pub fn write_metrics(&self, frame: &mut Frame) {
        if self.frames.samples > 0 {
            frame
                .metric("Frame FPS", self.frames.fps)
                .metric("Frame mean ms", self.frames.mean_ms)
                .metric("Frame p95 ms", self.frames.p95_ms)
                .metric("Frame max ms", self.frames.max_ms)
                .metric("CPU work ms", self.work.cpu_ms)
                .metric("GPU work ms", self.work.gpu_ms);
        }
        if let Some(npu) = self.work.npu {
            frame
                .metric("NPU inference ms", npu.last_inference_ms)
                .metric("NPU updates", npu.updates);
        }
        let Some(host) = self.hardware else { return };
        if let Some(game) = host.process {
            process_metrics(frame, "Game", game);
        }
        if let Some(worker) = host.worker {
            process_metrics(frame, "Worker", worker);
        }
        frame
            .metric("CPU model", host.cpu_model.as_deref())
            .metric("Logical CPUs", host.logical_cpus)
            .metric("System CPU %", host.system_cpu_percent)
            .metric("System RAM bytes", host.total_ram_bytes)
            .metric("Available RAM bytes", host.available_ram_bytes)
            .metric("Used swap bytes", host.used_swap_bytes);
        for (i, gpu) in host.gpus.iter().enumerate() {
            frame
                .metric(format!("GPU {i} model"), gpu.model.as_deref())
                .metric(format!("GPU {i} system %"), gpu.usage_percent)
                .metric(format!("GPU {i} used VRAM bytes"), gpu.used_vram_bytes)
                .metric(format!("GPU {i} total VRAM bytes"), gpu.total_vram_bytes);
        }
    }
}

pub fn process_metrics(frame: &mut Frame, name: &str, stats: ProcessStats) {
    frame
        .metric(format!("{name} PID"), stats.pid)
        .metric(format!("{name} RSS bytes"), stats.resident_bytes)
        .metric(format!("{name} CPU % (100 per core)"), stats.cpu_percent)
        .metric(format!("{name} GPU %"), stats.gpu_percent)
        .metric(format!("{name} GPU bytes"), stats.gpu_bytes)
        .metric(format!("{name} disk read bytes"), stats.disk_read_bytes)
        .metric(
            format!("{name} disk written bytes"),
            stats.disk_written_bytes,
        );
}
