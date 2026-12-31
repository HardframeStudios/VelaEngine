//! Native-only worker. A request is queued only while there is a consumer.
use super::{GpuStats, HardwareStats, ProcessStats};
use std::{
    io,
    sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel},
    thread,
    time::{Duration, Instant},
};
use sysinfo::{
    Gpus, MINIMUM_CPU_UPDATE_INTERVAL, Pid, ProcessRefreshKind, ProcessesToUpdate, System,
};

pub struct Sampler {
    pub requests: SyncSender<Option<u32>>,
    pub replies: Receiver<HardwareStats>,
    pub pending: bool,
    pub last_request: Option<Instant>,
}

impl Sampler {
    pub fn start() -> io::Result<Self> {
        let (requests, incoming) = sync_channel(1);
        let (results, replies) = sync_channel(1);
        thread::Builder::new()
            .name("vela hardware".into())
            .spawn(move || {
                let mut gpus = Gpus::new().ok();
                let Ok(mut system) = System::new() else {
                    return;
                };
                let mut previous = None;
                let mut previous_worker = None;
                while let Ok(worker) = incoming.recv() {
                    // Don't retain old processes or reuse a previous PID's CPU baseline.
                    if previous_worker.is_some() && previous_worker != worker {
                        let Ok(fresh) = System::new() else { break };
                        system = fresh;
                        previous = None;
                    }
                    let ready = previous
                        .is_some_and(|at: Instant| at.elapsed() >= MINIMUM_CPU_UPDATE_INTERVAL);
                    previous = Some(Instant::now());
                    previous_worker = worker;
                    let stats = sample(&mut system, gpus.as_mut(), worker, ready);
                    if results.send(stats).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            requests,
            replies,
            pending: false,
            last_request: None,
        })
    }

    pub fn poll(
        &mut self,
        interval: Duration,
        worker: Option<u32>,
    ) -> Result<Option<HardwareStats>, TryRecvError> {
        let mut reading = None;
        if self.pending {
            match self.replies.try_recv() {
                Ok(stats) => {
                    reading = Some(stats);
                    self.pending = false;
                }
                Err(TryRecvError::Empty) => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        if self
            .last_request
            .is_none_or(|at| at.elapsed() >= interval.max(MINIMUM_CPU_UPDATE_INTERVAL))
        {
            self.requests
                .try_send(worker)
                .map_err(|_| TryRecvError::Disconnected)?;
            self.last_request = Some(Instant::now());
            self.pending = true;
        }
        Ok(reading)
    }
}

/// Refresh only the game's PID and its optional helper, not the process tree.
pub fn sample(
    system: &mut System,
    devices: Option<&mut Gpus>,
    worker: Option<u32>,
    ready: bool,
) -> HardwareStats {
    let game = Pid::from_u32(std::process::id());
    let worker = worker.map(Pid::from_u32).filter(|pid| *pid != game);
    let pids = [game, worker.unwrap_or(game)];
    let tracked = &pids[..1 + usize::from(worker.is_some())];
    let known = pids.map(|pid| ready && system.process(pid).is_some());
    system.refresh_memory();
    system.refresh_cpu_usage();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(tracked),
        true,
        ProcessRefreshKind::nothing()
            .without_tasks()
            .with_cpu()
            .with_memory()
            .with_disk_usage()
            .with_gpu_usage()
            .with_gpu_memory(),
    );
    let process = |pid: Pid, known: bool| {
        let p = system.process(pid)?;
        let io = p.disk_usage();
        Some(ProcessStats {
            pid: pid.as_u32(),
            resident_bytes: p.memory(),
            cpu_percent: known.then(|| p.cpu_usage()),
            gpu_percent: p.gpu_usage(),
            gpu_bytes: p.gpu_memory(),
            disk_read_bytes: io.total_read_bytes,
            disk_written_bytes: io.total_written_bytes,
        })
    };
    let gpus = devices
        .map(|devices| {
            devices.refresh(true);
            devices
                .iter()
                .map(|gpu| GpuStats {
                    model: gpu.model().map(str::to_owned),
                    vendor: gpu.vendor().map(str::to_owned),
                    usage_percent: gpu.usage(),
                    used_vram_bytes: gpu.used_memory(),
                    total_vram_bytes: gpu.total_memory(),
                })
                .collect()
        })
        .unwrap_or_default();
    HardwareStats {
        process: process(game, known[0]),
        worker: worker.and_then(|pid| process(pid, known[1])),
        cpu_model: system.cpus().first().map(|cpu| cpu.brand().to_owned()),
        logical_cpus: system.cpus().len(),
        system_cpu_percent: (ready && !system.cpus().is_empty()).then(|| system.global_cpu_usage()),
        total_ram_bytes: system.total_memory(),
        available_ram_bytes: system.available_memory(),
        used_swap_bytes: system.used_swap(),
        gpus,
    }
}
