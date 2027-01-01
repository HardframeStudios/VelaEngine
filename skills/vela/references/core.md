# Data Layout, Workers, SIMD, Profiling & Time

Base: `store`, `workers`, `simd`, `time::{FixedStep, FramePacing}`; `diagnostics` (`FrameTimes`, `Summary`); `time` (`TimeScale`); `devtools` (`app.profile`); `software+(csm|hdr)` (`simd_volumetric`).

```rust
use vela::{diagnostics::FrameTimes, simd, store::Column, workers};

let mut times = FrameTimes::<120>::default(); // record(wall_dt) ignores Duration::ZERO
times.record(wall_dt);
let s = times.summary(); // Summary { samples, fps, mean_ms, p95_ms, max_ms }

// Keep one instance (or reuse inspector.diagnostics); record every frame.
use vela::diagnostics::{Diagnostics, FrameWork};
let mut stats = Diagnostics::default();
stats.record(wall_dt, FrameWork::default()); // optional cpu_ms, gpu_ms, npu, worker_pid
let view = stats.snapshot();
let game = view.hardware.and_then(|host| host.process); // RSS bytes, CPU/GPU %, I/O

let n = workers::cpu_count();
workers::parallel_for(count, n, |i| { /* avoid Mutex; write disjoint outputs via parallel_fill/map */ });
let mapped: Vec<f32> = workers::parallel_map(count, n, |i| i as f32);
workers::parallel_fill_with(&mut out, n, |i| compute(i)); // indexed in-place generation (zero alloc)
// workers::parallel_fill(&mut uninit_out, &slices, n);   // lock-free slice concatenation; also parallel_workers, parallel_concat[_arc]
```

- `Diagnostics`: supply unscaled wall deltas. Native hardware counters refresh asynchronously (`hardware.interval`, default 500 ms); set `hardware.enabled = false` to opt out. Startup and web have no readings. CPU percentages need two samples. Process 100% means one logical CPU; `system_cpu_percent` 100% means the whole machine.
- **Timings:** Supply measured scopes, e.g. `gpu_ms: timings.total_ms()` and, with `npu`, `npu: pipeline.neural.as_deref().and_then(vela::diagnostics::NpuStats::from_lighting)`. Model latency and completed updates are not NPU utilization. Unsupported readings stay `None`.

- `store::Column<T>`: key by `Object`, not row. `changed_since(epoch)` returns `None` once a row moves. `rows_since(epoch)` includes added, moved and removed rows; a reported index can point at a different object or be past the end. Do not binary-search unsorted `ids`. After direct edits repair `sparse` and mark `disordered`.
- `simd::level()` reports the active dispatch level. Use `compute_sphere_epos14(&pts)`, `cull_boxes`, `cull_spheres`, `cull_boxes_slabs`, `transform_boxes`, and `for_each_bit(&bits, |i| …)`. NaN centers fail culling tests.
- **`TimeScale` (`time`):** `{ pub speed: u32, pub fraction: u16 }` (`NORMAL = 1 << 16`, `PAUSED = 0`, half = `1 << 15`), `scale.apply(&mut self, dt: Duration) -> Duration`: `scaled = (dt_ns * speed + frac) >> 16` (mutates `fraction` to preserve sub-nanosecond remainders; short-circuits when `speed == NORMAL`).
- **`app.profile` (`devtools`):** `app.profile = Some(Vec::with_capacity(32))` collects `Span { stage, system, priority, source, ms }` per `app.step`.
- **Hot-loop hygiene:** Preallocate `Vec::with_capacity`; use `slice.as_chunks::<N>()` for const chunk sizes (satisfies `clippy::chunks_exact_to_as_chunks`).
