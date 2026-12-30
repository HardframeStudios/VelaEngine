# Data Layout, Workers, SIMD, Profiling & Time

Base: `store`, `workers`, `simd`, `time::{FixedStep, FramePacing}`; `diagnostics` (`FrameTimes`, `Summary`); `time` (`TimeScale`); `devtools` (`app.profile`); `software+(csm|hdr)` (`simd_volumetric`).

```rust
use vela::{diagnostics::FrameTimes, simd, store::Column, workers};

let mut times = FrameTimes::<120>::default(); // record(wall_dt) ignores Duration::ZERO
times.record(wall_dt);
let s = times.summary(); // Summary { samples, fps, mean_ms, p95_ms, max_ms }

let n = workers::cpu_count();
workers::parallel_for(count, n, |i| { /* avoid Mutex; write disjoint outputs via parallel_fill/map */ });
let mapped: Vec<f32> = workers::parallel_map(count, n, |i| i as f32);
workers::parallel_fill_with(&mut out, n, |i| compute(i)); // indexed in-place generation (zero alloc)
// workers::parallel_fill(&mut uninit_out, &slices, n);   // lock-free slice concatenation; also parallel_workers, parallel_concat[_arc]
```

- **`workers`:** Several threads may call at once: each has its own job, helpers take the newest first, and no caller waits for a helper that has not started. A call inside of a job runs inline. Beside a long job on every core a frame gets few helpers or none until a part of it ends.
- **`Column<T>` (`store`):** Sparse-set storage (`insert`/`get`/`get_mut`/`remove`/`index`/`sort_by_slot`/`changed_since(epoch)`/`rows_since(epoch)`). Key by `Object`, not dense row: a spawn or despawn moves at most two rows and logs it (`changed_since` lists value edits only and returns `None` once a row moved; `rows_since` also lists added, removed, and moved rows so mirrors stay synced — a listed row may hold another object or lie past the end). Rows may be out of slot order between frames, so do not binary-search `ids`. After editing `ids`/`values` directly, fix `sparse` and set `disordered`.
- **`simd`:** Runtime dispatch (`simd::level() -> simd::Level`, `Level::available()`, `Level::name()`, `Level::ALL`): `BoundingSphere::new(c, r)`, `compute_sphere_epos14(&pts)`, `Boxes`/`BoxesMut`/`Slabs4` → `cull_boxes`, `cull_spheres`, `cull_boxes_slabs`, `transform_boxes`, `for_each_bit(&bits, |i| ...)`. Every dispatch level produces bit-identical results to the scalar reference; NaN centers fail every test.
- **`TimeScale` (`time`):** `{ pub speed: u32, pub fraction: u16 }` (`NORMAL = 1 << 16`, `PAUSED = 0`, half = `1 << 15`), `scale.apply(&mut self, dt: Duration) -> Duration`: `scaled = (dt_ns * speed + frac) >> 16` (mutates `fraction` to preserve sub-nanosecond remainders; short-circuits when `speed == NORMAL`).
- **`app.profile` (`devtools`):** `app.profile = Some(Vec::with_capacity(32))` collects `Span { stage, system, priority, source, ms }` per `app.step`.
- **Hot-loop hygiene:** Preallocate `Vec::with_capacity`; use `slice.as_chunks::<N>()` for const chunk sizes (satisfies `clippy::chunks_exact_to_as_chunks`).
