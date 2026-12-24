# Data Layout, Workers, SIMD, Profiling & Time

Base: `store`, `workers`, `simd`, `time::{FixedStep, FramePacing}`; `diagnostics` (`FrameTimes`, `Summary`); `time` (`TimeScale`); `devtools` (`app.profile`); `software+(csm|hdr)` (`simd_volumetric`).

```rust
use vela::{diagnostics::FrameTimes, simd, store::Column, workers};

let mut times = FrameTimes::<120>::default(); // record(wall_dt) ignores Duration::ZERO
times.record(wall_dt);
let s = times.summary(); // Summary { samples, fps, mean_ms, p95_ms, max_ms }

let n = workers::cpu_count();
workers::parallel_for(count, n, |i| { /* avoid Mutex here; write disjoint outputs via parallel_fill/map */ });
let mapped: Vec<f32> = workers::parallel_map(count, n, |i| i as f32);
workers::parallel_fill_with(&mut out, n, |i| compute(i)); // indexed in-place generation (zero alloc)
// workers::parallel_fill(&mut uninit_out, &slices, n);   // lock-free slice concatenation; also parallel_workers, parallel_concat[_arc]
```

- **`Column<T>` (`store`):** Sparse-set storage (`insert`/`get`/`get_mut`/`remove`/`index`/`sort_by_slot`/`changed_since(epoch)`/`rows_since(epoch)`). Key by `Object`, not dense row. A spawn or despawn moves at most two rows and is logged: `changed_since` lists value edits only (`None` once a row moved), `rows_since` also lists added, removed and moved rows, so a mirror of the column can follow it (a listed row may hold another object or lie past the end). From `SORTED_ROWS` (1024) up, at most 1/64 of the rows (`displaced`, ≤ `DISPLACED_MAX`) may stay out of slot order between frames: never binary-search `ids`. After editing `ids`/`values` directly, fix `sparse` and set `disordered`.
- **`simd`:** Runtime AVX2/SSE2/NEON/scalar (`simd::level()`, `simd::avx2()`): `BoundingSphere::new(c, r)`, `compute_sphere_epos14(&pts)`, `Boxes`/`BoxesMut`/`Slabs4` → `cull_boxes`, `cull_spheres`, `cull_boxes_slabs`, `transform_boxes`, `for_each_bit(&bits, |i| ...)`.
- **`TimeScale` (`time`):** `{ pub speed: u32, pub fraction: u16 }` (`NORMAL = 1 << 16`, `PAUSED = 0`, half = `1 << 15`), `scale.apply(dt) -> Duration`: `scaled = (dt_ns * speed + frac) >> 16`.
- **`app.profile` (`devtools`):** `app.profile = Some(Vec::with_capacity(32))` collects `Span { stage, system, priority, source, ms }` per `app.step`.
- **Hot-loop hygiene:** Preallocate `Vec::with_capacity`; use `slice.as_chunks::<N>()` for const chunk sizes (satisfies `clippy::chunks_exact_to_as_chunks`).
