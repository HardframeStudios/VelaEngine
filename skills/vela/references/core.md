# Core: stores, workers, SIMD & time

Paths: `vela::store`, `vela::workers`, `vela::simd`, `vela::diagnostics`, `vela::time` (`vela-time`), `vela::runtime::{App, Stage, FrameStats}`. `diagnostics` is default-on (needed for `FrameTimes`, `PassTimer`, `buffer_stats`); `devtools` is default-on (`app.profile`, `Span`, `Inspector`); `time`/`replay` are opt-in.

## Stores & change tracking
- Scene components are sparse-set `Column<T>` rows (`sparse` slot→row or `VACANT`, dense `ids`/`values`). Fast reads: `scene.components.get::<T>()`, `scene.iter::<T>()`, `scene.animate::<T>(|id, transform, value| ...)` (one lookup; marks transforms dirty and bumps the column epoch). Direct column mutation must preserve `sparse[ids[i].slot] == i` and equal lengths.
- `scene.get_mut::<T>(id)` and replacing an existing component via `insert` log one row (`touch_row`); adding a new component, `remove`/`compact`/`iter_mut`/`animate` are bulk edits (`last_all_epoch`). `transform_mut` only marks graph dirty. Change log slots are dense row indices, not `Object`s; call `scene.update_world()` before reading matrices/extracting.
```rust
let Some(meshes) = scene.components.get::<Mesh>() else { return Vec::new() };
let changed = meshes.changed_since(last_epoch); // save `epoch` before edits; may repeat rows
let rows: Vec<u32> = match changed {
    Some((a, b)) => a.iter().chain(b).copied().collect(), // per-row edits after epoch
    None => (0..meshes.ids.len() as u32).collect(),       // full resync
};
last_epoch = meshes.epoch; // always advance, even on None
```
- `Column::changed_since(epoch) -> Option<(&[u32], &[u32])>` returns `Some((&[], &[]))` when `epoch` equals the current epoch (even if the ring was never allocated); otherwise row edits oldest-first in up to two ring slices. `None` when `epoch` lags more than `RING_CAP` (8192), a new row/remove/compact/bulk edit happened since, or the ring is unallocated while `epoch` lags. Manual writers call `touch_row(row)` / `touch(ALL_ROWS)` / `bump_epoch()`. `Graph::moved_since(epoch) -> Option<[&[u32]; 4]>` covers the last ≤4 syncs (`None` beyond); `scene.components.epoch()` sums column epochs for a coarse cache key. `scene.update_world()` compacts disordered columns via `Column::sort_by_slot`.

## Workers
- Persistent global pool in `vela::workers`; caller executes worker 0 and claim loop, helpers claim IDs dynamically, and nested/re-entrant/worker calls run inline (no deadlock). Bodies are `Fn + Sync`: use atomics, a mutex, or disjoint outputs, not captured `&mut`.
```rust
use vela::workers::{self, parallel_workers, parallel_for, parallel_map, parallel_concat};
let squares = parallel_map(1000, workers::cpu_count(), |i| i * i); // order preserved
let out = std::sync::Mutex::new(vec![0; n]);
parallel_for(n, workers::cpu_count(), |i| { out.lock().unwrap_or_else(|e| e.into_inner())[i] = f(i); });
parallel_workers(4, |wid| { /* one call per wid in 0..min(4, cpu_count) */ });
let joined = parallel_concat(&parts, workers::cpu_count()); // ordered copy; pages touched by workers
```
- `parallel_workers(workers, |wid|)` runs `body(wid)` once for each ID in `0..min(workers, cpu_count())`; `parallel_for(count, max_workers, |i|)` work-steals indices; `parallel_map` preserves index order; `parallel_fill(&mut [MaybeUninit<T>], &[&[T]], max_workers)` and `parallel_concat`/`parallel_concat_arc` assemble ordered slices (serial below `CONCAT_SERIAL` = 1<<18 elements). `cpu_count()` is cached (`>= 1`). Panics resume on the caller after scoped helpers stop; helpers never retain borrows.
- Use `workers::admit()` before waking the pool for sub-millisecond/small jobs; dispatch records `note_helpers(helped)` and backs off up to `MAX_BACKOFF = 256`. Avoid tiny parallel jobs; threshold examples: extraction ≥4096 objects, culling ≥`PARALLEL_CULL_BOXES` (32768), parallel table rebuilds. `global_pool()` exposes `try_submit` with `async-asset`. References: `tests/threads/pool.rs`, `examples/swarm/colony.rs`, `examples/audio/view.rs`.

## SIMD primitives
- `vela::simd`: `level() -> Level` picks the widest runtime ISA (`Avx2` 8 lanes, `Sse2`/`Neon`/`Wasm128` 4, `Scalar`); `Level::{ALL, available, name}`, `avx2()`. Validate finite inputs and compare optimized culling against scalar references. `cull_boxes`, `cull_boxes_slabs` split across workers from `PARALLEL_CULL_BOXES` (32768) in chunks of `CULL_BOXES_PER_WORKER` (8192).
```rust
use vela::simd::{self, Boxes};
// Six inward planes from clip: [w+x, w-x, w+y, w-y, z, w-z] (see RenderList::extract_filtered)
let boxes = Boxes { cx, cy, cz, hx, hy, hz }; // six parallel &[f32] streams
let mut bits = Vec::with_capacity(cx.len().div_ceil(64));
let count = simd::cull_boxes(&planes, boxes, &mut bits); // bit i = box i passes
simd::for_each_bit(&bits, |row| { /* ascending survivors */ });
```
- `Boxes`/`BoxesMut` are six SoA streams (`len()` = shortest); `Slabs4` holds up to four slabs sharing a basis (`rows`/`abs`: `[Vec3; 3]`, `min`/`max`: `[[f32; 4]; 3]`, `active: u8`). APIs: `cull_boxes(planes, boxes, &mut Vec<u64>) -> usize`, `cull_spheres(normalized_planes, (cx,cy,cz,r), bits)` (tuple by value of four `&[f32]` streams; six normalized inward planes), `cull_boxes_slabs(&Slabs4, boxes, &mut [Vec<u64>; 4])`, `transform_boxes(&Affine3A, src, dst: BoxesMut)`. Fixed-ISA test/bench entry points `*_with(level, ...)` return `None`/`false` if unsupported; scalar references `box_in_planes`, `box_inside_planes`, `box_in_slabs`, `sphere_in_planes`, `transform_box`, `view::in_frustum`.
- Math/pack (re-exported under `vela::simd::*`; modules `simd::{math, pack, dispatch, lanes}`): `BoundingSphere::new`, `compute_sphere_epos14(&[[f32; 3]])`, `merge_spheres` (conservative outward), `NormalCone::{UNCULLABLE, pack_snorm8x4, is_backface_perspective, is_backface_ortho}`, `compute_normal_cone(tris, vertex_normals)`; `lod_splits_perspective(sphere, eye, scaled_error, z_near)` (division/sqrt-free LOD cut); `transform_planes_to_local`/`transform_slabs_to_local` (transpose-only, no inverse); `oct_encode_snorm16x2`/`oct_decode_snorm16x2`; `f32_to_f16_ceil`/`f32_to_f16_ceil_x4` (upward-rounded); `rcp_nr_f32`/`rcp_nr_x4`; `fill_all_visible`. `simd::lanes::Lanes` is the unsafe generic register trait for new kernels. Tests: `tests/cpu/contracts.rs`, `examples/garden_sim/bench.rs`.

## Diagnostics, profiling & time
- `vela::diagnostics::FrameTimes<const N = 120>` is a bounded ring of wall-frame samples: `record(elapsed: Duration)` ignores zero, `summary() -> Summary { samples, fps, mean_ms, p95_ms, max_ms }` (p95 nearest rank), `history()` oldest→newest. Record wall time, never fixed `Time::delta`; keep one per HUD/DevTools metric. Examples: `examples/studio.rs`, `examples/optics/main.rs`.
- `app.step(dt)` returns `FrameStats { fixed_steps, clamped, skipped_ticks, transforms }`. With `devtools`, `app.profile: Option<Vec<Span>>`: set `Some(Vec::with_capacity(32))` before `step` to collect per-system `Span { stage, system, priority, source, ms }` (`track_caller` source); `Inspector::update` does this and fills `Frame.sample.{step_ms, capture_ms, wall_ms, fixed_steps, clamped_ms, skipped_ticks, transforms}` plus `systems`. Fill `extract_ms` and `render_ms` yourself if measured. `devtools::gpu_metrics(&mut frame, &renderer, Some(color_ms))` adds buffer stats; see [devtools.md](devtools.md).
- Custom GPU pass timing: `gpu::PassTimer::new(&device, &queue) -> Option<PassTimer>` (requires `diagnostics` + timestamp-query support); pass `.writes()` to a render pass, `.compute_writes()`/`.compute_span()` to compute, call `.resolve(&mut encoder)` on the same encoder before submit, then poll `.take_ms()` / `.take_breakdown_ms()`; non-blocking, skips while a readback is pending. Pipeline GPU timing lives in `pipe.extractor.telemetry.timings` ([lighting.md](lighting.md)).
- `vela::three::Clock` measures wall time (`new()` auto-starts; first `get_delta()` starts and returns 0.0; `stop()` disables auto-start; seconds).
- `vela::runtime::Time` carries `delta`, `elapsed`, `frame`, `tick`, `alpha` (accessors + `simulation_tick()`). `vela::time::FixedStep` (also `vela::runtime::Schedule`) (`new`, `fixed`, `advance`, `plan`, `advance_scaled` with `time`) produces `StepPlan { delta, clamped, steps, skipped, interpolation }` with zero allocations. `SimulationTick(u64)` is tick 0 initially and advances only on executed fixed updates; `Interpolation(pub f32).lerp(previous, current)`. `duration(nanos)` saturates to `Duration`.
- `FramePacing { hidden }`: `free_running(vsync)`; `deadline(last, now, period)` (feature `time`) returns the first deadline strictly after `now` anchored to `last`, skipping missed periods; zero `period` → `None`. `TimeScale` (feature `time`) is Q16.16 unsigned speed, `NORMAL = 1<<16`, `PAUSED = 0`; `apply(delta)` carries fractional nanoseconds across frames. `Replay<T>` (feature `replay`): `record(SimulationTick, input)` rejects decreasing ticks, `at(tick)` yields that tick's inputs in insertion order; reuse same initial state/seed/fixed Δt. Schedule order and fixed-tick recipes → [app.md](app.md).
