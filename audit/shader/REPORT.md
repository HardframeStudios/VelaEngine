---
title: "Vela audit shader/devtools/gpu-setup/examples/tests @2aecab7: 17 findings (1 high, 8 medium, 8 low)"
project: velaengine
report_type: audit
status: active
tags: [audit, poc, shader, tsl, glsl, devtools, gpu, tests, benchmark]
commit_sha: 2aecab7
---
# Vela audit: shader compiler, DevTools, GPU setup, examples, test quality @2aecab7

Audit only. PoCs are in `audit/shader/` on branch `agent/rev-shader` @ `6e1d145` (crate `vela-audit-shader`). Two fix sketches (TSL atomics, WGSL read-back) are in `5f71fd6`. To reproduce the state before them (SH-1, SH-6) run `git checkout 2aecab7 -- crates/vela-shader` first. `AUDIT_TS=1` is a print added to `gpu_timers.rs` on the branch.

Build: `RUSTC_WRAPPER=sccache cargo build --release -j 6 -p vela-audit-shader`. Device: `AUDIT_ADAPTER=nvidia` (default) or `llvmpipe`. RTX 4060 Ti 615.71.09, Mesa 26.0.8 llvmpipe. The GPU ran at 99-100 % from another process (Blender) during every timing here; CPU load average was 14-33.

| ID | Severity | Class | Where | Measured |
|---|---|---|---|---|
| SH-1 | high | side effect duplicated or dropped | `tsl_ctrl.rs:217-230`, `tsl_wgsl.rs:97-104,563` | TSL `atomic_add`: result used twice runs 2 times, unused runs 0 times |
| SH-2 | medium | value read later than written in source | `tsl_ctrl.rs:156,182,198`, `tsl_ops.rs:103` | swap of two storage words loses one; `Var::get` returns the new value |
| SH-3 | medium | exponential code size | `tsl_wgsl.rs:86-104` | `x = x*x + x` on a storage load: 9 steps = 256 KB WGSL, 0.87 s; 12 steps unfinished after 200 s |
| SH-4 | medium | wrong control flow (naga) | `glsl.rs:286` -> naga `front/glsl/parser/functions.rs:382-432` | `continue` in `do-while` skips the condition: [3,2] instead of [2,1]; can loop forever |
| SH-5 | medium | eager evaluation (naga) | same front end | right side of `&&` / `||` always runs: 209 of 298 fuzz programs wrong |
| SH-6 | medium | emitted text not checked | `ir_link.rs:294-302` | std140 storage blocks read wrong offsets; invalid WGSL returned as Ok |
| SH-7 | medium | copy drifted from the original | `material.rs:354-363,397-403` | `NodeMaterial::standard()` vs built-in shader: max 103/255, mean 23.9 for rough metal |
| SH-8 | medium | measurement counts something else | `gpu_timers.rs:135-160`, `vela-lighting/src/lib.rs:327`, `garden_sim/bench.rs:261-306` | terrain frame p50 5.94 ms, own GPU time 1.52 ms; M3 total above frame time in 541 of 891 rows |
| SH-9 | medium | test blind spots | `tests/*.rs` | 28 of 40 mutants survive; 21/21 of `tests/gpu.rs` pass with no adapter |
| SH-10 | low | contract field not checked | `ir_link.rs:306-354,448,487-499` | 8 wrong contracts accepted |
| SH-11 | low | index evaluated twice (naga) | same front end | `d[k++] += 3` increments k twice |
| SH-12 | low | TSL literal and depth limits | `tsl_wgsl.rs:147-205,479-492` | `-float(-1.5)`, `int(i32::MIN)`, NaN, inf, long sums rejected; 40 000-term chain aborts |
| SH-13 | low | preprocessor paths and lines | `glsl.rs:108-185` | once-header included twice, errors without file name |
| SH-14 | low | argument dropped silently | `ir_link.rs:244-258` | `textureLod` on a shadow sampler ignores the LOD |
| SH-15 | low | local denial of service, no auth | `vela-devtools/src/web.rs:15-16,100-110` | 20 silent connections/s: 0 of 5 requests served |
| SH-16 | low | label shows another quantity | `examples/terrain.rs:637` | "Tris 0/4500000, clusters 0/35157" while the terrain is drawn |
| SH-17 | low | colour space fallback | surface setup in every windowed example | non-sRGB target gets linear bytes: mean 55.1 vs 106.7 |

## Findings

### SH-1. A TSL atomic runs once per use of its result, not once per call · high · class: side effect duplicated or dropped
Where: `crates/vela-shader/src/tsl_ctrl.rs:217-230` (`atomic_op`, and `atomic_add/max/min` through it); emission `tsl_wgsl.rs:563-570`.
Mechanism: `atomic_op` interns an impure expression node and pushes no statement. Impure nodes are never hoisted, so the emitter prints `atomicAdd(...)` at each use. No use means no call.
PoC: `target/release/tsl_poc` without the fix sketch (cases T1, T2), same result on NVIDIA and llvmpipe.
Result: slot allocation `let s = c.atomic_add(0,1); d.store(0,s); d.store(1,s)`: counter 2 (expected 1), stored 0 and 1 (expected 0 and 0). Unused result: counter 0 (expected 1).
Fix: return `.to_var_named("rmw").get()` from `atomic_op` (in `5f71fd6`): counter 1 in both cases, `tests/shaders.rs` still 5/5.
Siblings: `textureStore` pushes `Stmt::Expr`, cleared. `atomic_store` pushes a statement, cleared. `tests/shaders.rs:733-739` already works around it with `.to_var_named()`, which is why the suite passes. No engine shader uses TSL atomics.

### SH-2. TSL loads and `Var::get` are evaluated where they are used, after later writes · medium · class: read later than written in source
Where: `tsl_ctrl.rs:156` `load`, `:182` `field_of`, `:198` `atomic_load`; `tsl_ops.rs:103` `Var::get`.
PoC: `tsl_poc`, cases T3 and T4.
Result: swap `a=load(0); b=load(1); store(0,b); store(1,a)` on [100,101] gives [101,101]. `old=v.get(); v.assign(9); store(0,old)` stores 9, expected 5.
Trigger: any read kept in a Rust variable across a write to the same place. `.to_var()` avoids it, but no doc comment says so. Three.js TSL has the same expression semantics, so this may be intended; then it needs documenting.
Fix: emit `let` at the call for loads and `get`, or document `.to_var()` on all four functions.

### SH-3. Shared subexpressions that depend on a load are printed in full at every use · medium · class: exponential code size
Where: `tsl_wgsl.rs:86-104` (hoisting needs a fully pure tree).
Mechanism: size(n) = 3·size(n-1) for `x = x*x + x`.
PoC: `tsl_poc`, case T5.
Result: n = 4, 6, 8, 9 gives 1.3 KB, 9.8 KB, 85.6 KB, 256 KB and 0.2, 3.8, 140, 869 ms. The first version of the PoC stopped responding at n = 12 (killed after 200 s). The same chain on a pure value: 20 steps, 1.0 KB.
Fix: hoist a shared impure-tree node to a `let` in the block of its first use. With SH-2 fixed by eager `let`s most cases disappear.

### SH-4. `continue` in a GLSL `do-while` skips the loop condition · medium · class: wrong control flow
Where: `crates/vela-shader/src/glsl.rs:286` calls naga 30.0.2, whose `do` branch puts the test at the end of the body and leaves `continuing` empty (`front/glsl/parser/functions.rs:382-432`).
PoC: `glsl_poc`, case F1, both adapters.
Result: `do { i++; if (i==2) continue; n++; } while (i<2)` gives i=3, n=2; expected i=2, n=1. If the skipped test is the only exit the loop does not end: fuzz batches with this construct ran into their 260 s limit on both adapters.
Siblings: `for` and `while` put the test first and passed the fuzzer. No engine or example shader contains `do`. Custom GLSL is the exposure (`Renderer::with_glsl`, `set_pre_tonemap`).
Fix: patch naga to emit the condition in `continuing`/`break_if`; until then reject `do` bodies containing `continue`.

### SH-5. `&&` and `||` always evaluate the right side · medium · class: eager evaluation
PoC: `glsl_poc` cases F2, F3, F4, A3; `glsl_fuzz q 300 1`.
Result: a function with a side effect on the right runs although the left side decides (hits 1, expected 0); `t && atomicAdd(...)` with t false changes memory (6, expected 5). Fuzz class q: 89 programs agree, 209 differ, 2 do not compile. The ternary operator is correct (A4).
Engine sites (all lines with a call or buffer read right of `&&`/`||`): `contact_shadows.glsl:33`, `dag_cull.glsl:445,529,558`, `light_grid.glsl:137`, `occlusion.glsl:117,120`, `reflections.glsl:60`, `volume_shadow.glsl:16,20`, `meter.glsl:31`. None has a side effect, so no wrong image follows. `light_grid.glsl:137` guards `cell_indices[start+child+1]` with `child+1 < size`; the generated WGSL reads it unconditionally, one past the range in an unchecked module, and discards the value. That contradicts the stated safety condition of `create_trusted_shader_module` ("every index is explicitly bounds-checked"). I saw no visible effect.
Fix: nested `if` at `light_grid.glsl:137`; naga patch for the general case.

### SH-6. The WGSL text is returned without being read back · medium · class: emitted text not checked
Where: `crates/vela-shader/src/ir_link.rs:294-302`. Validation and the size check run on the IR; the WGSL writer drops array strides and struct offsets.
PoC: `glsl_poc` without the fix sketch, cases Y1, Y5, Y6, U1; `glsl_fuzz esfa 200 1000`.
Result:
- `layout(std140) buffer { float a[4]; float b; }`: reads floats 0,1,2,3,4, expected 0,4,8,12,16. An array of `struct {float x;}` and a nested struct are wrong the same way. No error.
- `uniform { float a[4]; float b; }` with `size_bytes = 80` passes the contract, but its own WGSL fails `validate_wgsl`.
- Passing a vector component to an `inout` parameter compiles to WGSL that its parser rejects ("cannot take the address of a vector component"), so the failure moves to pipeline creation.
Fix sketch (`5f71fd6`, `verify_written_wgsl`): parse the text back and compare offsets and strides. Rejects Y1, Y6, U1 and 30 of 200 fuzz programs at compile time. Y5 is still missed, because naga's own IR has the wrong offset. Cost for a runtime compile of the Shader Lab GLSL material: median of 6 interleaved runs 1.80 -> 2.71 ms.
Siblings: all engine buffers compared field by field (see "Checked").

### SH-7. `NodeMaterial::standard()` no longer matches the built-in scene shader · medium · class: copy drifted
Where: doc claim `crates/vela-shader/src/material.rs:97`; stale ambient code `:354-363` and `:397-403`. The GLSL side moved to `env_brdf_approx`, an energy gain and `specular_sky_weight` (`src/shaders/lighting.glsl:20-72`, `scene.glsl:202`).
PoC: `target/release/node_parity` (sphere, sun, hemisphere light, 256²).
Result, max / mean difference of 255: metal 1 rough 1.0: 103 / 23.9; metal 1 rough 0.1: 99 / 21.1; metal 0 rough 0.1: 88 / 2.1; metal 0 rough 1.0: 5 / 0.5. llvmpipe gives the same numbers within 1.
Why tests miss it: the parity test (`tests/shaders.rs:677`) renders an unlit scene, where only the emissive term survives.
Fix: call the shared GLSL functions, or port them and add a lit metal sphere to the parity test.

### SH-8. Benchmark "GPU total" and "frame" are not the GPU time of the frame · medium · class: measurement counts something else
Where: `crates/vela-lighting/src/gpu_timers.rs:135-160` (sum of spans), `src/lib.rs:327` `total_ms`, `examples/garden_sim/bench.rs:261-306`, `examples/terrain_sim/bench.rs:179-215`.
**RTX.** The hypothesis "work drains after the pass end timestamp" is wrong. `target/release/timers`: a render pass span grows linearly with load (75, 150, 300, 600, 1200 loops: 0.169, 0.331, 0.653, 1.300, 2.593 ms). A gap of 2.2-3.5 ms appears only once the submission is longer than about 1.3 ms.
Raw timestamps of `terrain --headless --benchmark --single --whole` (`AUDIT_TS=1`, 60 frames): 51 stalls of up to about 2.4 ms, 38 between passes, 11 inside the pyramid span, 2 inside late occlusion. Nine frames had none: first to last timestamp 1.52 ms. Published frame p50 for the same run: 5.94 ms. This fits time slices of the other GPU process; I could not test on an idle GPU.
Four more runs of the same binary: "GPU p50" 1.49, 1.43, 1.75, 1.86 ms. The stall is charged to whichever span it lands in. That explains GTAO 0.12 -> 2.35 ms between 36adf3a and 852e9c8: the diff between them touches only `src/dag*.rs`.
**Apple M3.** 541 of 891 rows in all committed M3 files have total > frame time (worst 2.30×). wgpu's Metal backend samples at start of vertex and end of fragment stage (`wgpu-hal/src/metal/command.rs:1026-1033`), so spans of consecutive render passes can overlap and the sum counts the overlap twice. Read from source, not run on an M3.
Fix: report the union of the intervals; also store first-to-last, the largest gap, and the minimum; mark a row as contended when first-to-last exceeds the union by more than about 0.5 ms.
Checked maths: `FrameTimes` p95 is the exact nearest rank. The benches use `((n-1)*95)/100`, one rank lower for some n (n = 30: rank 28, nearest rank 29).

### SH-9. The suite passes without a GPU and misses most shader changes · medium · class: test blind spots
PoC 1: run the test binaries with no Vulkan or EGL driver. `gpu`, `shaders`, `post`, `light_grid`, `shadow_projection`, `volumetrics`, `fog_gpu_intervals`: all 43 tests report ok, each binary within 0.05 s. The pattern is `let Some(gpu) = request_gpu() else { return Ok(()) }`.
PoC 2: `audit/shader/mutate.py`, 40 one-line mutants, default features, whole workspace: 12 killed, 28 survive (`mut_results.txt`). `equiv.py` then rendered six example scenes (base vs base: 0 bytes differ) for 22 of the survivors:

| Surviving mutant | Bytes changed, max |
|---|---|
| `gtao.glsl:106` sign of n·v | garden 87 %, 49 |
| `gtao.glsl:107` sign of the slice normal | garden 90 %, 95 |
| `contact_shadows.glsl:76` ray goes the wrong way in y | volumetrics 17.9 %, 150 |
| `god_rays.glsl:134` next cascade | garden 24.7 %, 66 |
| `tonemap.glsl:66` edge threshold ×10 | garden 30.4 %, 134 |
| `froxel_integrate.glsl:107` half-slice offset | volumetrics 42.7 %, 10 |
| `froxel_integrate.glsl:76` history clamp removed | volumetrics 0.45 %, 2 |
| `froxel_scatter.glsl:89` cascade split | volumetrics 3.1 %, 3 |
| `cloud_compute.glsl:192` sqrt removed | atom 11.2 %, 228 |

Three more are wrong by definition: `gpu_stats.rs:165` (returns raw ticks), `ir_atomic.rs:22` (`atomicOr` becomes xor), `devtools/mod.rs:189` (negative colour accepted). The other 16 survivors changed none of these scenes or were not rendered, so they may be equivalent there. Among them: `scene.glsl:124` (shadow map flipped in y) and `occlusion.glsl:69`.
Killed: depth pyramid, instance cull depth, dispatch rounding, scatter bounds, SIMD culling, meter, TAA variance, ACES constant, p95 rank, uniform size check.
Fix: fail when no adapter exists unless an explicit variable allows skipping; add one golden-image test per lighting stage on llvmpipe.

### SH-10. ShaderContract accepts several mismatches it has fields for · low · class: contract field not checked
PoC: `glsl_poc`, C1-C10. Accepted: fragment uniform declared vertex-only; no vertex stream for used locations; `Float32` attribute for a `uint` input; attribute past the stride; storage stride 4 for a block with a header and `vec4[]`; read-write image declared write-only; an override the shader lacks; two specs for one slot. Rejected correctly: uniform size, read-only violation, undeclared binding.
The stride check only runs for single-member blocks (`ir_link.rs:490`), and storage-texture access is ignored (`:448`). I did not test which of these wgpu catches later. Two entries that declare different blocks on one slot were rejected in the tested case.

### SH-11. An lvalue index with a side effect is evaluated twice · low
`glsl_poc` F5-F7, both adapters. `d[k++] += 3` on [5,1]: d = [4,1], k = 2; expected [8,1], k = 1. Also `f(out d[k++])` and `atomicAdd(d[k++], v)`. Plain `a = b++` is correct (389 and 291 fuzz programs).

### SH-12. TSL literals and deep graphs · low
`tsl_poc` T6-T8. Rejected at compile time with a raw WGSL error: `-float(-1.5)` (prints `--1.5`), `int(i32::MIN)`, NaN, inf, sums of 200 or more terms (130 works). A 40 000-term chain on a 2 MiB thread overflows the stack and aborts the process. `16777216 + 1 - 16777216` in literals gives 1.0, f32 gives 0: constants fold in f64.
Fix: suffix float literals with `f` and wrap negatives in parentheses; make `mark_expr` iterative.

### SH-13. Preprocessor · low
`glsl_poc` P1-P6. Keys are unnormalised paths: a `#pragma once` header reached as `a/../common` and `b/../common` is emitted twice; a cycle through `../a/self.glsl` ends in a 4 151-character I/O error instead of `IncludeCycle`. `#include` is expanded inside `#if 0` and block comments. `#include "x" // note` is passed through and fails as `UnknownDirective`. An error in `err_inc.glsl:4` is reported as `glsl:6` with no file name. All are loud.

### SH-14. `textureLod` on a shadow sampler ignores the level · low
`ir_link.rs:251` rewrites `Exact(_)` to level zero whatever the value; the comment says `Exact(0.0)`. `glsl_poc` S1: LOD 2.0 becomes `textureSampleCompareLevel(t, s, uv, z)`. Fix: reject a level that is not constant zero.
Same file, `:22-23`: the comment describes `memoryBarrierBuffer()`, which naga's GLSL front end does not know, so storage barriers cannot be written in GLSL at all.

### SH-15. DevTools: one silent local client blocks the panel; no authentication · low
`devtools_probe`: 8 workers hold a silent connection for 3 s each and the queue has 32 places. With 20 silent connections per second, 0 of 5 requests succeed; idle, 20 of 20. Any local process or user can edit the scene without an Origin header.
Scope: the library opens no port. `web::listen*` is called only from examples (terrain, garden, atom, shaders, volumetrics, afterlight, large_world), so a game built with default features ships no control port.
Fix: shorter deadline for the first byte; a random token in the printed URL.

### SH-16. Terrain statistics show zero in the default mode · low
`terrain --headless` prints `Tris 0/4500000 | clusters 0/35157 | dag 7916/7916g`. The CPU counters do not see GPU cluster selection, and the line does not say so. The garden README does.

### SH-17. A non-sRGB surface is shown too dark · low
`device_probe`: the same scene has mean green byte 106.8 on `Rgba8UnormSrgb` and 55.1 on `Rgba8Unorm`/`Bgra8Unorm`: linear values are stored as they are. Examples pick an sRGB format if offered, otherwise the default one, without a warning. The README documents the encoding for the post chain only.

## Checked, no issue
- **GLSL front end, other constructs:** `glsl_fuzz`, CPU interpreter vs GPU, bit exact. 2 792 programs agree on llvmpipe and 1 241 on NVIDIA, 0 mismatches, over expressions, vectors, swizzles, matrices, integer division and shifts, conversions, loops, switch, functions with in/out/inout, arrays, structs. Excluded: SH-4, SH-5, SH-11, and functions that write globals inside an expression (unspecified order).
- **Loud GLSL limits:** unary minus on `uint`, `switch` fall-through with statements, `atomicCompSwap`, `memoryBarrier*`, constant shifts that overflow, `row_major`, `layout(offset)`, std140 `mat2`.
- **TSL with `.to_var()`:** `tsl_fuzz`, 459 programs on llvmpipe and 285 on NVIDIA, 0 mismatches. The rest failed to compile on constant shift overflow. CSE uses full equality, so hash collisions and -0.0/0.0 are safe (-0.0 gives 0x80000000).
- **Backends:** 76 entry points (default) and 84 (all features) through SPIR-V, MSL 2.4, HLSL 6.0, GLSL ES 3.10 and 3.20: only the known `forward_lit::fragment` SPIR-V panic. Translation only, no Metal or DXC compiler was run. GLSL ES 3.00 (WebGL2) cannot express the storage buffers.
- **Rust vs WGSL layout:** `layout.py` extracts 36 `repr(C)` structs and 107 WGSL structs (offsets from the emitted text). 22 Rust structs have a WGSL counterpart with equal size and offsets (LitFrame 992, Froxel 976, GodRay 768, post Frame 464, DagCull 400, ClusterCull 352, CloudFrame 304, Contact 272, Fog 256 and 13 smaller); `Instance` and `CloudSphere` match after splitting a merged vector. Not covered, because Rust fills them without a named struct or the shader belongs to an example: scene `Frame` 224, IBL `Environment` 160, `MeshRecord` in `rings`.
- **Rebuild tracking:** touching 6 included headers rewrote the dependent WGSL every time.
- **Indirect arguments:** dispatch sizes in `cluster_cull`, `dag_cull` and `cloud_compute` are clamped to 65 535 or the tile capacity (read in source; no out-of-range value produced).
- **Devices:** with no optional feature the default pipeline renders the same bytes. 0×0 construction, 200 random resizes, five surface formats and rendering after `device.destroy()` give no panic or validation error, on both adapters.
- **DevTools input:** foreign Host and Origin 403, also from another loopback port; duplicate Content-Length 400; 900 000 nested arrays 400; 1e39, NaN strings, degenerate scale and rotation, stale ids rejected. An object named with `<img onerror>` and `<script>` is escaped in headless Chrome.
- **Examples:** README commands for shaders, volumetrics, garden and terrain, plus atom and afterlight, exit 0 on NVIDIA; six also on llvmpipe. Shader Lab parity 109.5 dB. Not run: `--save`, `--compare`, `--scale 2 --lights 4096`, windowed modes.
- **Atom MD:** total energy -74.5091 -> -74.5093 meV/atom from 1 to 50 ps.
- **Pipeline cache:** nothing in the engine writes or reads a cache file; `from_trusted_data` is `unsafe` and documents provenance.

## Rejected hypotheses
- GPU work draining after the pass end timestamp on the RTX: spans scale linearly with load (SH-8).
- `flare()` in `composite.glsl:174` always runs: the call is inside the branch body.
- Probe reuses stale nodes after a game-side edit: the capture showed the new colour.

## Open
- Corrupted or foreign pipeline cache data, surface loss on a live window, HDR display output, and device loss inside an example were not run.
- Frame cost of an attached DevTools client was not measured again (prior C-3).
- TDDFT was not re-checked; only the MD path was.
- SH-4, SH-5 and SH-11 are naga 30.0.2 defects; no upstream issue was searched for or filed.
