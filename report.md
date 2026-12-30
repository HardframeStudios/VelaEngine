# Audit consolidation — integration/all-audits

**Status: merged for repair, not ready for release.** This separate branch started from local `master` at `840c68880613`. All 220 reviewed remote tips are reachable through 78 independent tip merges and the history already in master. Nothing was merged back into master or pushed. Conflicting text hunks favored the integration side (`-Xours`); non-conflicting incoming changes were merged. The obsolete WESL shader deletion was retained, as was the current static-shadow invalidation implementation. Competing versions remain available in the merge parents.

## Integration work remaining

The results below the divider describe the earlier **selective master build**, not this full merge. Cargo manifest conflicts were reconciled for baked lighting, browser features and the renamed engine package. Dependency resolution now succeeds. `cargo check --lib --all-features` does not yet pass:

- Physics: reconcile competing `sweep_tick`, `velocity_at`, contact construction and `add_resting` implementations and the `solve_passive` call sites.
- Shader translation: resolve duplicate `verify_written_wgsl` and `same_layout` functions and reconcile the feature-check and WGSL parsing APIs.
- UI: reconcile the two scrollbar geometry implementations in `crates/vela-ui/src/kit/paint.rs` near line 437.
- Lint runner: `vela-lint` declares eight reduced feature sets but the merged array contains fifteen. Reconcile duplicate configurations before rerunning lint.

These are the first compiler blockers, not an exhaustive list. Rebuild, run the full regression checks and measure performance on this branch before considering promotion. The evidence links refer to local files under `/tmp/vela-branch-review`, outside the repository.

---

# VelaEngine — audit, PoC and bug-branch review

**Frozen baseline:** `master` and `origin/master` at `31f7636c22a45b9e8d5d2bee791b86601c962b11d88ace1ee2d56f04471c979c`. **Action:** selective production-code transfer on local `master`, not bulk branch merges and not a push. Scope: the 220 other origin heads after the refresh. No source branch was deleted or rewritten. The current-tree acceptance evidence below applies to the combined selected tree, not to each source tip or to every intermediate commit individually.

## Decision and coverage

- **220** origin heads other than master were inventoried. **34** were already ancestors; **186** carried non-ancestor history, **78** were maximal tips, with **1,074** distinct commits outside master. These totals include stacked and overlapping branches. Three non-ancestor heads (`agent/p12-fetch-length`, `fix/empty-world`, `fix/wasm-unused`) already matched master in the production filter. The branch and subject ledger keeps these separate from primary candidates.
- `next/all-fixes` (`cb9b6cc67fdd`) and `next/all-fixes-2` (`c639dfde9ec4`) share the same tree, `23eb78449ce7898…`. The former has 603 commits beyond the master comparison point and 372 changed paths from its base. The tree contains overlapping fixes, API/format migrations, tooling and extra materials, and it regresses two original positive controls. **Do not merge it wholesale.**
- **152 changelog units** were individually classified; 33 have some selected scope, often a subset or a safer alternative, not 33 whole branches. Another 119 were held. Per-tip findings absent from that release text are in the domain reports and the historical ledger, notably the partial upload, uniform BC1 and stopping voice cases. “Not taken” can mean unsupported, already fixed, off-policy, insufficient proof, changed API, unresolved cost or genuine regression. It does not mean the author was wrong.
- **153 common external behavior assertions** ran on original, aggregate and selected. Of these, **29** already passed, **36** newly passed on the selected build, **0** previously passing assertions became failures, and **88** previously unmet assertions still did not hold. Six extra public/guard cases passed. The scoped acceptance set is 71/71. These deliberately independent audit assertions are not the repository test suite. The aggregate improved 89 original negative cases but failed two previously positive ones. A separate variant also exposed a filter-lifecycle bug: preserving dynamic voxel support without resync can retain an excluded collider.
- **Historical sources:** all 91 Rust paths classified, 173 named test declarations indexed. 114 original-workload or local-fixture invocations, 50 scaled/smaller invocations, and nine not run. Additional CLI modes and six named proof heads are detailed separately. Some assertions intentionally encode the bug and should now fail; several programs only print numbers. This is **not** a statement that all original PoCs ran or all allegations were reproduced. No deliberate memory corruption, high-resource mutation suites, external-client exercises, exhaustive floating-point sweeps or architecture guarantees.
- **Acceptance:** 707 workspace tests and 3 enabled doctests passed. The web runner also passed, including real Chrome rendering and device restoration. All nine release example invocations passed. No CPU workload or paired rendering comparison met the slowdown criterion. GPU background activity limits confidence, explicitly below. This evidence supports the selected scope, not an absolute absence of regressions on every input or platform.

## Evidence navigation

1. [Every branch: full ID, ancestry, production overlap, subjects, scope and decision](file:///tmp/vela-branch-review/Branches.md).
2. [All 152 claim units, quoted and individually assessed](file:///tmp/vela-branch-review/Claims.md).
3. [Complete predicate comparison: 153 common cases plus guards and feature-only cases](file:///tmp/vela-branch-review/Cases.md).
4. [Historical verification: source ledger, named cases, original-size and scaled workloads, partial results and skips](file:///tmp/vela-branch-review/Historical.md).
5. [Examples and visual evidence](file:///tmp/vela-branch-review/render-sheet.png). [Compiler and caller reference log](file:///tmp/vela-branch-review/references.log).

Read this report and its four ledgers as the final disposition. The preflight sections in the 17 domain files are additional source-level reasoning, not later changes to the selection. Execution logs are linked throughout. Evidence lives outside the project in `/tmp/vela-branch-review`; paths in the recorded rustc `.args` are capture-time paths, not promises of a persistent build cache. For a fresh reproduction, resolve the frozen ID, build its exact lockfile, and regenerate the dependency paths from Cargo JSON before compiling each external `--test` source. The same separation applies to the older branch workspaces.

## What the selected code changes

- **GPU capacity and visibility.** On allocation refusal, release the ranges acquired by that attempt and restore hierarchy metadata. A later smaller upload succeeds. Invalidate cloud bindings after a refused resize. Fix flipped-axis orthographic rendering and projected sprite endpoints. Skip the indirect-count implementation on the llvmpipe path that dropped visible fragments. Scalar box face decisions follow the SIMD accumulation order on this host.
- **Lighting and temporal rendering.** Enable baked cluster light maps without requiring vertex planes. Filter behind-camera fog volumes before consuming the 256 slots. Avoid overflow at a finite `exp(88.4)` input. Refresh shadow state for movable material edits, slot reuse and layer zero; allow normal bias at cube edges. Correct large-origin object reprojection and odd-size bloom energy.
- **Shader and material behavior.** Keep fast paths for embedded shaders but validate other supplied scene/cloud modules; no new required unsafe call for clients. Refuse conflicting specialization defaults, not legal same-value declarations. Align material environment/roughness and both authored GLSL/TSL demonstration paths. No broad GLSL grammar, BRDF, backend or API change was promoted.
- **Audio.** Clear both send outputs completely even when lengths differ. Include actual remaining stop gain in selection, including a second cutoff. Allow waiting work to make progress under command queue pressure. This does **not** solve partial disk probes needing five rays when the per-call budget is 1–4. No pause, decoder, route-transition or TTL policy changes.
- **Physics and bounds.** Orient contacts and captured pick normals on reflected meshes, disambiguate nearly zero interior displacement, preserve dynamic support on static cache eviction, and respect subsequent filter changes. Reject mismatched colony/grid relationships, impossible grid indices and short hash outputs on selected boundaries. Reacquire liquid row pointers per pass and check public scan ranges. Empty and invalid hashes do not preserve stale entities. Very wide queries use populated entries. No wholesale altered-public-table validation, time integration, seam solver, or ray algorithm rewrite.
- **Content and UI.** glTF mips honor sampler edge modes. Ignore channels with no known target, return an error for an invalid referenced node and handle singular inverse binds according to whether the bind is used. Improve only **uniform** BC1 color accuracy; no general near-flat heuristic, BC7 mode change or format version. Keep inactive modal siblings from stealing scroll and constrain thumbs on tiny tracks.

## Current-tree acceptance checks

These are the repository tests and shipped-path controls. They are intentionally distinguished from historical external negative oracles and the feature wish list.

| Command / surface | Observed outcome |
|---|---|
| `cargo run -p vela-lint` | [Pass](file:///tmp/vela-branch-review/engine-lint.log): formatting, default, all, eight reduced configurations. |
| `cargo check --no-default-features --lib --locked --offline -j4` | [Pass](file:///tmp/vela-branch-review/no-default.log). |
| `VELA_REQUIRE_GPU=1 cargo test --workspace --all-features --tests -j6 --no-fail-fast` | [707 passed; 0 failed; 1 intentionally ignored](file:///tmp/vela-branch-review/engine-tests.log). Included the 187-entry GPU harness; its shader dump step runs separately in the web runner. No silent no-adapter pass requested. |
| `cargo test --doc --workspace --all-features --no-fail-fast --locked --offline -j4` | [3 passed, 0 failed, 2 marked ignored](file:///tmp/vela-branch-review/engine-doc-all.log): `src/hud_kit.rs:7`, `crates/vela-web/src/lib.rs:8`. The smaller audio/UI doc run also passed; do not add it again. |
| `CHROME=…/chrome cargo run -p vela-web-tests` | [Five stages passed](file:///tmp/vela-branch-review/web.log): lint, native/Node CPU step, shader dump/Chrome validation of 221 WGSL outputs, rendering readbacks, live host/device restoration. |
| `VELA_REQUIRE_GPU=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan cargo test --test gpu --all-features --locked --offline -- occlusion_culling_changes_no_pixel_and_skips_hidden_ranges --test-threads=1` | [Pass on final](file:///tmp/vela-branch-review/engine-llvmpipe.log). Baseline differed at pose 3 on llvmpipe. This real-adapter exception is necessary even when the main RADV suite passes. |
| `cargo build --workspace --lib --test cpu --all-features --release --locked --offline` | [Pass](file:///tmp/vela-branch-review/shipped.log); 23 optimized independent acceptance assertions passed, including public shape guards. |
| Separate external comparators | [71/71 required controls passed](file:///tmp/vela-branch-review/Cases.md), including 29 original positives, 36 demonstrated fail→pass changes and six focused guard/API checks. 88 additional unmet proposed behaviors were compared and remain unmet, not omitted from the ledger. |

### Actual examples

Nine release invocations of eight examples with live devtools-enabled builds. Observed the rendered images, not just process success. `shaders --mode split` reported GLSL vs TSL PSNR infinite and maximum channel difference zero. Audio used the dry route, not an audible device test. See the [rendered contact sheet](file:///tmp/vela-branch-review/render-sheet.png).

- [animation](file:///tmp/vela-branch-review/demo-animation.log): `animation --reef --output /tmp/vela-branch-review/animation.png`
- [audio](file:///tmp/vela-branch-review/demo-audio.log): `audio --dry --output /tmp/vela-branch-review/audio.ppm --tick 200`
- [baked_light](file:///tmp/vela-branch-review/demo-baked_light.log): `baked_light --headless --frames 3 --output /tmp/vela-branch-review/baked_light.png`
- [compact](file:///tmp/vela-branch-review/demo-compact.log): `studio --headless --frames 2 --compact --day --output /tmp/vela-branch-review/compact.ppm`
- [garden](file:///tmp/vela-branch-review/demo-garden.log): `garden --headless --frames 4 --output /tmp/vela-branch-review/garden.ppm`
- [shaders](file:///tmp/vela-branch-review/demo-shaders.log): `shaders --headless --mode split --frames 4 --output /tmp/vela-branch-review/shaders.ppm`
- [studio](file:///tmp/vela-branch-review/demo-studio.log): `studio --headless --frames 2 --dialog --output /tmp/vela-branch-review/studio.ppm`
- [volumetrics](file:///tmp/vela-branch-review/demo-volumetrics.log): `volumetrics --headless --frames 4 --output /tmp/vela-branch-review/volumetrics.ppm`
- [worms](file:///tmp/vela-branch-review/demo-worms.log): `worms --frames 3 --output /tmp/vela-branch-review/worms.ppm`

### Comparison artifacts that were not shipped

The aggregate tree passed [53 selected branch tests](file:///tmp/vela-branch-review/rollup-tests.log) and [22 additional selected cases](file:///tmp/vela-branch-review/rollup-extra.log). That is **not** a clean bill of health: in the independent 153 common predicates there were 37 misses, two of them previously working legal shader inputs. One of seven aggregate-only tooling checks disagreed over `CUBE_ARRAY_TEXTURES` being reported missing although offered. Keep that adapter check open. [vanim-v5](file:///tmp/vela-branch-review/v5.log) passed 12 scoped cases but changes the file/consumer contract. `fix/unsent-frame` actually [passed the isolated build](file:///tmp/vela-branch-review/unsent-frame-check.log), and the rollup [volume-only build](file:///tmp/vela-branch-review/rollup-volume.log) succeeded. These successful builds supersede preliminary build concerns, not the unresolved behavioral/API tradeoffs.

## Performance and image regressions

### CPU comparisons

Release builds pinned before and after, taskset CPU 5, alternating order each pair. `Bench` used 17 pairs, `Density` and `Codec` 13. The two time columns are independent sample medians in ns per **named workload**. The delta is the median paired difference divided by the original median; it need not be the ratio of the two displayed columns. Noise follows `tests/compare/src/verdict.rs`: `3 × 1.858 × MAD(paired differences) / sqrt(n)` divided by the old median, with a 1% resolution floor on the decision. No selected case crossed the slowdown criterion. These are microbenchmarks, not a universal throughput guarantee.

| Workload | Pairs | Original ns | Selected ns | Paired Δ | Noise | Result |
|---|---:|---:|---:|---:|---:|---|
| `hash_build_a4096` | 17 | 68,829.74 | 68,532.30 | -0.16% | 2.96% | within noise |
| `hash_pairs4096` | 17 | 632,608.92 | 635,201.25 | +1.03% | 1.70% | within noise |
| `near_radius4096` | 17 | 195.00 | 195.83 | +0.08% | 2.74% | within noise |
| `wide_radius4096` | 17 | 109,593.97 | 4,731.60 | -95.56% | 1.00% | faster |
| `colony64` | 17 | 215,443.60 | 217,310.58 | +0.97% | 0.35% | within noise |
| `liquid_dense` | 17 | 797,582.68 | 793,371.12 | -0.55% | 0.76% | within noise |
| `liquid_sparse` | 17 | 51,442.02 | 51,316.91 | -0.44% | 0.65% | within noise |
| `audio64of8` | 17 | 3,894.80 | 3,871.65 | -0.86% | 1.60% | within noise |
| `support_batch64` | 17 | 5,382.67 | 5,372.56 | -0.54% | 1.45% | within noise |
| `busy_pairs` | 13 | 868,380.00 | 882,196.00 | +1.66% | 2.19% | within noise |
| `busy_radius` | 13 | 84.66 | 85.90 | +0.39% | 2.01% | within noise |
| `regular_pairs` | 13 | 636,483.67 | 646,953.50 | +0.67% | 2.01% | within noise |
| `regular_radius` | 13 | 212.89 | 213.90 | +1.01% | 3.24% | within noise |
| `sparse_pairs` | 13 | 490,771.00 | 481,714.29 | -1.69% | 1.67% | faster |
| `sparse_radius` | 13 | 85.67 | 84.96 | -0.74% | 1.15% | within noise |
| `high_fill` | 13 | 249,650.38 | 246,364.36 | -1.89% | 1.80% | faster |
| `low_fill` | 13 | 7,956.74 | 7,784.89 | -2.39% | 1.60% | faster |
| `bc1_varied` | 13 | 425.90 | 429.23 | +0.74% | 0.35% | within noise |
| `bc1_flat` | 13 | 158.04 | 9.78 | -93.68% | 0.36% | faster |

Raw samples and source: [before-release-bench.json](file:///tmp/vela-branch-review/before-release-bench.json), [before-release-Density.json](file:///tmp/vela-branch-review/before-release-Density.json), [optimized-shipped-Codec.json](file:///tmp/vela-branch-review/optimized-shipped-Codec.json), [Bench.rs](file:///tmp/vela-branch-review/Bench.rs), [Density.rs](file:///tmp/vela-branch-review/Density.rs), [Codec.rs](file:///tmp/vela-branch-review/Codec.rs).

The first broad hash-guard trial cost **+9.2% near-radius and +4.4% pair traversal** by ratio of medians ([trial data](file:///tmp/vela-branch-review/before-lab-bench.json)). A second attempt cost approximately +8.5% on pairs. The third still penalized a busy pair fixture and low-fill liquid updates. Those variants are not in the selection. Retaining the existing pair traversal and rejecting invalid data at the limited public boundaries kept the ordinary cases inside measured noise. This does not establish arbitrary mutation safety for the remaining unchecked public tables. Distinguish wide-query time from a speedup on every query, and uniform BC1 from arbitrary texture content.

### GPU and whole frames

Built on one Linux x86-64 host, Vulkan AMD Radeon Graphics (RADV RENOIR). Longer isolated run without other audit/build jobs, both variants warmed, old/new order alternated by the comparator. `[unreliable]` is **the comparator’s own background activity warning**: pre-run utilization exceeded 10% even after the other GPU jobs ended. The device was shared with the desktop. No user process was stopped, no warning suppressed. Neither the short nor the longer paired run identified a significant slowdown. These data do not exclude a small regression on a dedicated GPU or another architecture. Garden’s frame CPU line remained too noisy for a conclusion (+2.6%, noise 8.6%). The isolated CPU tests above are direct evidence for the affected kernels.

| Surface | Measurement | Pairs | Old → selected | Reported Δ | Noise | Background |
|---|---|---:|---|---:|---:|---:|
| garden | GPU | 8 | 19.415 → 19.295 ms | −0.6% | 0.9% | 15% |
| volumetrics | GPU | 19 | 10.820 → 10.850 ms | +0.3% | 2.5% | 33% |
| shaders split | Whole frame | 13 | 3.730 → 3.740 ms | +0.3% | 0.8% | 26% |

```sh
cargo run -p vela-compare -- --base 31f7636c --seconds 88 --frames 144 --jobs 4 garden volumetrics
# Built the additional comparator only from the archived next/all-fixes tests/compare/src/main.rs:
rustc --edition=2024 -O tests/compare/src/main.rs -o /tmp/compare-frame  # in the archived tree
/tmp/compare-frame --base 31f7636c --seconds 48 --frames 128 --jobs 4 --args '--mode split' shaders  # run at project root
```

The stock comparator cannot parse `shaders` because neither revision prints a separate GPU time. That initial error affected the measurement path, not shader execution. The second comparator was isolated; its frame statistic includes CPU and waits and is **not** a GPU result. [Original diagnostic](file:///tmp/vela-branch-review/compare.log), [long paired runs](file:///tmp/vela-branch-review/compare-long.log), [frame comparison](file:///tmp/vela-branch-review/compare-long-shaders.log), earlier independent runs: [garden](file:///tmp/vela-branch-review/garden-final.log), [volumetrics](file:///tmp/vela-branch-review/volumetrics-final.log), [shaders](file:///tmp/vela-branch-review/shaders-final.log).

### Pixel checks

At 1280×720 after 12 frames, [volumetrics](file:///tmp/vela-branch-review/pair-volumetrics.png) and [frozen split shaders](file:///tmp/vela-branch-review/pair-shaders.png) matched the original master **byte for byte in RGB**. [Garden](file:///tmp/vela-branch-review/pair-garden.png) is not byte-deterministic even across repeated executions of one executable. Four ABBA/BAAB rounds gave the following median number of pixels with any channel moving by more than 2/255. No consistent increase above same-build variability was observed. The comparison images show original, selected, and 12× amplified absolute difference. [First pair](file:///tmp/vela-branch-review/images.json) · [repeats](file:///tmp/vela-branch-review/garden-repeatability.json).

| Garden comparison | Pairs | Median count over 2/255 | Range | Median mean absolute channel error (0–255) |
|---|---:|---:|---|---:|
| Old vs old | 4 | 122 | 99–189 | 0.003435 |
| Selected vs selected | 4 | 154.5 | 51–261 | 0.004290 |
| Old vs selected | 8 | 99 | 5–285 | 0.002690 |

Separate software Vulkan control: [original failed at pose 3](file:///tmp/vela-branch-review/lavapipe-baseline.log), [isolated indirect fallback passed](file:///tmp/vela-branch-review/driver-indirect.log), [rollup passed its three cases](file:///tmp/vela-branch-review/lavapipe-rollup.log), [selected passed](file:///tmp/vela-branch-review/engine-llvmpipe.log). No NVIDIA, Metal, physical NEON, zero-load GPU, or exhaustive multi-architecture certification is implied.

## Questions, proposals and unresolved risks

1. **Which solver convention is authoritative?** Several proposed 30/60/240 Hz trajectories, restitution and light-link behaviors are reproducible. Changing to them also changes authored motion, contacts, callbacks, and public fields. Require agreed tolerances for ballistic motion, bounce, moving platforms, seams, scale and light/heavy chains before importing a connected solver patch.
2. **Which changes may break public APIs or serialized data?** Keep `vanim-v5`, new packed fog headers, renderer/scene ownership and mount-time migrations separate. Require read-old/write-new fixtures or an explicit version boundary. BC7 mode-6 compatibility is the reason the exact flat-color alternative was not imported. Do not extrapolate a successful feature build to a migration guarantee.
3. **Audio: what should a budget of 1–4 mean for a five-ray source?** The current small-budget case remains unmet. A persistent partial probe could provide fairness but it must define stale-position invalidation, command backpressure and a hard per-tick ray cap. Define whether a paused voice or decoder should advance while ramping. The older sends-budget bypass was not reproduced on baseline.
4. **Shader language coverage.** Do not use the aggregate scanner wholesale. It rejects a legal identifier named `early_fragment_tests` and a valid shadow LOD expression evaluating to zero, both accepted before. Retain those positive controls while isolating prototype, array declaration, binding and source-location changes. Audit TSL variable snapshots and float literal rounding separately. The adapter capability fixture that reported an offered flag as missing needs its own expectation reviewed.
5. **Public construction invariants.** Some public hash scan/CSR mutation paths are still unchecked. Do not infer global safety from the selected precondition tests. Prefer a validated mutation/builder boundary that avoids an extra scan on every hot query; require benign, costed invariants for both valid and invalid inputs. No intentional unsafe baseline execution or sanitizer-wide conclusion.
6. **Culling, geometry and contact coverage.** A terminal behavior comparison is not a proof of geometric conservativeness. Both optimized builds had exactly 30/32,000 sampled `ray_boxes_x4` vs scalar-tail disagreements (30 scalar rejections and zero SIMD rejections for 8,000 sampled edge rays). For boxes, spheres, slabs and transforms, 0/1,441,830 mismatched per category in that harness. The historical half conversion banner was printed even with the exhaustive pass disabled. A small grid control passes but the randomized shared-edge sample still misses. Preserve scalar-tail, reflected transform, thin sheets, large translations and tiny-object tests together; avoid adopting an unconditional epsilon. Keep the large missing-face cases tied to a reduced deterministic model before changing mesh simplification or dispatch formats.
7. **Streaming and resource policy.** The accepted rollback may not silently skip an oversized draw or commit half a frame. Distinguish capacity leaks from scheduling and admission policies; test camera/shadow pressure, old submissions and abandoned encoders before changing resource ownership. The historical bad-file and demotion deadlock inverse tests no longer support those blanket claims.
8. **Timing and platform follow-up.** Measure on a dedicated idle GPU before setting a tight percentage SLA. Repeat on native ARM64/NEON, at least one additional Vulkan vendor and the required mobile/WebGL targets. Avoid calling raw Naga writer failures device regressions when the production path resolves specialization overrides before emission.
9. **Durable tests.** Only product changes are selected, as requested. The focused regression assertions, provenance tables and diagnostic source are retained here under `/tmp` rather than committed. If normal regression tests are later desired, prioritize permanent minimal consumer tests for failed-upload reuse, shader legal input, filter changes, the two audio outputs, inverse binds and llvmpipe occlusion; do not copy audit harnesses into the product.

## Local master transfer

[All full commit IDs, parents and exact selected paths](file:///tmp/vela-branch-review/commits.json)

Final local `master`: `840c6888061310f974337e19390d72feb02bc6682684b030c584d564230c1aab`. This is a selective code-only integration, not an ancestry merge of the entire tips. No remote push.

The allowlist consists of **53 existing or new production source paths**, organized into ten topical changes. No audit document, report, proof program, benchmark data, new test harness, manifest or lockfile was selected. Example edits are source changes to the two shader implementations, not demo artifacts.

### `18d2b8a17dd2` Roll back refused geometry and hierarchy uploads

- Return reserved buffer ranges when a later reservation fails and restore metadata for the next upload.

Files: `src/gpu_pool.rs`, `src/gpu_pool_dag.rs`, `src/streaming.rs`.

### `ef9b2d4f3ef2` Keep cloud bindings, culling and projected sprites consistent

- Refresh cloud bindings after a refused resize and preserve visibility under a flipped projection.
- Use plain indirect submission on llvmpipe and match scalar box-plane evaluation to batched culling.
- Project both endpoints of sprite streaks.

Files: `crates/vela-lighting/src/gpu_cull_buffers.rs`, `crates/vela-lighting/src/gpu_passes_cull.rs`, `src/gpu_cloud.rs`, `src/simd.rs`, `src/simd_lanes.rs`, `src/shaders/cloud_common.glsl`, `src/shaders/cloud_compute.glsl`, `src/shaders/cloud_render.glsl`, `src/shaders/sprites.glsl`.

### `8f1c5adb951b` Preserve cluster light maps, fog visibility and shadow coverage

- Bind map-only baked clusters and filter off-camera volumes before truncation.
- Correct finite fog exponent edge cases, invalidate stale caster coverage and close point-light shadow seams.

Files: `crates/vela-lighting/src/simd_fog.rs`, `crates/vela-lighting/src/simd_fog/neon.rs`, `crates/vela-lighting/src/simd_fog/x86.rs`, `crates/vela-lighting/src/simd_fog_cull.rs`, `src/lighting_baked_gpu.rs`, `src/lighting_extract.rs`, `src/lighting_shadow_settle.rs`, `src/lighting_local_shadows.rs`, `src/lighting_volumetrics.rs`, `src/view_extract.rs`.

### `a01c41e68632` Validate custom shader paths and match node material roughness

- Keep checks for user-supplied scene and cloud shaders and reject conflicting GLSL override defaults.
- Read packed environment and roughness independently; align both authored example shaders with node materials.

Files: `src/gpu_cloud_layouts.rs`, `src/gpu_renderer.rs`, `crates/vela-shader/src/ir_remap.rs`, `crates/vela-shader/src/material.rs`, `examples/garden_sim/shader_bench.rs`, `examples/shader_lab/orbital.glsl`.

### `7f9a75b25df6` Stabilize distant motion vectors and odd-size bloom

- Keep object reprojection precise far from the origin and give pixels equal weight in odd-sized bloom inputs.

Files: `src/lighting_motion.rs`, `crates/vela-post/src/shaders/post.glsl`.

### `d9a9dbf45ebd` Clear both audio buses and rotate budgeted occlusion work

- Rank stopping voices by their remaining fade and clear mismatched send buffers to their ends.
- Advance pending occlusion service fairly under queue pressure.

Files: `crates/vela-audio/src/fade.rs`, `crates/vela-audio/src/lib.rs`, `crates/vela-audio/src/voices.rs`, `src/audio_scene.rs`.

### `3728df20acf9` Correct mirrored contacts and refresh dynamic voxel support

- Orient face contacts and captured pick normals consistently on reflected transforms.
- Retain synchronized blocks through static eviction, but honor world and filter changes.

Files: `src/collision.rs`, `src/devtools/capture.rs`, `crates/vela-physics/src/voxel_cache/mod.rs`.

### `6c397734b0af` Check grid and liquid boundaries and bound wide spatial queries

- Check grid output and cross-table indexing before writes and refresh liquid row pointers for each pass.
- Discard stale hash contents on invalid rebuilds and scan populated entries for wide radii.

Files: `crates/vela-fluid/src/liquid.rs`, `crates/vela-physics/src/crawlers/mod.rs`, `crates/vela-physics/src/crawlers/terrain.rs`, `crates/vela-physics/src/spatial_hash.rs`, `crates/vela-physics/src/sphere_grid.rs`, `src/geometry/grid.rs`.

### `2b6ad536f6d0` Honor sampler edges, invalid animation targets and flat BC1 colors

- Respect glTF sampler modes when filtering mips and handle missing animation targets and singular followed binds.
- Use the 565 palette for uniform BC1 blocks without changing the varied-block encoder.

Files: `crates/vela-bake/src/animation.rs`, `crates/vela-bake/src/gltf.rs`, `crates/vela-bake/src/gltf_channels.rs`, `crates/vela-bake/src/gltf_materials.rs`, `crates/vela-bake/src/map_filter.rs`, `crates/vela-bake/src/maps.rs`, `crates/vela-bake/src/warning.rs`, `crates/vela-texture/src/encode.rs`.

### `840c68880613` Respect modal scroll clipping and short tracks

- Keep inactive layers from consuming scroll and fit the painted thumb to its track.

Files: `crates/vela-ui/src/kit/interaction.rs`, `crates/vela-ui/src/kit/paint.rs`.

## Source-to-selection guide

These abbreviated IDs identify originating work or the closest reference, not commits imported with their full history. The applied scope may be narrower than the source. The `.scope` inventories and [claim ledger](file:///tmp/vela-branch-review/Claims.md) explain exclusions.

| Family | Evidence anchors and adaptation |
|---|---|
| Pool | `44920dfa` ancestry, only the pool, hierarchy and streaming rollback behavior; no broad residency scheduler or aggregate ref. |
| Visibility | `9ca82823` refusal, `8915fdf8` flipped projection, `92ca6c6b` llvmpipe, `506b0f62` sprite endpoint, `9f7881c7` scalar/SIMD plane decision. |
| Lighting | `d3f8b496` maps, `68a4132b` material, `aedb0b7e` layer, `baa467dd` static invalidation, `114ded82` cube seam, reduced `33f69ba0` fog visibility, finite exponential subset of `0ebdb874`. |
| Shaders | `9586ae7a` and the checked scene path, `292c9625` override defaults, `d2e50f38` / `a18c331d` / `fd7d65e6` environment and roughness only. |
| Temporal | `6b2fd45a` object motion, `38835b5c` bloom; no full postprocessing migration. |
| Audio | `0d0cb196` both buses; `c47b4b65` current envelope; scheduling subset of `dce36e4f`. |
| Contacts | `44d192ae` plus face-projection correction; bounded voxel lifecycle alternative to C081 and the contacts family. |
| Grids / fluids | `next/colony-bounds`, `0369d46a` size logic adapted for both emission paths, `4cb1dfd9` invalidation, `8755b757` traversal adaptation, limited short-output guard, `2051979e` row lifetime, `4b489aa4` range boundary. |
| Assets | `b47d0610` channel targets, portion of `f7a1715e` for followed inverse binds, `85a04051` mip edges, uniform-only alternative to `663fc1c6`. |
| UI | Just clipping/short thumb handling from the feedback family; no dependency, windowing or public surface expansion. |

## Detailed domain reviews

These are preflight source reviews grouped by branch ancestry. Lines saying a case was unrun, recommending a branch, or flagging a build concern are **provisional observations at review time**, not final outcomes. Use the replay logs and disposition ledgers above when they differ. The scope files contain the review inputs.

| Domain | Unmerged heads | Claim units | Review | Inventory |
|---|---:|---:|---|---|
| Shaders | 31 | 16 | [Shaders.md](file:///tmp/vela-branch-review/Shaders.md) | [Shaders.scope](file:///tmp/vela-branch-review/Shaders.scope) |
| Physics | 12 | 14 | [Physics.md](file:///tmp/vela-branch-review/Physics.md) | [Physics.scope](file:///tmp/vela-branch-review/Physics.scope) |
| Particles | 10 | 8 | [Particles.md](file:///tmp/vela-branch-review/Particles.md) | [Particles.scope](file:///tmp/vela-branch-review/Particles.scope) |
| Animation | 5 | 3 | [Animation.md](file:///tmp/vela-branch-review/Animation.md) | [Animation.scope](file:///tmp/vela-branch-review/Animation.scope) |
| Baking | 8 | 3 | [Baking.md](file:///tmp/vela-branch-review/Baking.md) | [Baking.scope](file:///tmp/vela-branch-review/Baking.scope) |
| Streaming | 20 | 7 | [Streaming.md](file:///tmp/vela-branch-review/Streaming.md) | [Streaming.scope](file:///tmp/vela-branch-review/Streaming.scope) |
| Geometry | 4 | 4 | [Geometry.md](file:///tmp/vela-branch-review/Geometry.md) | [Geometry.scope](file:///tmp/vela-branch-review/Geometry.scope) |
| Culling | 12 | 8 | [Culling.md](file:///tmp/vela-branch-review/Culling.md) | [Culling.scope](file:///tmp/vela-branch-review/Culling.scope) |
| Shadows | 16 | 7 | [Shadows.md](file:///tmp/vela-branch-review/Shadows.md) | [Shadows.scope](file:///tmp/vela-branch-review/Shadows.scope) |
| Lighting | 14 | 15 | [Lighting.md](file:///tmp/vela-branch-review/Lighting.md) | [Lighting.scope](file:///tmp/vela-branch-review/Lighting.scope) |
| Temporal | 12 | 9 | [Temporal.md](file:///tmp/vela-branch-review/Temporal.md) | [Temporal.scope](file:///tmp/vela-branch-review/Temporal.scope) |
| Scene | 6 | 9 | [Scene.md](file:///tmp/vela-branch-review/Scene.md) | [Scene.scope](file:///tmp/vela-branch-review/Scene.scope) |
| Performance | 5 | 8 | [Performance.md](file:///tmp/vela-branch-review/Performance.md) | [Performance.scope](file:///tmp/vela-branch-review/Performance.scope) |
| Tooling | 16 | 7 | [Tooling.md](file:///tmp/vela-branch-review/Tooling.md) | [Tooling.scope](file:///tmp/vela-branch-review/Tooling.scope) |
| Audio | 4 | 7 | [Audio.md](file:///tmp/vela-branch-review/Audio.md) | [Audio.scope](file:///tmp/vela-branch-review/Audio.scope) |
| Tables | 7 | 12 | [Tables.md](file:///tmp/vela-branch-review/Tables.md) | [Tables.scope](file:///tmp/vela-branch-review/Tables.scope) |
| Integration | 4 | 15 | [Integration.md](file:///tmp/vela-branch-review/Integration.md) | [Integration.scope](file:///tmp/vela-branch-review/Integration.scope) |

**Required cleanup:** Once all fixes are complete and verified, remove all research and audit artifacts from the repository, including every proof of concept (PoC), standalone reproducer, audit report, experimental harness, temporary script, diagnostic log, benchmark dump, generated fixture and capture. Keep only verified production changes and permanent project tests. Delete this file (`report.md`) last.
