# VelaEngine — branch audit, renderer / ONNX qualification and integration

**Report**  [Decision](#decision) · [Coverage](#1-what-was-reviewed-and-how-to-trace-a-decision) · [NPU and ONNX](#2-priority-onnx-npu-selection-neural-transport-and-render-compatibility) · [Corrections](#3-verified-scope-and-reasons-for-not-taking-the-larger-patches) · [Tests](#4-gates-chronological-coverage-and-image-inspection) · [Performance](#5-performance-acceptance-and-limitations) · [Open issues](#6-findings-held-out-of-production-and-decisions-still-needed) · [Reproduction](#7-reading-the-evidence-and-reproducing-safe-controls)

**Appendices**  [Integration map](#integration-map) · [Claim register](#claim-register) · [Branch inventory](#branch-inventory) · [Revision decisions](#revision-decisions) · [Historical tests](#historical-tests) · [Feedback and post controls](#feedback-and-post-controls) · [Verification ledger](#verification-ledger)

## Decision

**Two separately qualified source commits, not an aggregate merge.** The active feature was preserved, including its new render methods and NPU integration. Local `master` was fast-forwarded to a separately tested upstream-based correction commit, with the original master ID as a compare-and-swap guard. This records the code integration before publication. This document is a separate, feature-only change; it is not part of the master update. There is no merge of the 51 experimental feature commits into master, no reset of the working checkout and no branch deletion.

| Ref or boundary | Full object ID |
|---|---|
| Original feature, `feat/0.1.15-pluggable-render-methods-and-hybrid` | `11cb40e8e5c0270370b0f0ba1cb802f98df1c8a547ab2a3d709d5594d372577a` |
| **Feature code commit** (before this report), 33 source/test paths | `4acfba8434cfb55bf6189f0a7f7b18665ce7ad8bcde737d40bf239e93854d995` |
| Local `master` at start | `840c6888061310f974337e19390d72feb02bc6682684b030c584d564230c1aab` |
| Frozen `origin/master`, parent of master correction | `d586864f6382d2bc07f30555057557486f1ee22c1a4df517572dc7491dceb2aa` |
| **Local `master` after promotion**, 32 source/test paths in the correction | `3e86c169b9a511411f683752c7a56bf351edb139da4c824c6e0c193fbf35d381` |
| `integration/all-audits`, **not merged** | `699e183a762a1c88a97ad7450998f7c614e6d7909a94d2ba716e6ca479cae449` |

Local master was 81 commits behind the established upstream, itself 51 commits behind the new renderer. Its 55-path upstream update (40 modified, seven added code/test paths, eight removed old feedback documents) included existing changelog and shader-guide edits. This is pre-existing upstream history, not review material added by the two corrections. The new commits consist exclusively of Rust engine, example and ordinary regression-test files. **No audit Markdown, archived PoC, runner, ONNX payload, screenshot, auxiliary benchmark or generated evidence entered either new commit.** See exact path lists, parents and atomic promotion receipt (`evidence/promotion.json`). The feature and master commits were built and tested separately. The detached candidate was used to avoid switching the working checkout. No other checked-out worktree owned master.

**What is established:** fixed stale lighting after origin changes, stale HDR mip bindings, abandoned readbacks, missing/obsolete timing feedback, solid BC7 precision, small capsule inertia, ray-box face masks, GLSL diagnostic positions, sample percentile reporting and master-only voxel synchronization. No material slowdown was detected in the controlled comparable workloads. Project gates passed at the stages detailed in §4. **What is not established:** physical NPU execution, every external device, every historical assertion, complete rollback of abandoned GPU work, or absence of regressions outside the coverage below. The first browser host failure and noisy performance controls are retained, not erased by later successful tests.

**How to read this edition.** The report is self-contained. The [integration map](#integration-map) ties selected changes to their incoming revisions. The [claim register](#claim-register) distinguishes historical statements from current findings; the [verification ledger](#verification-ledger) separates product tests, negative controls and limitations. Use the other appendices to follow a branch, a revision or a historical test. Names such as `Renderer/baseline.log:54` are identifiers within the original local evidence archive, not links to files in this checkout. The archive was checked separately; raw captures, executables, probe sources, models and generated benchmark records are intentionally not published here. No such material is needed to build the engine.

## 1. What was reviewed and how to trace a decision

The acceptance target is the **new renderer on `11cb40e8`**, not the oldest common ancestor. The `origin` branch list was refreshed with a heads-only, no-tags fetch. All 228 live remote tips agreed with the frozen local inventory. Local and remote `integration/all-audits` agreed at `699e183a`, as did `perf/amd-benchmark-simd` at `eaf0ce0a` (already reachable); local `master` lagged upstream. The freeze is the boundary of this report, not a claim about subsequent remote changes.

- **69/228** tips were already reachable, **159** had outstanding history. The set difference contains **1,115** distinct revisions, 742 non-merges and 373 merges. Its 1,221 review-anchor memberships overlap. There are 9,708 first-parent changed-path records, not 9,708 distinct files. Per-commit dominant categories: 619 product, 340 docs/records, 55 tests/tooling, 48 audits/probes, 29 demos, 24 empty. Neither a branch count nor a commit count is a bug count.
- Four maximal tips cover the difference. `feat/0.1.15-feedback-reviews-simd-and-forward-extensions` (`c9f78309`, 528), `integration/all-audits` (`699e183a`, 1,077), `next/0.1.15-probes` (`19119b69`, 2), `next/micro-owner-tie` (`de9e1f89`, 590); counts include each tip and overlap. `next/all-fixes`, `next/all-fixes-2` and the feedback-reviews feature **have the same tree**. Several aggregate/renderer pairs have 27–28 merge bases. A changelog line appearing on multiple heads is not multiple independent confirmations.
- `integration/all-audits` versus the feature is 936 files, +111,218/−39,126. Its own report records unresolved physics, GLSL, scrollbar and lint-runner conflicts. A retirement fix present in ancestry is absent in the final file; the comparison runner also shows merge damage. Its old evidence directory is unavailable. `next/micro-owner-tie` differs by 571 files, +45,845/−37,000. Neither tree is a safe replacement. Further reasoning: `reviews/Integration.md`.
- **Exact equivalents:** stable non-document patch comparison identified nine incoming production patches already present under other IDs, plus eight duplicate instances within the outstanding population. The pairs (incoming → already present) are `dfcab03d→cecaf9a2` shadow gradient folding, `6d46d6bc→b130c55f` layout keys, `03ccfff0→df1f0c5b` static shadow layer, `1696788f→8e51b2d8` planet example, `b5cd35c7→cba98513` transform rounding, `3e8582ef→52ebeedf` std140 arrays, `a907ca54→a303a15e` depth-pyramid ordering, `50dcf85c→8c1f6801` level sizing, `5f33df44→136ced6d` mirrored visibility. No duplicate port. Unequal patch IDs are not proof of missing behavior.

### Claim and PoC accounting

| Assessment of the historical statement against the renderer | Count |
| --- | --- |
| open: source finding / no sufficient end-to-end control | 66 |
| feature, policy or API migration; not a standalone correction | 65 |
| already present or equivalent | 55 |
| mixed / partial / divergent revision | 50 |
| open: runtime observation; branch remedy withheld | 32 |
| performance / tooling not established locally | 13 |
| candidate: scoped fix | 12 |
| not applicable or contradicted | 5 |
| different remedy; no API transplant | 3 |

The [301 normalized statements](#claim-register) were linked to 2,081 tip memberships. Compound statements were separated where conclusions differ. The **12 scoped claim IDs** are C043, C068, C071, C088, C089, C105, C109, C154, C209, C215, C253 and C262; **three alternative remedies** are C039, C207 and C208. Percentile reporting and the upstream-only voxel backport are additional findings outside that numbering. The 20 source anchors (`evidence/adaptations.tsv`) describe **15 groups of related ideas**, not 20 cherry-picks. A decision can accept one behavior but reject the rest of a commit or historical bullet.

| Evidence | What it contains |
|---|---|
| `evidence/heads.tsv` | Every frozen remote tip and tree, aliases, ancestry, assigned scope, linked claims and verdict, including 38 non-ancestor heads without a matching changelog bullet. |
| `evidence/commits.tsv` · `evidence/first-parent-paths.tsv` | Every outstanding SHA with parents, category, decision, claim or review anchors, containing heads and patch matches; the underlying path inventory. Grouped path/subject review is not a claim of one independent experiment per merge. |
| `evidence/claims.tsv` · `evidence/claim-heads.tsv` | Original wording, decision, priority correction, log references, initial reviewer passage and exact frozen tip memberships. The scope notes and this report take precedence over earlier static observations. |
| `evidence/materials.tsv` · `evidence/cases.tsv` | 289 archival records, 272 different content hashes, including 106 Rust files. Each named historical case has a source/body hash, method, result and qualification. Saved output, support files and trial patches are not fresh runs. |
| `evidence/feedback-cases.tsv` · `evidence/feedback-web.tsv` · `evidence/post-modes.tsv` | 34 native feedback assertions, one additional web assertion on two wasm configurations, and 36 post modes with their original failures and any qualified replays. |
| `evidence/gates.tsv` · `evidence/integrity.json` | Gate chronology and raw receipts; counts, archive content validation and link checks. Gates overlap and must not be summed as distinct tests. |

**Historical results are not candidate CI results.** Of 173 named audit tests, 158 reached their diagnostic endpoint or have identical-body evidence (11 such reuses; 147 direct or adapted completions), five old assertions failed and ten were excluded. The five are `samplers_are_dropped`, `optional_extensions_are_dropped`, `rebase_border_and_children`, `demotion_deadlock`, `one_bad_image_stops_all`. Examples: sampler/transform byte changes contradict oracles expecting the settings to be ignored; a child anchor now fails the root-only rule; some assertions deliberately wanted a deadlock or a total loading failure. Conversely, a diagnostic with exit zero can print wrong pixels or numbers.

The `19119b69` snapshot produced **9 passes and 25 historical failures** on native: bake 1/2, CPU 6/8, GPU 2/11 and UI 0/4 (pass/fail). The 35th distinct feedback oracle, parallel faces on wasm, failed separately in both modes. That makes **9 passed / 26 failed** when counted once per distinct feedback assertion. It is not a failure of 26 current product tests. Some oracles are wrong for this renderer, e.g. requiring a layer-zero mesh to cast, while others demonstrate actual snapshot bugs: 193/200 pending-command races, 550 wrong pixels after a failed cached frame, 28 changed pixels after a second AO encode, and a scrollbar clamp with lower bound 16 and upper bound 12. Check `reviews/Feedback.md` alongside the superseding `reviews/Picking.md`.

**Deliberately not run:** `b1_archive_fuzz`, `b2_archive_amplification`, `native_container`, `gltf_and_glb`, `obj_text`, `external_paths_stay_inside`, `sparse_count_bomb`, `mutations`, `poc_pool_repack_mixed_flat_and_dag_overruns`, `g10_pool_repack_mixed_flat_and_dag`. No hostile clients, injected Vulkan interception, unsafe pool-overrun programs, unbounded mutation/path escape or resource amplification. No credit for robustness against those inputs. Other scripts, unavailable source assets, device-only recordings and fragments are classified in the material ledger. Bounded input changes, compatibility adaptations and mathematical transcriptions are identified; they are not full-scale reproductions.

## 2. Priority: ONNX, NPU selection, neural transport and render compatibility

**Hardware boundary.** Linux x86-64, AMD Ryzen 7 5800U, Radeon Graphics on Mesa RADV RENOIR Vulkan; llvmpipe serves as a separate software Vulkan control. Rust 1.100.1, Node/wasm32 and real headless Chrome 159. No `/dev/accel` and no matching NPU or GPU inference endpoint in this runtime. The official Linux x64 ONNX Runtime 1.32.0, build `fab30a4`, enumerated **only AMD `CPUExecutionProvider`, ID 0**. Archive SHA-256 `bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503`; extracted shared library `4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc`. See `Npu/provision.log` and `Npu/devices.json`. A working Vulkan renderer does not imply a GPU ONNX provider. **No physical NPU speed, energy, accuracy or offload claim.**

There were **no outstanding non-merge commits directly changing** `tests/npu`, `crates/vela-onnx`, neural-lighting source, shared neural/weather code or `vela-hardware`. The priorities were indirect: extraction, invalidating stale results, rendering the correct target, asynchronous completion and trustworthy performance measurements. Retain `HeightFogLayer::albedo` (C016): despite the old description, both the neural sampler and GPU construction read it. No new provider, model, policy or file format was imported.

### Provider and model controls

- Frozen matrix (`Npu/control-status.tsv`) and fresh candidate matrix (`verified/feature/cli-current/status.tsv`): all 13 expected exit codes on each. Explicit unavailable NPU, GPU, missing provider and unsatisfied device options fail, not implicit CPU success. Automatic Garden, baked CPU Garden, CPU Terrain, split Garden, split Terrain and high River succeed. Excess field rate, baked split transport and unsupported Terrain ambient replacement are rejected. **Auto is contextual:** the weather CLI may select CPU; the embedded volumetric “Auto” policy below fell back to native rendering with zero model jobs.
- Provenance correction: an early release cache contained a launcher embedding the frozen archive's `CARGO_MANIFEST_DIR`. That attempt was stopped and is **not** candidate evidence. The isolated launcher build was non-fresh and pointed at the actual feature manifest. The first nested compiler invocation hit E0514 (stale 1.85.1 artifacts); separate target storage and explicit matching stable compiler/rustdoc fixed the tooling. Retain `verified/feature/cli-current/old-nested-toolchain.log`. Use the actual manifest receipt (`verified/feature/cli-current/origin.txt`), freshly prepared jobs and worker replies (`verified/feature/cli-current/live-reprepared.log`), not `verified/feature/models.log`.
- The candidate matches **37/37 normalized rows** after removing only elapsed milliseconds, not bytes or digests. Same initial Garden digest prefix `a32184b39c72b816` for auto and baked CPU. WTH1 256²: 786,432 bytes. WTS4 256²: full 1,310,720, fog 262,144, relight 786,432. River WSA4 512²: full 6,291,456, fog 1,048,576, relight 4,194,304. All six same-input slice/full comparisons had **zero differing bytes**. Changed weather, viewpoint and light exercised different data. Invalid control, forbidden light changes during fog-only, unknown update IDs and non-finite transport views were rejected. `evidence/onnx-replay.tsv`

**Measured CPU graph time, milliseconds, median / nearest-rank P95.** Two warm-ups and 20 measured worker rounds per graph, fixed inputs, output checks. The nine populations are not frame latency, transport latency or accelerator throughput.

| Scene | Full | Fog only | Relight |
| --- | --- | --- | --- |
| garden-split | 28.190 / 34.315 | 2.843 / 5.090 | 7.188 / 10.535 |
| terrain-split | 28.139 / 30.778 | 2.452 / 3.182 | 4.616 / 5.923 |
| river-high | 314.190 / 318.885 | 10.344 / 11.899 | 52.571 / 55.601 |

Sources: `evidence/ort-cpu-samples.tsv`, `evidence/ort-cpu-latency.json`, `Integration/weather_latency.py`. At these observed CPU costs, high River full inference cannot be assumed to fit a 6 Hz budget. Keep its slow and fast updates decoupled; verify actual hardware scheduling before promoting any target-frequency default.

### Real rendering and asynchronous publication

The strong Vulkan replay (`verified/feature/final/renderer.log`) compared real readbacks and worker outputs, not just initialization. `ForwardLdr` stayed native. `VisibilityPrepass`, `ForwardPlus`, `DeferredTiled`, `VisTileCompute`, `CoarseVrs`, `HybridRaster`, `TrueVisibility` and `Hybrid` each accepted CPU ONNX data and yielded RGB 226/226/226 in the uniform test. This is a controlled compatibility oracle, not equality of all scene features. On the frozen version a one-metre rebase could slip through the motion test, and the settled 16 m sample fell from 226 to 208. On the candidate, origin 0→1→16→0→1→0 withdrew the previous neural volume on the first frame of every move and subsequently restored it at 226; the cumulative rejection count went 2→7. The pause/disable control returned to native history.

- Garden explicit CPU, 24 frames: 3 submissions, 2 uploads, 0 rejected, 12 frames using inference and 12 native. Strict NPU refused as required; auto had 0 submissions, 0 uploads, all 16 native. Explicit CPU Volumetrics: 8 submissions, 7 uploads, no rejected results, 20/24 using inference. Counters labelled “accelerated” describe use of model output, **not** a physical accelerator.
- Moving shots, 112 frames each: Garden 18 fog-only + 5 full updates, 11,272,192 bytes, observed mean ORT 13.510 ms; Terrain 10 full updates, 13,107,200 bytes, 44.381 ms. These are asynchronous, mixed-load observations; not isolated speed comparisons. The separate Hybrid many-lights scene used 384×216 and 64 lights. See `verified/feature/final/scenes.tsv`, `verified/feature/final/scene-matrix.log` and `verified/feature/final/release-overview.png`.

## 3. Verified scope and reasons for not taking the larger patches

For each source anchor and the two implementations see the [integration map](#integration-map) and the archived `evidence/adaptations.tsv`. Tests below refer to the controlled input, not an engine-wide guarantee.

### Fog and lighting

1. **C088 — world altitude.** For a fixed world eye and layer at 16 m and origin Y = 0, 16, −16, 0, the old camera was at relative 16, 0, 32, 16 but the fog plane stayed at 16. The centre went 200→65→225→200; peak channel difference 160. Subtract the double-precision origin from the effective altitude after zone blending, once, before narrowing. Authored weather settings are untouched. Both GPU and software now retain a centre of 200 and zero whole-image difference in this sequence. Remove any downstream manual rebase compensation.
2. **C039 — coordinate-space lifetime.** Invalidate native history on scene or origin epoch changes. Only the NPU feature also withdraws pending/current/recovery publication rights when the epoch changes, so an already running inference cannot revive old coordinates. It does not block, translate history or free someone else's textures. A period of native rendering and a loss of one accumulation history are preferable to stale samples. The old matrix-translation proposal did not cover asynchronous jobs.
3. **C089 — finite horizon.** At zero density, distance 10⁹ gave [225,186,149], +∞ gave [197,210,221], 25,155 changed channels, peak 72. With density .02 the peak was 29 on GPU and software. The broader “large values always become black” claim was not reproduced. A shared sky distance now caps at 10⁹ and retains the lower bound 1 for NaN and negative values. Normal finite distances are unchanged. All tested extremes agreed with the cap. This is a numerical bound, not a policy for all invalid optical inputs. `reviews/Fog.md` · `Renderer/baseline.log` · `verified/feature/final/renderer.log`.
4. **C154 — stale mip bindings.** My initial reading of the baseline was wrong. The third mip-2 readback in `Renderer/baseline.log:54` is **red for a blue background**: red, green, red, white. A stricter first candidate replay failed at `verified/feature/renderer.log:58`. The same final Rust test, linked to the two pre-fix libraries, failed specifically at blue mip 2, red half-float 15360 instead of zero, exit 101 each. The renderer now follows the active HDR allocation's globally assigned generation and recreates/rebinds or retires reduction passes only when that allocation changes. Covers same-size screen swaps and HDR-only changes; does not label rebinding alone as reallocation. Both candidates pass checks at levels 0, 2, 4 on RADV and llvmpipe; the strong replay returns red, green, **blue**, white. This does not validate the C148 wholesale multi-screen fog, motion and pyramid ownership migration. `Renderer/swap-before-feature.log` · `Renderer/swap-before-master.log` · `reviews/Renderer.md`.

### Deferred GPU work and timing

- **C215/C207, C209/C208.** Dropping an encoder or finished buffer can destroy its pending map callback before submission. A drop-aware, nonblocking completion guard reports failure through the existing channels. Applied to streaming, cloud, pass, cluster, occlusion, stage timing and the feature's grid demand. Deferred timestamps track both the writing submission and the later resolve; a successful map alone is insufficient. Discarded samples do not advance the published sequence. The original eight-step fenced stream replay stayed pending with stamp 1 and length 8; both candidates cleared pending after each tick, ending at stamp 8 and length 64. A previous fixed-delay trial is not authoritative. `Streaming/stream-drained.log` · `verified/feature/stream-drained.log` · `verified/master/stream-drained.log`.
- **C068/C043/C253.** Scene-only latest timing was present (about .00532 ms) but one-shot absent. Abandoning the next frame froze sequence 1 and exhausted all four slots. The new replay produces **1,1,2,3,4,5,6**, one-shot absent only on abandonment. Four retirements previously delivered only one feedback value. Retain up to the four-slot ring in order, latest plus three earlier; feed eligible costs in order but count one display update. Four costs of 20–23 ms at a 10 ms budget yield .875 scale in one tick, last cost 23. Mark old-view results ineligible for scaling while keeping telemetry. The simulated view change previously ended at .875 even after 400 new-view ticks instead of 1.0. No unlimited event archive and no inference of submitted work from a command recording alone. `Temporal/stage_timers.log` · `Temporal/resolution_controller.log`.
- **C102, C210, C216 withheld.** The failed compute hook returned a real buffer-limit error (8 > 4); its recorded clear did not run and no overlay ran. The success control ran both. Never submit a partial application command stream on error to repair a stale pose. Completion recovery does not roll back unsubmitted uploads, poses, motion, fog, shadows or effects. A general journal needs explicit ownership and completion semantics for multiple outstanding encoders.

### Assets, diagnostics, mechanics and picking

- **C105 — solid BC7 only.** Independent `bcdec_rs` decode of 65,536 mixed solid RGBA blocks (1,048,576 pixels): all had some 1-level error before, none after. Opaque grey alpha loss 128/256→0/256. The fast encoder chooses an exactly representable Mode 5 pair for uniform colors only; the explicitly requested Mode 6 path is unchanged. All 4,099 nonuniform controls match Mode 6 bit for bit. No near-flat refitter or codec policy change. `Assets/roundtrip-old.log` · `verified/master/bc7.log`.
- **C109 — diagnostics only.** A five-line GLSL fixture reported `glsl:19:12` with generated atomics and `glsl:5:12` without them. Map generated offsets back to the author's source. Both now point to 5:12 on both trees. This does not repair side-effect semantics; see §6. `Shaders/probe_glsl.out` · `verified/feature/diagnostic-control.log`.
- **C262 — capsule inertia.** The artificial minimum on total volume broke mass fractions for very small capsules. With zero half-length, ratios to the correct sphere were .4189 at 10⁻³, .0113 at 3×10⁻⁴ and .0004 at 10⁻⁴. The existing positive radius floor suffices. Against f64 for three masses, nine radii and five half-segments: 66/135 above 1 ppm before, **0/135** on either side after. Max relative error .999581→1.6054×10⁻⁷. This is not a contact solver fix. `Physics/inertia-old.log` · `verified/master/inertia.log`.
- **Master only — voxel filtering.** Replaying the renderer's existing filter-change regression against upstream master gives false where true is required. Synchronize the world and filter before both sphere queries and skip dynamic work only when there are no dynamic blocks. Five filter combinations now pass. The feature already had this behavior through `3728df20` and `6b99fd13`. `Physics/master-voxel.log` · `verified/master/tests.log`.
- **P95.** Use nearest rank `ceil(.95 n) − 1` on nonempty sorted samples. The previous rule failed 11 of 20 lengths per implementation (e.g. two, ten and 64); now 60/60 feature, 40/40 master. Empty, median and mean retained. Garden and Terrain on both, feature `render_methods` including its NPU report caller. Compare older P95 series using a consistent definition; a higher reported percentile need not mean a slower frame. `Integration/old-p95.log` · `verified/feature/p95.log`.
- **C071 — parallel box faces only.** A ray on a parallel face produced an unordered `0 × ∞` product and returned mask 0 instead of 15. Both default wasm and SIMD failed; the present high-level raycaster already uses a scalar detour for zero components, so this is a **public primitive** bug, not proof of a scene-level miss. Order scalar/SSE planes by reciprocal sign and preserve running bounds across unordered products. NEON and wasm use target-appropriate numeric reductions. Native packet disagreements 288/576→0, emulated AArch64 384/576→0 on both builds. Ordinary finite packets: 0 discrepancies out of 8,192 on each side. Parallel packets: 3,280/8,192→0. No new layer, clipping or triangle policy. The old ARM fused grazing kernel had an actual 0-mask error; its later revision and the frozen renderer already return 15. The historical arithmetic, emulation boundary, raw inputs and the withheld scene-edge issue C120 are documented in `reviews/Picking.md` and `Arm/grazing.log`.

## 4. Gates, chronological coverage and image inspection

**Do not sum these rows.** A workspace pass preceded the late C154 binding correction and C071 ray change. The affected GPU, browser and CPU paths were then checked on each newer source. No claim of a second entire workspace run after those changes. Commands, scope and exceptions: `evidence/gates.tsv`.

| Check | New renderer | Upstream-based master |
|---|---:|---:|
| `cargo test --workspace --locked --offline --all-features --tests -j6 --no-fail-fast` | 743 passed, 0 failed, 1 ignored | 714 passed, 0 failed, 1 ignored |
| Ignored shader export, intentionally run in the browser gate | 1 passed | 1 passed |
| `cargo quick` | 174 CPU + 5 launcher passed | Not a separate gate here |
| Audio and UI doctests | 2 passed | 2 passed |
| Existing llvmpipe pixel checks | 3 passed | 3 passed |
| After C154: RADV mip checks / affected GPU callers / llvmpipe swap | 2 / 32 / 1 passed | 2 / 27 / 1 passed |
| After C154: `cargo run -p vela-web-tests` | 11 Node, 318 shaders, Chrome + host passed | 11 Node, 221 shaders, Chrome + host passed |
| After C071: all-feature `vela-engine --test cpu` | 247 passed | 229 passed |
| After C071: wasm32 `vela-web-tests --test cpu` in Node | 12 default + same 12 simd128 passed | 12 default + same 12 simd128 passed |
| After C071: `cargo run -p vela-lint`, `cargo check --lib --no-default-features`, all-feature release example build | All passed, 4 examples | All passed, 3 examples |
| Release application matrix after C154 | 10 images + 1 intentional strict refusal | 4 images |

**Browser risk retained, no relaxed threshold.** The first feature host run failed at `tests/web/src/host.html:254`: movement .06443 m vs .05 m allowed. The frozen controller at the reported ledge moved with no horizontal input when stepping and gravity were combined. Step alone or gravity alone gave zero. At 120/60/30 Hz the measured displacements were .03926/.04572/.05195 m; dt=.05 yielded .06022 m and dt=.1 yielded .09274 m. The assertion compares across settling after resume; this is a plausible independent confound, not proof that all scheduling is correct. The unchanged isolated host passed, and the next full renderer browser gates passed. Retain the original failure (`verified/feature/web.log`), frozen ledge control (`Web/landing.log`) and unchanged isolated pass (`verified/feature/web-isolated-host.log`). Recommendation: sample at a stable floor with zero velocity and independently assert hidden tick count and input cancellation; do not simply increase the allowance.

The post-C154 host ran at 60 fps. Feature/master respectively: 379/381 pipelines, device restored in 134/177 ms and browser GPU process in 1,128/1,137 ms. Reported wasm memory after four courts 12.0/16.1 MiB, no further growth measured after twelve. The 602×401 recovery images changed 320/310 pixels, peak channel error 20/16, mean .00361/.00328 on the 0–255 scale, same result after each recovery. These are functional recovery checks, not proof of a universal memory bound. The wasm lint stage also printed nonfatal warnings, including thread-related, `Arc`, drop and some master-only unused-code diagnostics. See `verified/feature/final/web.log`, `verified/master/final/web.log`, `evidence/browser-recovery-final.tsv` and the contact sheets for feature (`verified/feature/final/browser-overview.png`) and master (`verified/master/final/browser-overview.png`).

**Release images.** Visually inspected the rebuilt application sheets for feature (`verified/feature/final/release-overview.png`) and master (`verified/master/final/release-overview.png`). Matched 1280×720 feature captures versus the original renderer, absolute per-channel difference in byte levels, averaged over RGB; changed-pixel count means any lane changed:

| Scene | Mean / 255 | Peak / 255 | Changed pixels |
| --- | --- | --- | --- |
| garden-auto | 0.074502 | 52 | 120,127 |
| garden-native | 0.037719 | 57 | 66,287 |
| terrain-native | 0.000000 | 0 | 0 |
| moving-garden | 0.002485 | 2 | 6,754 |
| moving-terrain | 0.227527 | 3 | 389,716 |

Numeric receipt (`verified/feature/final/image-difference.json`). Animated and worker-driven captures depend on timing and update completion. They are evidence of rendered output, not a promise of identical animation. The explicit CPU Garden baseline had 16 frames and the candidate 24, so those are not treated as a valid pixel pair. Exact equality comes from the controlled origin, mip and tensor slice tests, not from comparing unrelated live scenes.

## 5. Performance acceptance and limitations

**Decision:** the controlled comparisons did not identify a material slowdown on the tested machine. Garden's warmed GPU differences were −0.32% / −0.09% (feature/master); the matched steady Volumetrics GPU differences were +0.43% / −0.03%. All four are within the measured noise. There is no evidence of a frame-rate win here. The performance argument for retaining the corrections is their demonstrated correctness benefit, the lack of a detectable regression in these workloads, and two useful kernel improvements. Results do not certify all frame tails, vendor drivers, NPU execution or different machines.

### Required application runner

Ran `cargo run --locked --offline -p vela-compare -- --base <frozen-sha> --seconds 28 --frames 48 --jobs 5 <demo>` for each side and demo. Compared the feature to `11cb40e8`, master to `d586864f`, not master to the renderer. Confirmed reference SHA-256s against immutable release artifacts and checked the working binaries through the run. GPU jobs were serialized. No repository benchmark records were saved, no inactive load was simulated, no runner or threshold was edited. Raw final runner log (`Integration/quiet.log`) and identity and pre-window driver (`Integration/quiet.py`); every raw run and pre-load window is listed in the gate ledger.

| Build / scene | Pairs | GPU ms (base → adjusted) | Paired change | Noise | External GPU activity reported |
|---|---:|---:|---:|---:|---:|
| Feature Garden | 8 | 33.150 → 32.815 | −1.0% | 1.9% | 19% |
| Master Garden | 8 | 33.000 → 33.070 | +0.2% | 2.1% | 16% |
| Feature Volumetrics | 10 | 13.690 → 13.400 | −2.1% | 6.2% | 17% |
| Master Volumetrics | 10 | 13.995 → 13.670 | −2.3% | 8.8% | 14% |

**All four exited zero and all four explicitly said unreliable.** It is a last-reported-frame test; its two Garden CPU noise estimates were 28.3% and 25.4%. Volumetrics GPU estimates exceeded the 5% noise threshold. The separate earlier pre-C154 results were also affected: Garden +.3% / +.5%, Volumetrics −3.3% / −2.9%. See `verified/feature/compare.log` and `verified/master/compare.log`. An exit code alone was not used as performance proof.

### Independent controls: fixed pair counts, all observations retained

`Base` is the median of the old run statistic. `Base + paired ∆` adds the median of candidate-minus-reference pair differences to it; it is **not** an independent median. Noise is the comparison runner's `3 × 1.858 × MAD(paired differences) / sqrt(n)`, expressed relative to base. Compare the difference to the greater of 1% and this estimate; the runner also requires >.1 ms for CPU regressions. Noise over 5% is inconclusive. Interleaving mitigates slow external changes; the estimate is not a formal confidence interval and cannot eliminate systematic load. No outlier removal or repeat-until-pass selection.

**Warmed releases.** One setup pair, then 16 alternating AB/BA pairs per tree and scenario at 1280×720. Garden uses the shipped `--benchmark --single --no-hud` path with 12 warm-up and 24 measured frames; use the emitted p50 CPU/GPU/wall metrics, not the edited P95. Volumetrics uses preset six, post off, 16 warm-up then 32 fresh synchronous timings, mean of each run. Feature exposes this directly; the older application only printed its last sample, so a separate measurement-only copy of that stock loop accumulated 32 distinct sequence values and was linked identically to the old and new optimized libraries. No full preset sweep. 136 process transcripts and the hash of each program are retained. The following preserves even the highly variable whole-process Volumetrics observations, including master's GPU noise above 10%. The feature Garden CPU change is +.023 ms, below noise and the .1 ms gate.

| Tree | Scene | Method | Metric | Pairs | Base ms | Base + paired ∆ ms | ∆ % | Noise % | Slower pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| feature | garden | warmed | gpu | 16 | 33.2720 | 33.1660 | -0.32 | 0.70 | 7 |
| feature | garden | warmed | cpu | 16 | 2.0905 | 2.1135 | +1.10 | 2.53 | 10 |
| feature | garden | warmed | wall | 16 | 37.8330 | 37.7615 | -0.19 | 0.85 | 6 |
| feature | volumetrics | warmed | gpu | 16 | 15.4365 | 15.3510 | -0.55 | 4.87 | 7 |
| feature | volumetrics | warmed | wall | 16 | 18.2230 | 18.2050 | -0.10 | 5.93 | 7 |
| feature | volumetrics | warmed | froxel | 16 | 1.2440 | 1.2350 | -0.72 | 2.80 | 7 |
| master | garden | warmed | gpu | 16 | 33.1635 | 33.1345 | -0.09 | 0.79 | 7 |
| master | garden | warmed | cpu | 16 | 2.1450 | 2.1210 | -1.12 | 4.61 | 7 |
| master | garden | warmed | wall | 16 | 37.8065 | 37.7890 | -0.05 | 0.41 | 7 |
| master | volumetrics | warmed | gpu | 16 | 15.2675 | 15.2640 | -0.02 | 10.25 | 8 |
| master | volumetrics | warmed | wall | 16 | 17.9280 | 17.9215 | -0.04 | 9.16 | 8 |
| master | volumetrics | warmed | froxel | 16 | 1.2425 | 1.2495 | +0.56 | 3.87 | 8 |

**Resident Volumetrics.** To separate process startup and changing clocks from actual rendering, two instances were initialized once and kept alive. Only one received permission to draw at a time. A barrier before each block is outside the measured region. The frame goes through the same scene step, render, fence and timing poll. A scoped observer buffered seven fresh samples before printing, with no output inside their timing intervals. Both versions render identical frame indices and a native 1280×720 combined-fog preset; no neural throughput assumption. Per version: four setup blocks plus 24 measured blocks, 7 frames each, 196 distinct `sample_seq` values and **784 frames across both trees and versions**, all recorded. Alternate which version goes first per block; use the median of seven frames, not a cross-frame average or a best-case result. This measures sustained frame cost, not process startup. Pre-run background activity was still present (feature median 18%, master 24.5%).

| Tree | Scene | Method | Metric | Pairs | Base ms | Base + paired ∆ ms | ∆ % | Noise % | Slower pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| feature | volumetrics | resident | gpu | 24 | 11.4663 | 11.5161 | +0.43 | 0.91 | 17 |
| feature | volumetrics | resident | froxel | 24 | 1.0402 | 1.0391 | -0.11 | 1.74 | 11 |
| feature | volumetrics | resident | wall | 24 | 14.0393 | 14.1558 | +0.83 | 1.51 | 16 |
| master | volumetrics | resident | gpu | 24 | 11.4962 | 11.4924 | -0.03 | 0.76 | 12 |
| master | volumetrics | resident | froxel | 24 | 1.0439 | 1.0477 | +0.36 | 2.11 | 16 |
| master | volumetrics | resident | wall | 24 | 13.9715 | 13.9823 | +0.08 | 1.61 | 13 |

The feature candidate took more GPU time in 17/24 resident blocks, but the paired effect was about +.050 ms and smaller than both the noise estimate and the runner's 1% floor. Other estimators had the opposite sign. Master changed by about −.004 ms. No assertion that the two builds are exactly equal or that differences below those thresholds cannot exist. For a release-wide bound including tail latency, repeat on a dedicated idle GPU and extend to the actual NPU provider. Measurement-only sources, build fingerprints, per-block ordering, every positive and negative pair and raw frame values: `evidence/release-paired.tsv`, `Integration/warmed.py`, `Integration/meter_build.py`, `Integration/resident.py`, `Integration/resident-build.log`, feature observer delta (`evidence/resident/feature-observer.diff`), master observer delta (`evidence/resident/master-observer.diff`).

### Isolated kernels

**BC7, ns per 96² image, CPU affinity 6.** Two warm-up pairs, 16 alternating measured pairs, 17 internal samples × 8 encodes. Candidate feature and master produced the same benchmark binary digest `f39f8d3b9b41c2169d8b2d0fc7aa8ec87d840ac0af1d30172f4b8113b1d04cce`. Here the statistic is median **pair percentage** with its MAD in percentage points; not the noise metric above.

| Image class | Base median ns | Candidate median ns | Paired % | MAD, pp | Slower pairs |
| --- | --- | --- | --- | --- | --- |
| uniform | 71,638.5 | 15,229.0 | -78.95 | 0.523 | 0 |
| noisy | 183,667.0 | 158,128.0 | -13.90 | 1.358 | 0 |
| patches | 71,845.0 | 15,373.0 | -78.68 | 1.148 | 0 |

The mixed/noisy result describes this binary and dataset, not a claim that every nonsolid block got faster. Output equality was judged separately. `evidence/bc7-paired.json` · `evidence/bc7-samples.tsv`.

**x86-64 ray tests, ns per call**, frozen functions versus optimized production library, CPU 6, two warm-up pairs and 20 measured pairs. Each scalar sample had 131,072 calls; each packet sample 98,304. Packet numbers are for four boxes per call.

| Tree | Class | Base ns | Base + paired ∆ ns | ∆ % | Noise % |
| --- | --- | --- | --- | --- | --- |
| feature | scalar | 2.2346 | 2.2213 | -0.60 | 2.41 |
| feature | finite packet | 3.5279 | 3.1375 | -11.07 | 2.03 |
| feature | parallel packet | 3.5565 | 3.1376 | -11.78 | 1.15 |
| master | scalar | 1.5937 | 1.5115 | -5.16 | 2.38 |
| master | finite packet | 3.5873 | 3.1987 | -10.83 | 1.58 |
| master | parallel packet | 3.6109 | 3.1828 | -11.86 | 0.91 |

Ordinary finite packets are the most useful performance comparison because both sides agree. Parallel rays also stop losing hits, so their timing difference is secondary. The feature scalar result is within noise. No extrapolation from emulated ARM to hardware speed. `evidence/ray-paired.tsv`.

## 6. Findings held out of production and decisions still needed

The following are **not fixed by the new commits**. The numbered claim and material ledgers give the individual decision on every revision and assertion. These are the highest-value follow-ups, not a request to merge the corresponding branch stack.

### P0 — protect model publication and correctness

1. **Physical NPU gate.** Which vendor endpoint, exact driver/runtime and operator-partition policy must ship? Require a run with the named provider, no CPU substitution for required nodes, a provider placement trace, strict negative controls, a CPU reference with agreed FP16 tolerances and same-camera rendered samples. Check provider loss, dropped frames, rapid weather changes, small and large rebases while work is in flight, scene replacement, split/full deadline misses, repeated start/stop and recovery. Report queue, graph, transfer, upload, end-to-end p50/p95, frame impact, power and thermal steady state separately. Current evidence proves the software path, not device residency. A machine with a supported EP and actual NPU is necessary. Apple Neural Engine, Mali-G77 r38p1, iPhone 12 mini and physical ARM performance remain untested.
2. **Shader meaning, not just acceptance.** Actual GLSL side-effect oracles for three cases wanted `[2,1]`, `[0,0]`, `[1,0]` and observed `[3,2]`, `[0,1]`, `[1,1]`. A TSL pre-assignment `Var::get` expected 5 but yielded 9. C135/C136 classify whether the final candidate revisions actually supplied an advertised rewrite; they do not dismiss these defects. Specify when a TSL node is an immutable snapshot and whether unsupported GLSL expressions must be lowered once or rejected with source positions. Require typed side-effect tests across branches, short-circuiting and loops, and actual emitted shader readbacks. Do not revive a broad syntax rewrite or change rejection policy silently. `glsl:5:12` is a separate diagnostic repair. `runs/glsl_bounded.log` · `runs/tsl_bounded.log` · `reviews/Shaders.md`.
3. **Transactional submission.** What promises must an encoder-level API make when the caller never submits, submits out of order, or has several encoders open? A failed frame can affect held skins, shadow caches, previous transforms and object publication. Preserve the no-submit-on-error rule. Add monotonic submission tickets and explicit publish/discard ownership only after same-frame, delayed, multiple-in-flight, abandoned, lost-device and next-view oracles agree. Start with held-skin and command-buffer cancellation; do not bundle the multi-screen ownership migration. Generations colliding in two unrelated pools or pyramids (C156) alone are not wrong-bind proof. Destruction proposals C155/C179 need delayed-use and browser memory tests; never destroy caller-owned neural views.
4. **Streaming and asset independence.** C150: a broken 64-byte page allowed two healthy slots but zero active rows over 11 frames. What is the contract for per-page isolation, retry, failed-region substitution and eviction? Prove partial success, no repeated downloads and hard memory bounds across scene switches before adopting the proposed loader. One corrupt asset must not silently turn a recovery optimization into unbounded work. Separate the proven cancellation fix from a residency API replacement. `reviews/Streaming.md` · `reviews/Assets.md`.

### P1 — reproducible functional issues needing a narrower policy or oracle

- **Physics** C263/C264/C288: the first historical floor test used downward winding and missed the intended patch of ground. Corrected centred, upward-wound fixture (`Physics/corrected.log`) supersedes that portion of `reviews/Simulation.md`. At 30 Hz after 6.6 s a body expected near .05 reached −.07732 on a box and −.07399 on a triangle. In the two-link trial 12/16 dropped below the floor. C260 damping depends on radius. Require time-step sweeps, resting energy limits, contact/CCD consistency and link-count cost before changing integration or damping. C125 shared-edge ray trial: 639/4,000 misses of both faces; C126 winding is distinct. Don't infer that the capsule tensor repair fixes contacts.
- **Picking and precision** C120: on the tested 64×32 sphere, `RenderList::pick` missed 1 and hit the far side 3/200 times; `Raycaster::intersect_scene` made no wrong picks in that particular series. A separate instanced test lost 2 of 8,860 expected hits at 8,000 units. Projection error reached about 29.85 px at 10⁶ while 120,000 bounded culling controls showed no wrong cull/draw. Specify edge/tie, far-distance and barycentric tolerances against a higher-precision reference. Do not use C071 as proof of a general mesh-picking repair. `runs/pick-current.log`.
- **Audio:** pause/resume steps up to .5, routing jumps to 1, rebasing Doppler 1→.25, attenuation .1→.0019157, and only 3/16 bindings updated under queue pressure. The proposed `cae43db1` bundle relies on `large_world::shifted` and `Scene::is_anchored` from `b996ca05` and bundled API changes. Decide coalescing/backpressure and coordinate ownership first. Test stationary rebases independently of real source motion, saturation, fade discontinuities and the realtime callback budget. `reviews/Audio.md`.
- **Animation:** P1, 12,600 vertices, peak current/previous position error 5.7×10⁻⁷/6.6×10⁻⁷, no normal angle difference. P2/P2b held poses survived growth. P3 showed 1,296/65,536 stale shadow pixels on one frame and none settled. P4 had 676 drawn and 676 picked with zero overlap: bind-pose picking is not animated picking. Seven envelope cases (~3M vertices) yielded no outside vertices. P5 was actually 20 actors × 256 vertices × 32 bones, despite a stale 1,000 label; .51/.22 ms prototypes vs 1.31 ms CPU encode + submit are not a complete GPU/palette/culling proof. Choose exact posed collision vs a budgeted proxy and measure held, remapped and in-flight poses. `reviews/Animation.md`.
- **Browser and UI:** separate the ledge fall from hidden input, replicate small scrollbar geometry for empty/minimal viewports against the latest widgets, and define pointer/keyboard cancellation across blur, focus, device and process loss. All-feature stage demand of 28 sampled textures can exceed the guaranteed WebGPU minimum of 16. Chrome acceptance here does not prove a minimum-limit device. Test reduced materials with explicit adapter limits and fail capability negotiation before constructing an incompatible layout. `reviews/Browser.md`.

### P2 — rendering quality, tradeoffs and unsupported performance claims

- **Fog, direct light and histories.** C079 already filters visibility before truncation: 257 behind the camera plus one visible produced one extracted volume. A useful proposal is a visible-overflow counter instead. C090's non-finite diagnostic involved invalid phase settings, not a reason to silently rewrite all authored fields. C106 primary beam attenuation .1968→.0417 (ratio .212) is real; use separate water, liquid, crawler and decal HDR comparisons. C229 unjittered history is already present via `3c570ed6`. The two resize directions gave MAE .06036 and .04847 per byte channel, peaks 37 and 3, but unequal prior history lengths preclude attributing every difference to a resize defect. Verify matched histories, camera cuts, disabled fog, origin epochs and stale worker completions together.
- **Shadows, caches and clouds.** Eight bounded light-grid combinations (160×90/320×180, radii 20/60, lights 8/32, 8 Ki vs 1 Mi entries) showed no wrong or black pixels. Seven finished before the time cap; the remaining one ran separately. This is not a 4K stress result. Four removed-light frames were zero after .7749. A white furnace reached minimum .9995, N1 settled at 0/230,400 wrong, N2 three controls clean, N3 0–2 rebuilds in 1,200 frames. The N5 78% penumbra plateau at 60 m/.021 rad remains a quality question. `classify` expected 4/4 initial cache hits without establishing confirmation conditions. A zero-sample timing trace is not 0 ms: the corrected lit replay obtained ten samples each, medians .015/.016 ms, not a ranking. Cloud equal-depth ownership survived 240 trials per tested ordering/configuration at 7, 8 and 16 on RADV; `(0,0)` color counters cannot establish motion/color parity. Keep alternate-device and repeated-owner image oracles. `reviews/Shadows.md` · `reviews/Clouds.md` · `runs/scaled/litsettle.n3b_settle_gpu_cost.log`.
- **Temporal/post.** For 31 ordinary modes, 23 initially finished, six hit stale source anchors and two timed out. The six (`silhouette`, `upscale`, `exposure-scale`, `disocclusion`, `real-motion`, `taa-bias`) and two (`fog-history`, `meter-variants`) have separate adapted/bounded replays, not an erasure of those failures. Plus four cost modes and `spirv` = 36. Current silhouette 23.71 dB last, 24.19 average, .0155 instability. Fog at 192×108: four modes each 63/63 accepted, 46.92–49.27 dB. At 240 Hz meter .9902 vs 1.0 RGBA32F. A rounding diagnostic at feedback .98, level .71, noise .3 gave −.9945% vs −.0029%; require convergence, scrolling, noise and GPU-cost controls. Old `resolve-cost` replacement anchor obsolete; 256×144 current-only median .778 ms, two dispatches. TAA 154.4 vs 155.8 μs is not justification for a rewrite. The raw SPIR-V process printed unresolved override errors despite exit zero; both specialized paths compiled six entries. `evidence/post-modes.tsv` · `Temporal/spirv_forward.log` · `reviews/Temporal.md`.
- **Geometry and residency.** 600 cost comparisons did not undercharge, 44 cuts per case did not crack, 160,801 welded positions agreed with serial, and 300 eyes did not exceed the tested bound. A 4.5M-triangle fixture used no duplicate base vertex/index stream but a 114.75 MiB DAG. Some checks used 64² instead of 1500² and Vela alone where `.clod` was absent. Slat area fell to 71.6% then 8.7%; the proposed quality correction also raises triangle counts. 400,000 frustum-box tests agree between scalar/SSE2/AVX2, while an older culling formula differed 992 times. This is separate from ray-box packets. Constructed billion-triangle sums can overflow or saturate; a widened counter alone does not repair invalid prefix arithmetic. Establish the valid encoding limits, external-input rejection policy and an actual representable failing workload. A 32,767 stamp-wrap transcription is not live streamer proof. Residency: 16,000 random and 400×300 fixed frames without over-budget or unsettled rounds. `reviews/Geometry.md`.
- **Scene, workers and benchmark discipline.** 880 table comparisons without differences, bounded races matched and 24 threaded controls agreed. SIMD parity differed in NaN payloads (17,715/120,000); scalar boundary tails missed 12/3,000 vs zero in the SIMD body. Define the finite-input contract and add differential oracles before replacement. Helper work affected admission (11/1,000 alone vs 1,000/1,000 with unrelated work; real tiny job 403/2,000 vs 2,000/2,000); short-job starvation was not reproduced. CO-4 historical prototypes refreshed 2 instead of 256 rows, test-profile medians 56 vs 350 μs. The 256-reader fixture itself removed 67 of 64 bullets and panicked. With 512, both unchanged readers modes passed all five controls. No full-scale production speed claim: preserve ordering, stale-handle and dense-reader checks. `reviews/Core.md` · `evidence/Performance.md` · `runs/scaled/ab.readers.log` · `runs/scaled/ab.readers-512-rest0.log` · `runs/scaled/ab.readers-512-rest1.log`.
- **Shader diagnostics versus runnable backends.** 35 exported WGSL modules / 138 entries. Direct reduced and expanded walkers reported 91/255 issues including unspecialized overrides and unsupported ES paths, not 255 demonstrated Vulkan failures. Seven actual node/material settings had maximum 0–1/255 and zero pixels beyond 2/255. The historical numerical BRDF/horizon/GTAO/visibility transcriptions are support evidence, not new-renderer pixels. `runs/shader-node_parity.log`.

**Priority order after this review:** get a vendor-backed NPU receipt, isolate shader evaluation semantics, define publication/discard and partial-loading contracts, then address confirmed gameplay and camera issues with ownership and precision controls. Keep feature experiments, broad API migrations and device-specific speed claims outside a fixes-only merge.

## 7. Reading the evidence and reproducing safe controls

1. The authoritative decision unit is a **behavior on the stated source**, not a branch title. Use the [branch inventory](#branch-inventory) to match a frozen head to its claim IDs, then the [revision decisions](#revision-decisions) to inspect individual revisions. The archive uses `heads.tsv`, `commits.tsv` and `claim-heads.tsv` for the full keys. `adaptations.tsv` maps the accepted subsets and the distinction between master and the renderer. A status of “candidate” in a frozen review ledger means the subset identified there, now included **only** as described in §3 and the promotion receipt. An initial reviewer limitation remains part of the record even when a later signed-off control supplies the missing evidence.
2. Compare the failure log to the identified control on the same input. Important supersessions: C154 blue readback over first interpretation, fresh launcher over cached package path, centred upward triangle over original winding, fenced completion over fixed-delay streaming, the lit timing run over zero timestamps, specialized SPIR-V over an exit code, and Node/QEMU over the early static-only picking note. Source-consistent numeric examples and synthetic models do not establish live visibility or hardware cost. The last result is not automatically the most favourable or most authoritative.
3. The normal regressions are in the new commits. Useful focused checks: `cargo test --locked --all-features -p vela-engine --test cpu`, `cargo test --locked --all-features -p vela-engine --test gpu swapping_screens_updates_both_hdr_mip_passes`, `cargo test --locked --all-features -p vela-engine --test gpu abandoned_timestamps_do_not_stall_or_contaminate_the_next_view`, and `cargo test --locked --all-features -p vela-physics --test queries`. For GPU checks set `VELA_REQUIRE_GPU=1` and use an actual supported adapter. For Node use `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner` and the `wasm32-unknown-unknown` target, with and without `-Ctarget-feature=+simd128`. `cargo run -p vela-web-tests` is the separate live Chrome gate. The original cached packages were available for `--offline` here; a new environment must provision its own dependencies.
4. Before timing, isolate reference and test build directories. For model work point `ORT_DYLIB_PATH` at the verified local library and check the enumerated endpoint rather than assuming one from the GPU name. Never reuse a launcher compiled with a different source manifest for candidate evidence. For comparison record the exact executable identity, build flags, warm-up and fresh-sample count, idle load and all pairs. Use a dedicated machine to quantify less than the noise floor here. No archived or generated review file is required for ordinary engine builds.

**Integrity of the original archive:** 289 archival records checked against SHA-256, 272 distinct contents. 1,902 distinct primary ledger citation strings checked for nonempty targets and valid line selectors where present. A file-existence check is not a runtime pass. The release series were independently recomputed from their rows; all 136 warmed process logs were present and each resident sequence supplied 196 fresh frames. Ledger audit (`evidence/integrity.json`) · Hashes of the review tables (`evidence/table-sha256.tsv`).

## Integration map

The rows describe the part that survived review, not approval of the original revision. Branch names establish provenance, not exclusivity. `P95` is the statistics correction; `VOXEL` is the filter synchronization backport.

| Incoming revision | Review anchor | Finding | Selected scope | Feature | Master |
| --- | --- | --- | --- | --- | --- |
| `819db767a156` | `next/all-fixes-2` | C039 | Replace history translation by native epoch invalidation; also reject ONNX outputs from the previous epoch on feature only. | current renderer; ONNX epoch only here | native epoch only; no ONNX here |
| `b37396184242` | `next/all-fixes-2` | C043 | Reject in-flight and retired samples belonging to a previous view. | adapted | adapted |
| `2c973c2ae0b0` | `next/all-fixes-2` | C068 | Scene duration published when post processing is absent. | adapted | adapted |
| `9367fa5ab00d` | `next/all-fixes-2` | C071 | Only the wasm ordered slab fold and an ordinary public mask regression; no selection of the preceding triangle/FMA or DAG work. | adapted | adapted |
| `0ebdb874d9c0` | `next/all-fixes-2` | C071 | Only the numeric NEON slab reductions. Scalar and SSE2 use independently measured sign ordering; reject the aggregate and later FMA regression. | adapted | adapted |
| `6b49f414bbad` | `next/all-fixes-2` | C088 | World altitude after zone blending, not a change to authored values. | adapted | adapted |
| `3477d935405f` | `next/all-fixes-2` | C089 | Bound infinite/large sky distances in software and GPU; not a general invalid-input policy. | adapted | adapted |
| `d2b6cc620866` | `next/all-fixes-2` | C105 | Exact uniform BC7 front door only; no distribution change to non-uniform blocks. | adapted | adapted |
| `a48dbf2aca07` | `fix/bc7-flat-blocks` | C105 | Parallel lineage of the BC7 proposal, not a second fitter. | adapted | adapted |
| `e598d32cc800` | `next/all-fixes-2` | C109 | User diagnostic coordinates after generated declarations; no language semantics change. | adapted | adapted |
| `e632143e5146` | `fix/two-targets` | C154 | Rebind resolver and mip reductions for the active HDR generation on same-size screen swap, without C148 ownership migration. | adapted | adapted |
| `9d58b98847f2` | `fix/unsent-frame` | C209 C208 | Statistics/timer drop recovery preserving channels; also grid demand on feature. | adapted | adapted |
| `8f9805c3a14d` | `fix/unsent-frame` | C215 C207 | Map cancellation recovery, not the Readback replacement API. | adapted | adapted |
| `e5c4bb6b7136` | `next/all-audits` | C253 | Consume a burst in order; count ONE displayed frame. | adapted | adapted |
| `eca715dfd10a` | `fix/lost-gpu-times` | C253 | Same timing objective; current-view bounded backlog, no unbounded drain. | adapted | adapted |
| `704d55cb5664` | `next/all-audits` | C262 | Do not clamp total volume after already flooring the radius. | adapted | adapted |
| `680f58085851` | `fix/ragdoll-links` | C262 | Duplicate lineage of capsule mass fix; one implementation only. | adapted | adapted |
| `b89a7c66f356` | `next/all-audits` | P95 | Nearest-rank P95 in Garden and Terrain plus render_methods on feature. | adapted | Garden and Terrain only |
| `9e1fe3eb5044` | `fix/culling-fog-nan; fix/taa-motion-with-guard` | P95 | Equivalent percentile correction; applied once per implementation. | adapted | Garden and Terrain only |
| `1ef577f7c3d5` | `next/all-audits` | VOXEL | Master only: synchronize packed sphere/support queries when the filter changes; feature already corrected. | already present | adapted |

<details>
<summary>Exact source paths in the two correction commits — 33 on feature, 32 on master</summary>

File links resolve against the feature checkout. “Yes” means the correction touched that path, not that both trees have identical code. The report itself is not counted.

| File | Feature | Master |
| --- | --- | --- |
| [crates/vela-lighting/src/gpu.rs](crates/vela-lighting/src/gpu.rs) | yes | yes |
| [crates/vela-lighting/src/gpu_cull_dag.rs](crates/vela-lighting/src/gpu_cull_dag.rs) | yes | yes |
| [crates/vela-lighting/src/gpu_grid_demand.rs](crates/vela-lighting/src/gpu_grid_demand.rs) | yes | — |
| [crates/vela-lighting/src/gpu_occlusion.rs](crates/vela-lighting/src/gpu_occlusion.rs) | yes | yes |
| [crates/vela-lighting/src/gpu_rebind.rs](crates/vela-lighting/src/gpu_rebind.rs) | yes | yes |
| [crates/vela-lighting/src/gpu_timers.rs](crates/vela-lighting/src/gpu_timers.rs) | yes | yes |
| [crates/vela-lighting/src/gpu_volumetric.rs](crates/vela-lighting/src/gpu_volumetric.rs) | yes | yes |
| [crates/vela-lighting/src/volumetric.rs](crates/vela-lighting/src/volumetric.rs) | yes | yes |
| [crates/vela-lighting/src/volumetric_layouts.rs](crates/vela-lighting/src/volumetric_layouts.rs) | yes | yes |
| [crates/vela-physics/src/articulated/spatial.rs](crates/vela-physics/src/articulated/spatial.rs) | yes | yes |
| `crates/vela-physics/src/voxel_cache/mod.rs` | — | yes |
| [crates/vela-physics/tests/queries.rs](crates/vela-physics/tests/queries.rs) | yes | yes |
| `crates/vela-physics/tests/suite/voxel_filter.rs` | — | yes |
| [crates/vela-post/src/resolution.rs](crates/vela-post/src/resolution.rs) | yes | yes |
| [crates/vela-shader/src/glsl.rs](crates/vela-shader/src/glsl.rs) | yes | yes |
| [crates/vela-shader/src/wgpu_ext.rs](crates/vela-shader/src/wgpu_ext.rs) | yes | yes |
| [crates/vela-texture/src/encode.rs](crates/vela-texture/src/encode.rs) | yes | yes |
| [examples/garden_sim/bench.rs](examples/garden_sim/bench.rs) | yes | yes |
| [examples/render_methods/metrics.rs](examples/render_methods/metrics.rs) | yes | — |
| [examples/terrain_sim/bench.rs](examples/terrain_sim/bench.rs) | yes | yes |
| [src/gpu_cloud.rs](src/gpu_cloud.rs) | yes | yes |
| [src/gpu_stats.rs](src/gpu_stats.rs) | yes | yes |
| [src/lighting.rs](src/lighting.rs) | yes | yes |
| [src/lighting/neural/transport.rs](src/lighting/neural/transport.rs) | yes | — |
| [src/lighting_motion.rs](src/lighting_motion.rs) | yes | yes |
| [src/lighting_volumetrics.rs](src/lighting_volumetrics.rs) | yes | yes |
| [src/simd_volumetric.rs](src/simd_volumetric.rs) | yes | yes |
| [src/streaming.rs](src/streaming.rs) | yes | yes |
| [src/view_pick.rs](src/view_pick.rs) | yes | yes |
| [tests/cpu/glsl_words.rs](tests/cpu/glsl_words.rs) | yes | yes |
| [tests/cpu/regressions.rs](tests/cpu/regressions.rs) | yes | yes |
| [tests/cpu/software_fog_transport.rs](tests/cpu/software_fog_transport.rs) | yes | yes |
| [tests/gpu/fog_gpu_intervals.rs](tests/gpu/fog_gpu_intervals.rs) | yes | yes |
| [tests/gpu/post.rs](tests/gpu/post.rs) | yes | yes |
| [tests/web/tests/cpu.rs](tests/web/tests/cpu.rs) | yes | yes |

</details>

[Back to the decision](#decision)

## Claim register

All 301 normalized statements are grouped by subject. **Block quotes are historical claims, not assertions by this report.** In particular, “now” in a quotation refers to its source branch, not to the version you are reading. The bold verdict above each quote applies to the frozen renderer. Where a statement combines several promises, the scope note and §3 specify which subset actually changed. “Source only” and “Mixed” are not passes.

| Label | Assessment against `11cb40e8` | Disposition |
| --- | --- | --- |
| Source only | open: source finding / no sufficient end-to-end control | Withhold branch change; see the specific evidence and outstanding qualification. |
| Design change | feature, policy or API migration; not a standalone correction | Do not import a new feature, default or public migration as a bug fix. |
| Present | already present or equivalent | Retain the existing implementation. No duplicate port. |
| Mixed | mixed / partial / divergent revision | Separate the subclaims. No wholesale port. |
| Observed, withheld | open: runtime observation; branch remedy withheld | Withhold branch change; see the specific evidence and outstanding qualification. |
| Unverified performance or tooling | performance / tooling not established locally | No transfer on historical measurements alone. |
| Scoped fix | candidate: scoped fix | Only the subset in the integration map was used. |
| Not applicable or contradicted | not applicable or contradicted | Reject against the current renderer/contract. |
| Alternative fix | different remedy; no API transplant | A narrower alternative was used; the original API change was not. |

<details>
<summary>Animation — 20 claims</summary>

**C001 · Design change**

> V5 clips now report observed vertex speed and, for continuous grids, a conservative SLERP speed bound. Pose reuse requires an explicit phase proof and stays off by default.

**C002 · Design change**

> Enable `vela-animation/streaming` to read V5 clips through a host range source. Playback holds the last local pose while the next block loads.

**C003 · Design change**

> Animation baking measures error against supplied samples and their interpolation. Set `input_kind` to `keys` for authored keys, `samples` for automatic rate selection or `sparse` to report missed motion.

**C004 · Design change**

> `vela-bake animation --input scene.json --output motion.vanim` accepts evaluated local poses, skins and morphs with the `vanim` feature. The tool input guide (`crates/vela-bake/animation-input.md` on the historical branch) covers shared rigs, clip-only output and per-joint attachment lengths.

**C005 · Design change**

> The optional `vanim` feature of `vela-bake` writes V5 clips directly from dense poses and morph weights. It checks maximum and RMS vertex errors and preserves unweighted joints and their ancestors by default. Attachment errors use the same millimetre budgets after the full transform chain. Inspect `Baked.constant_channels` for motion stored as a single value.

**C006 · Design change**

> With `vela-animation`'s `archive` feature, `archive::v5::Archive::read` opens V1–V5. V5 can load one pose page at a time and rejects dropped channels by default. Existing `AnimationAsset` readers and writers keep their V1–V4 behavior.

**C009 · Unverified performance or tooling**

> On aarch64, animation quaternion interpolation (`slerp4`, pose blending), GPU skinning bone-row packing, frustum plane extraction, cloud culling and EPOS-14 sphere bounds use NEON register transposes and deinterleaved loads instead of memory-bound transposes or scalar gathers, keeping bit-identical results.

**C010 · Design change**

> `AnimationClip::compile` builds a self-contained `CompiledClip` that deduplicates shared keyframe timelines, packs constant channels, and interleaves 4-track linear rotation batches so repeated pose sampling skips per-track interval searches without caching mutable state inside `AnimationClip`. `slerp4_raw` normalizes and interpolates four quaternion pairs with exact IEEE-754 operations across x86 and aarch64.

**C034 · Design change**

> `gpu::skinning::SkinBatch` packs poses for all active instances sharing a `SkinMesh` into one storage buffer with a descriptor table and skins each chunk in a single 2D compute dispatch (`skinning_batch.glsl`), producing bit-identical vertices and previous positions while supporting sparse LOD-held subsets, deformation velocity, and generational `SkinBatchId` slot reuse via `despawn(id)`. Several dispatches may share one submission, such as two views with new poses in between: each keeps its own poses. Its compute pipeline compiles lazily in the background on first `SkinBatch::new` so apps without batches pay zero startup or wasm-size overhead.

**C101 · Design change**

> GPU skinning dispatches workgroups in rows up to `MAX_SKIN_VERTICES` (`1 << 24`) vertices when device buffer limits allow instead of stopping at `4,194,240`, and reports limit rejections as `AnimationError::Limit { kind, value, limit }`.

**C188 · Observed, withheld**

> A glTF primitive without joints and weights on a node with a skin follows its node, with a warning, instead of failing the bake to `.vanim`.

**C189 · Observed, withheld**

> A glTF node whose rotation is far from length 1 no longer fails a bake, static or `.vanim`. The rotation is scaled, one of length 0 turns nothing, and a warning of the new `WarningKind::Node` names the node.

**C190 · Mixed**

> A glTF mesh whose primitives have different numbers of morph targets, or whose list of default weights is too long or too short, bakes to `.vanim`. The list gives a warning.

**C191 · Observed, withheld**

> A vertex of a glTF skin without weights follows its first joint, with a warning, instead of failing the bake to `.vanim`. Weights a little below 0 count as 0, and a joint outside the skin does not matter where its weight is 0.

**C192 · Observed, withheld**

> Keys of a glTF animation that share one time, which is a jump, play instead of failing the bake to `.vanim`.

**C193 · Observed, withheld**

> One animation channel of a glTF whose keys cannot be played, such as key times that go back or below 0, no longer fails the bake to `.vanim`. It is left out with a warning that names the animation, the node and the reason. A channel with accessors of the wrong type is still an error, which now names them too.

**C194 · Present**

> A glTF with an animation channel without a target node, or with a property or interpolation that is not supported, no longer fails to bake or panics. The channel is left out with a warning, as for `KHR_animation_pointer`. For `.vanim`, a channel of a node that is not in the file is an error instead of a panic.

**C214 · Source only**

> A `GpuSkin` takes its pose again when the encoder of its `dispatch` was dropped. It used to stay in the pose before until the next change.

**C241 · Observed, withheld**

> A glTF that requires `KHR_animation_pointer`, `KHR_xmp_json_ld` or an extension about the look of materials, such as `KHR_materials_unlit`, bakes with a warning instead of an error, and `--strict` still refuses it. The warning about animation channels that are left out names them. Extensions about geometry and textures, such as `KHR_draco_mesh_compression`, are still errors with their name. A model that requires `KHR_materials_pbrSpecularGlossiness` can come out almost white: its colour and textures are in the extension. An importer of your own that calls `gltf::document` gets no error for these files any more: ask `gltf::unsupported_extensions`.

**C242 · Present**

> `vela-bake` wrote a `.vanim` that does not load for a glTF skin with an inverse bind matrix without an inverse, such as one of zeros. Such a matrix is now left out with a warning if no vertex follows its joint. Else the bake fails and names the skin, the joint and the node.

</details>

<details>
<summary>Assets — 10 claims</summary>

**C011 · Unverified performance or tooling**

> Offline ETC2 encoding and runtime BC1/BC4/BC5/BC7 block encoders inline their per-block loops with identical output bytes (6–7 % faster ETC2, 3–13 % faster BC1/BC4/BC5/BC7).

**C105 · Scoped fix**

> BC7 encoded while loading moved blocks of one colour by up to 1 of 255 and could make them slightly see-through. They are now exact in all four channels, and nearly flat blocks keep their mean closer.

**Scope and evidence:** Independent bcdec_rs decoder: 65,536 mixed-alpha solid blocks had 1-level errors; corrected to zero. 128/256 opaque grays lost alpha, now none. All 4,099 sampled nonflat blocks remain byte-identical to Mode 6. Near-flat refit withheld.

**C124 · Present**

> The mips of a glTF map with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` no longer take in the colour of the opposite edge. Bake such files again; maps that repeat keep their bytes.

**C152 · Design change**

> `vela-bake` warns of more than 256 maps in one texture array, which `--strict` refuses, and fails at more than 2048, which the engine cannot load. `Bake::layer_warnings` gives the same warnings for texture arrays that a program fills by itself.

**C166 · Design change**

> `vela-bake` replaces its output in one step. An engine that has the old file open keeps reading it whole.

**C183 · Design change**

> `vela-bake` warns of more than 256 maps in one texture array, which `--strict` refuses, and fails at more than 2048, which the engine cannot load.

**C201 · Mixed**

> BC1 moved the colour of nearly flat blocks by up to 4 of 255, and with them the far mips of plain cloth, plaster and paint: linen came out 3% redder and 2% less green. Blocks now keep their mean within 1.4 of 255 where they have one colour, baked and encoded while loading, and colour maps gain 1 dB at full size and 1.8 dB at 64 texels.

**C236 · Source only**

> `--profile etc2` moved the colour of nearly flat blocks by up to 10 of 255, and with them the far mips: 8% on average, 12% at worst. The planar mode for flat blocks and gradients and the differential one for the rest leave 2%. Colour maps gain 5 dB and normal maps turn by 1.3 degrees in place of 3. Encoding takes two to four times as long.

**C298 · Present**

> ASTC blocks without alpha have eight weight steps and full endpoint precision in place of four steps. Opaque textures of `--profile astc` come out closer to the source: 5.6 dB for colour and 6.8 dB for ORM over the 1024x1024 maps measured, at 3 times the encoding time.

**C299 · Unverified performance or tooling**

> Baking materials with `--profile astc`, `--profile etc2` or `--compress-bc1` encodes a texture on every core, as BC7 did already: 7 to 19 times faster on 14 threads.

</details>

<details>
<summary>Audio — 10 claims</summary>

**C033 · Present**

> `Mixer::render_with_sends` clears both buses to their ends. With buses of different lengths the longer one kept the sound of the block before.

**C080 · Observed, withheld**

> A voice paused by `Voice::playing` plays on for the 128 frames of the gain ramp and comes back with it. Both ends were a click. `MixParams` has a field `paused`, `Voice` has `sounding`.

**C087 · Observed, withheld**

> A stereo clip goes to one channel and back over 128 frames when its voice gets or loses an emitter. That was a click.

**C096 · Observed, withheld**

> `AudioScene` with `doppler_dt` took `Scene::rebase_origin` for motion: the pitch of a source jumped and came back over half a second. What the shift moves keeps its velocity now.

**C097 · Observed, withheld**

> With more sources than places in the command queue, those an `AudioScene` had not sent yet fell silent for some frames after `Scene::rebase_origin`. `AudioCommand::Shift` moves them all at once. Voices without an `AudioSource` are the application's to move, with `Shift` or `Spatial`.

**C121 · Observed, withheld**

> `Music::paused` fades: the stream plays on for the 128 frames of the gain ramp and comes back with it. Both ends were a click. `Music` has a field `sounding`.

**C197 · Observed, withheld**

> A sound that lost its place in the voice budget to another one, or got it back, clicked: it went from full volume to silence and back between two samples. It now fades over 4 ms (`VoiceBudget::fade_seconds`; `0` cuts as before), so for that time `VoiceStats::audible` may exceed the limit. Within the budget nothing changes.

**C198 · Present**

> A sound at the end of its stop fade kept its place in the voice budget against louder ones, which stayed silent until it ended. The budget now ranks it by what is left of it.

**C199 · Observed, withheld**

> Turning HRTF on or off clicked, as did taking the emitter from a sound that used it. The filter now fades in and out over 128 frames, like a change of gain.

**C200 · Observed, withheld**

> A change of `SendGain` clicked on the dry output and on the reverb send. It now takes 128 frames too.

</details>

<details>
<summary>Clouds — 11 claims</summary>

**C013 · Design change**

> Mark `gpu::cloud_layouts::{create_cloud_pipelines, cloud_pipelines}` unsafe. Both factories disable runtime checks on caller-supplied WGSL. The built-in `CloudRenderer::pipelines` remains safe.

**C014 · Design change**

> Add the public field `CloudPipelines.election: Option<CloudElection>`. Update struct literals. Custom cloud WGSL with motion output needs two additional compute entry points, `expand_motion` and `expand_motion_fog`.

**C015 · Design change**

> `gpu::Renderer::with_trusted_shader_and_scene` is now `unsafe fn`, matching `create_trusted_shader_module` and `CompiledShader::create_shader_module_fast`: it skips `wgpu` bounds and loop checks, so callers must guarantee bounded buffer/texture accesses and terminating loops (prefer `with_shader_and_scene` or `with_compiled_shader` for custom shaders).

**C025 · Present**

> `SphereCloud` is drawn on the GPU under an orthographic camera with a flipped axis, as the software renderer does. Small spheres were missing altogether, large ones lost up to a pixel.

**C031 · Present**

> A cloud whose frame was refused with `BufferTooLarge` while the frame size changed draws whole again in the frames after it. Its small spheres were missing or in the wrong places.

**C061 · Source only**

> GPU `SphereCloud` micro-splats now take colour and motion from the same fragment. At equal Z17 depth the higher instance index wins within a dispatch. For 7 or more instances an earlier dispatch keeps a depth tie. Z17 depth and RGB555 colour retain their full precision. With motion ownership enabled, 2–3 visible instances use one expansion pass and 4 bytes per pixel, 4–6 use one pass and 8 bytes, and 7–32,767 use two passes and 8 bytes. A single instance or a frame without motion ownership still uses one pass and 4 bytes per pixel. In a 768×768 M1 Metal benchmark (24 pairs per case), GPU time for 2–3 moving instances stayed within noise. Six cost 3.2% more with fog and stayed within noise without it. Eight cost 6.4% more without fog and 7.0% more with fog.

**Scope and evidence:** On RADV, the proposed tie-breaker chose the higher instance at all tested counts and both orders, including 240 trials per order at 7, 8 and 16. This establishes the chosen owner, not independent motion and RGB parity.

**C098 · Design change**

> GPU `SphereCloud` rendering now applies height-fog optical depth, sun transmittance, and aerial perspective using the shared `vela-shader/shaders/fog.glsl` helpers and the validated `GpuFogUniform` from `LightingPipeline` (preserving world-altitude origin rebasing and `fog_bounds`). Fog-free scenes use dedicated fog-free cloud entry points with unchanged output and zero overhead.

**C099 · Design change**

> `CloudRenderer` slices templates larger than `max_tiles` / `max_compute_workgroups_per_dimension` 128-sphere tiles (8,388,480 spheres at 65,535 workgroups) across multiple tile dispatches instead of failing the frame with a work-tile byte error; oversized clouds now render whenever the device's storage buffer fits them, or report the actual sphere buffer size in `BufferTooLarge`. `CloudFrame` gains `tile_u` (320 bytes) and `CloudDispatch` gains `tiles`.

**C206 · Source only**

> And with clouds on a screen of more pixels than a buffer holds, 33 million with 128 MiB, or with `max_tiles`, `max_macro` or `max_orbital` of `CloudRenderer` over that limit: the picture is drawn without clouds, and `take_refused()` returns each of them once as `Refused::Cloud`. `CloudRenderer::encode` returns `Ok` then, look into `CloudRenderer::refused`. The clouds are back as soon as the buffers fit.

**C217 · Source only**

> Small points of several `SphereCloud`s move with their own cloud in motion blur and TAA. They moved with the camera alone once there was more than one cloud, and left trails.

**C227 · Present**

> `create_cloud_pipelines` and `cloud_pipelines` ran any shader text without bounds checks. A text that is not the one of the engine now keeps them.

</details>

<details>
<summary>Feedback — 16 claims</summary>

**C018 · Mixed**

> **Rust API migration.** For full `gpu::ScenePipelineSpec` literals add `depth_compare: wgpu::CompareFunction::Greater` and `depth_write: None` to keep the previous depth behaviour. Alternatively start with `ScenePipelineSpec::opaque(format, textured)` or `ScenePipelineSpec::blended(format, textured, blend)`. For full `PbrMaterial` literals add `diffuse_transmission: 0.` and `diffuse_transmission_tint: [1.; 3]`, or end the literal with `..Default::default()`.

**C019 · Mixed**

> Build a DevTools recorder with `Recorder::new(capacity)`. Its new `drain` guard clears outstanding command demand when the receiver closes.

**C020 · Mixed**

> ARM64 fog and UV packing use NEON. Small Morton sorts preserve ties. Invalid LOD references now report errors during instantiation.

**C021 · Design change**

> Enable `vertex-colors` to multiply base RGB by `COLOR_0` in the built-in plain, textured and PBR forward passes and in `LightingPipeline` (direct and HDR, including flat clusters). Forward PBR tints opaque and masked surfaces before shading. Cluster DAGs use white and warn once. Color pipelines stay cached across visibility changes and buffer growth. Active baked lighting, custom forward hooks and blending omit the tint. Vertex alpha does not affect coverage or shadows.

**C069 · Mixed**

> Rebuild paired shell volumes with non-planar sides to match the surface diagonals. Missing partners and incompatible diagonals return errors.

**C070 · Mixed**

> Small meshes keep their cut caps. A repeated plane makes one cap. Caps keep their UVs even on a surface without texture coordinates.

**C071 · Scoped fix**

> Picking keeps rays along box faces on WebAssembly and grazing triangle hits on ARM64. Large DAG cuts subtract retired triangles before clamping the count.

**Scope and evidence:** Selected only the public parallel-ray slab fix. Exact old web assertion failed in both default wasm and simd128. Native mixed/equal cohorts 288/576 disagreements, AArch64 emulation 384/576; both changed to 0/576. Fused ARM triangle trial 0 vs 15 after its revision, but this renderer already returns 15. Do not transplant that kernel. Synthetic 3,000,000,000 + 1,500,000,000 − 2,500,000,000 exposes saturation. The old prefix remains wrong for two 2.25-billion groups. Such counts do not occur in valid groups built by this renderer; no wholesale metadata widening.

**C072 · Mixed**

> An empty or closed DevTools queue no longer keeps an occluded window drawing. Clearing static voxel patches preserves dynamic blocks.

**C073 · Mixed**

> Forward renderer: an `Equal` pass works with `Renderer::with_textures`, and `with_textured_shader` accepts the public `textures::SHADER` with `instance-uv-phase`. `ShadowCache` draws, culls and samples with the fixed matrix, and new or changed materials redraw the cached shadow. An empty hook or projector keeps UV offsets, small projectors keep their UVs, and `lighting_body` reaches glass.

**C074 · Mixed**

> Forward AO stays with an opaque hook and runs after it. Two `ForwardAoPass::encode` calls in one encoder keep their own options.

**C075 · Mixed**

> `vela-bake` exposes `volume` without `gltf`. The paths `gpu::renderer::{begin_pass, pipeline}` remain available.

**C112 · Mixed**

> `LightingSettings::low` and `with_low_quality`: low-cost shading preset that keeps native resolution while disabling local-light god rays (`god_rays.local_light_steps = 0`), GTAO spatial filtering, screen-space contact shadows, and sun PCSS filtering, and lowering directional god-ray steps (to 8) and SSR steps (to 12).

**C113 · Mixed**

> `shell-clip` cuts indexed surfaces with per-cap materials. Bake tetrahedra with `vela-bake/volume` and load the optional stream with `asset-volume`.

**C114 · Mixed**

> Forward rendering gains per-instance materials and UV offsets, pipeline prewarming, layer mip generation, opaque-pass hooks, shadow reuse, glass transmission, shader hooks and contact AO.

**C115 · Mixed**

> `Renderer::render_mip` and `render_mip_with_opaque_hook` draw into a view of a higher mip level. `render` and `render_with_opaque_hook` expect level 0.

**C116 · Mixed**

> `Raycaster::intersect_scene_nearest`, `surface_grid_with_uvs`, DevTools wake hooks and fallible publication, preview device events, colour input options, shared scrollbar handling and RGBA and greyscale-alpha PNG export.

</details>

<details>
<summary>Fog — 9 claims</summary>

**C016 · Not applicable or contradicted**

> Removed the unused `HeightFogLayer::albedo` field (it was never read by GPU or software fog; use `FogSettings::inscatter_color` for fog color). Packed the curve and sky dissolve into `GpuFogUniform::curve_and_sky_dissolve` (240-byte uniform, down from 256). Update custom fog bindings and member offsets.

**C039 · Alternative fix**

> Froxel fog takes its history along when `Scene::rebase_origin` shifts the scene, instead of reading it at the old place or, after a long shift, starting anew. With a renderer of your own call `VolumetricGpuState::follow_origin` before `upload_volumetrics`. A sun that turns by more than `SHIFTED_SUN_SLACK` on the frame of a shift starts the fog anew, as on any other frame. `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors`, `floor_moves`, `last_floor_moves` (empty vectors will do), `looked` (false), `last_root` (`None`) and `last_epoch` (0). Set `ArticulatedContact::floor_velocity` to `Vec3::ZERO` for a stationary floor or self-contact. `ArticulatedBody::new` also allocates the two buffers for joint motion. A steady-state step reuses all these buffers.

**Scope and evidence:** Do not translate stale history. Invalidate native history on scene/epoch changes, and invalidate pending/current/recovery results in neural transport. Reprojection across the shift is not promised.

**C079 · Mixed**

> Local fog volumes behind the camera no longer take the place of visible ones in a scene of more than 256. `LightingTelemetry::lost_fog_volumes` tells how many in view were left out.

**Scope and evidence:** 257 behind and one in front produced one extracted volume on the shipped renderer. A counter for the dropped visible excess is not implemented.

**C088 · Scoped fix**

> `HeightFogLayer::height` is an altitude of the world: the fog stays in place when `Scene::rebase_origin` shifts the scene up or down. It rode along with the origin. An application that moved the height itself stops doing so.

**Scope and evidence:** Both backends changed by up to 160 byte levels for an unmoved camera at Y=16. Subtract origin after zone blending in f64; do not modify the authored heights.

**C089 · Scoped fix**

> `FogSettings::sky_max_distance = f32::INFINITY` means no limit instead of a black sky, and `f32::MAX` no longer blackens the horizon. Values above 1e9 count as 1e9.

**Scope and evidence:** Only infinity reproduced in the tested image. The original black/huge-finite headline overstates this evidence. Finite cap for GPU and software, with lower-bound and non-finite tests.

**C090 · Mixed**

> NaN, infinite and huge numbers in the fog, the shafts, `LocalFogVolume` and `WeatherZone` no longer turn the picture black: `lighting::fog_bounds` holds the limits. Negative colours count as zero there.

**C106 · Source only**

> Water, HDR crawlers, decals, and HDR liquid now dim direct sunlight by height-fog sun transmittance (`sun_transmission` in `lit_group0.glsl`), matching opaque surfaces under the same fog. With fog off the output is unchanged.

**Scope and evidence:** G2 validates the primary beam, not the four auxiliary materials; require four paired image oracles before changing direct-light energy.

**C210 · Source only**

> Volumetric fog goes on from the last frame that was submitted when one was dropped. When that was the very first one, the fog used to be wrong for many frames.

**Scope and evidence:** A dropped readback guard does not undo froxel history flags set during encoding.

**C229 · Present**

> Froxel fog keeps its history under TAA. The jitter of the projection looked like another camera, so every frame began anew.

</details>

<details>
<summary>Geometry — 13 claims</summary>

**C024 · Present**

> SIMD culling keeps exactly the boxes that `simd::box_in_planes` keeps: that test and `box_inside_planes` add in the order of the vectors now, and fuse on aarch64 as NEON does. Before, a box that touches a plane could get another answer. It still can between aarch64 and x86-64.

**Scope and evidence:** 400,000 control boxes, no current scalar/SSE2/AVX2 disagreement; the historical formula is not the current code.

**C027 · Mixed**

> Single-sided meshes with clusters or a cluster tree are drawn under a mirroring transform, and cast a shadow. Their front faces were dropped. `InstanceTable::double_sided` holds 2 for such a row. A pool takes at most 2^28 clusters and 2^28 cluster triangles, more is `BufferTooLarge`. Back-facing clusters of mirrored single-sided meshes are now also culled by their normal cone before triangle compaction.

**C029 · Mixed**

> A view draws more than 4,194,240 flat clusters, tiles of virtual geometry or whole instances, hidden or not. One more, and the frame failed in validation.

**C030 · Source only**

> The same limit is gone for batches of whole instances and for instances that change here and there in one frame.

**C064 · Observed, withheld**

> Virtualized meshes (`ClusterDag`) built from many thin separate parts (boards, slats, pickets, stair treads) no longer thin out by 20-45 % while parts are still wider than 2 px. Mixed-scale multi-part groups simplify larger surfaces before thin parts shrink, per-part surface area loss enters the group error, and coarse-level pruning scales surviving unlocked peers up to 1.45x (snapped to the dyadic lattice) without moving boundary-locked vertices. Because thin parts stay on the fine cut until ~2 px, mid-range cuts of pure thin-part meshes draw ~2.2-2.7x more triangles and dense foliage crowns ~24% more (far cuts stay unchanged). Single-part meshes bake bit-for-bit the same.

**C065 · Observed, withheld**

> Vertices with more than 32 seam wedges or 64 canonical neighbors (such as high-sector flat-shaded poles or hubs) no longer stall simplification or receive spurious border penalty planes during `ClusterDag` construction. Meshes with rings up to 32 wedges bake bit-for-bit the same. `collect_wedge_ring` is gone, walk a ring with `wedge_ring_iter`.

**C167 · Present**

> Single-sided meshes with clusters or a DAG are drawn, and cast their shadow, under a transform that mirrors them (a negative scale on one or three axes), and stay in view of a camera that does. Rows of `InstanceTable::double_sided` now also hold `MIRRORED`. A geometry pool takes at most 2^28 cluster triangles (1 GiB) and reports `BufferTooLarge` above.

**C180 · Design change**

> `LightingTelemetry::lost_triangles`: how many triangles of clustered meshes the camera and the shadows left out because their buffers were full. DevTools show it when there are any (`devtools::lost_triangle_metrics`). `GpuDagJobsRef` has the new field `over_budget`.

**C228 · Present**

> Culling with SIMD keeps exactly the boxes that `simd::box_in_planes` keeps. It added the terms in another order, and with NEON without rounding between them, so some boxes that touch a plane were drawn or left out at random.

**C231 · Present**

> A view with more than 524,280 groups of virtual geometry draws them. One more, and all of it vanished without an error.

**C232 · Mixed**

> A view with more than 4,194,240 clusters, tiles of virtual geometry or whole instances is drawn. Before, the frame failed in validation, or left out what had just come into view.

**C233 · Design change**

> `lost_triangles` counts groups and tiles of virtual geometry that find their queue full.

**C270 · Source only**

> The same limit is gone for draws tested for occlusion, for batches of whole instances and for instances that change here and there in one frame: more than 4,194,240 failed in validation.

</details>

<details>
<summary>Lighting — 9 claims</summary>

**C046 · Design change**

> The highlight of a `RectAreaLight` with `area-lights` follows GGX: at the peak within 8 % for a roughness of 0.1 to 1 and views up to 70 degrees, within 12 % at 80 degrees. It was up to 30 % too dark on rough surfaces and up to 90 % too bright at grazing views. Frames without rectangular area lights now use a resolve shader without area-light evaluation (for both live and `baked-light` passes, with the area-light variant prewarmed in the background), and streaming polygon integration eliminates local polygon arrays in the rect-light path (with a direct four-edge fast path when all corners lie above both horizons).

**C048 · Present**

> `NodeMaterial` took the environment of a mesh for part of its roughness: with `Mesh::environment` other than 0 its highlights and reflections were wrong.

**C049 · Present**

> `NodeMaterial` draws roughness below 0.08 as 0.08, like the built-in shader: smoother meshes had a smaller highlight and too little reflection.

**C085 · Design change**

> `SurfaceDetail::Soil` and `WeatheredStone` keep their pattern in place seamlessly when `Scene::rebase_origin` shifts the scene across any distance (tiled periodically over `PATTERN_SPAN` = 1280 m with no seam). A renderer of your own sets `LitRenderer::origin`. `LitFrame` in `lit_group0.glsl` ends with a new `origin`.

**C134 · Source only**

> An `Instance` written by hand that names an environment past the last one no longer makes the shader read outside of the block of environments.

**C195 · Design change**

> `RectAreaLight` has no `decay` and no `with_decay`: with `area-lights` they never changed the light, only the range where `distance` is 0. Remove them; the falloff comes from its size.

**C196 · Design change**

> The highlight of a `RectAreaLight` follows GGX: at its peak it was up to 30 % too dark on rough surfaces and up to 90 % too bright at grazing views, and is now within 8 % for views up to 70 degrees and within 12 % at 80.

**C272 · Source only**

> `gpu::scene_pipeline` with `blend` takes a colour that the shader has multiplied by its alpha.

**C273 · Mixed**

> `AlphaMode::Glass` in `gpu::Renderer` keeps the reflection and the highlight of clear glass, as in `LightingPipeline`. It was drawn as `Blend`, which dimmed both by the opacity.

</details>

<details>
<summary>Particles — 21 claims</summary>

**C036 · Present**

> A `SpatialHash3D` built from no particles, or with a cell size it cannot use, is empty. It went on to find the particles of the build before. `clear` empties it as well.

**C037 · Present**

> `SpatialHash3D::query_radius` looks at each particle when the radius spans more cells than there are particles. The callback then gets them in the order of the hash.

**C045 · Source only**

> `crawlers::Colony::shift_origin` moves the whole arena. It moved the worms but not the blocks, floor and walls, so the next step pressed all of them against a wall of the old place. - `Colony` has a field `arena`, the place it was moved to: set it to zero where you write out a whole `Colony`. `field` and `grid` stay around zero. After a shift, pass positions and blocks less `arena` to `Field::support`, `project` and `mask`.

**C050 · Present**

> The streak of a particle sprite ends where the particle was when the exposure began. One that flew at the camera drew it across the screen, one that flew away drew it too short.

**C077 · Design change**

> A pool of small `Liquid` parcels no longer blows up when a clamp stacks parcels in a corner of its box, as 0.05 m ones did at 60 Hz. A step too long for the depth squeezes the water.

**C081 · Present**

> `crawlers::Colony::step` read past the end of `is_head`, `worm_of` or `worms` when a program had changed one of these lists alone. It now panics and says which ones do not match.

**C082 · Present**

> `SphereGrid::project` and `separate` read and wrote outside of the grid, or never returned, when `size`, `heads` or `occupied` had been changed, and `crawlers::Field::mask` read outside of a shortened `cells`. They panic now, also inside `Colony::step`.

**C083 · Mixed**

> `spatial_hash::hash_positions_a` wrote past the end of output slices that are shorter than the positions, and `SpatialHash3D::scan_pure_range` and `scan_mixed_range` read past the particles. They now panic, and so does a hash whose public tables were changed to sizes that do not fit.

**C091 · Present**

> `Liquid::step` wrote to its working rows through a pointer no longer valid by the rules of Rust. No wrong result is known, but a compiler was free to make one.

**C092 · Design change**

> `Liquid::step` and `refresh_neighbors` read and wrote outside of the `csr_*` tables when a program had changed them. They start the tables anew, or panic if parcels are missing.

**C093 · Mixed**

> `liquid::scan_liquid_pure` read past the end of its slices when the range did not fit them. It panics now; `scan_liquid_pure_unchecked` is the same without the check, and `unsafe`.

**C094 · Present**

> `geometry::grid::push_grid_indices_simd` wrote past the end of its list when `u * v * 6` did not fit into `usize`. It panics now, as `Vec` does when its capacity overflows.

**C100 · Design change**

> GPU `Particles` dispatches simulation workgroups in rows so emitters can reach up to `1 << 24` (`16,777,216`) particles when device buffer limits allow, instead of failing with `None` above `4,194,240`.

**C110 · Design change**

> `Water::shift_origin`, `WaterPatch::shift_origin` and `HdrWaterConfig::shift_origin` keep the waves in place after `Scene::rebase_origin`: pass the old origin less the new one. New fields `WaterPatch::pattern` and `HdrWaterConfig::wave_origin` hold where the fine pattern begins.

**C117 · Mixed**

> `Emitter::rest_speed` (0.1 m/s) of `Aetherloom`: with `Collision::Bounce`, slower contacts send no impact, and the particle lies or slides. One at rest on a floor sent an impact and its splashes every frame. Bounces happen at their moment within the frame, so their height no longer depends on the frame rate, as long as gravity is in `Emitter::acceleration`. Add the field where you build an `Emitter` without `new`.

**C184 · Design change**

> `Aetherloom` behaves alike at any frame rate. A particle at rest on a floor sent an impact and its splashes every frame; now contacts slower than `Emitter::rest_speed` (0.1 m/s) send none, and it lies or slides. Bounces, impacts and deaths happen at their moment within the frame, and `Event::since` tells how long ago that was. Particles of `Emitter::rate` leave one by one instead of in a clump per frame. `Event` and `Emitter` have new fields: add them where you build one without `new`.

**C185 · Design change**

> What happens to a particle of an `Aetherloom` `Route` happens in its own frame as well: fuses of 20 ms lost 20 of 50 deaths per second at 30 Hz. A loop of routes may now go round many times per step, up to the capacity of `events`; the rest waits for the next step.

**C186 · Design change**

> `Aetherloom` finds the moment of a contact under strong `drag` as well. Where the drag times the length of a frame passes 0.25, as with a drag of 20 at 60 Hz, it was off by up to half a frame and more, and so were `Event::since` and the bounce. Weaker drag gives the same bits as before.

**C187 · Design change**

> `aetherloom::Emitter::move_to` carries a source along: particles of `rate` leave an even trail behind a rocket or a torch at any frame rate, not a clump per frame. Writing `source.origin` still jumps. `Emitter` has a new field `moved_from`: add it where you build one without `new`.

**C234 · Present**

> Dead GPU particles are not rasterized, and an emitter that is off costs no compute and no draw once its last particle is gone (`Particles::all_dead`). `Particles` has a new field, `idle`.

**C252 · Source only**

> Liquid beside the camera costs no fragments: a kernel next to the eye plane covered the whole screen, also when it was out of sight.

</details>

<details>
<summary>Performance — 7 claims</summary>

**C053 · Unverified performance or tooling**

> Ambient occlusion and contact shadows that are switched off hold no textures: 19 MB less at 1920x1080. `ScreenTargets::new` makes them one texel large, and `set_gtao` and `set_contact` give them their size in the first frame that runs the stage.

**C054 · Unverified performance or tooling**

> Volumetric froxel and god-ray textures, sunless contact shadows, and clustered light-grid index buffers now allocate lazily and release idle GPU memory (including GTAO) after `LitRenderer::idle_keep_frames` (default 60) idle frames so frequent stage toggles do not reallocate.

**C118 · Source only**

> DevTools answers while other clients hold connections open in the middle of a request: one that is silent for 200 ms is dropped.

**C119 · Mixed**

> `vela-compare` judges examples without a GPU timer by whole-frame time (`ms/f`, `wall_ms`, `frame_ms`), supports `--metric NAME`, `--args "LIST"` and `--build-only`, uses `cpu_median=` from `garden`/`terrain`, and refuses missing, non-finite or non-positive durations instead of falling back to earlier JSON records.

**C123 · Unverified performance or tooling**

> `vela-compare` builds every base example before switching the worktree to build the new examples, avoiding repeated recompiles when comparing multiple examples across two commits.

**C130 · Source only**

> Toggling `GtaoConfig::spatial_filter` no longer reallocates `ScreenTargets` (depth, visibility, HDR, filtered GTAO, and contact buffers) or bumps `ScreenTargets::generation` / `hdr_generation`; it only rebuilds bind groups with zero GPU allocations. Changing `GtaoConfig::downsample_factor` now resizes only `gtao_raw_texture` via `ScreenTargets::set_gtao_downsample`.

**C172 · Unverified performance or tooling**

> Ambient occlusion and contact shadows that are switched off take no textures, 19 MB at 1920×1080.

</details>

<details>
<summary>Physics — 37 claims</summary>

**C028 · Mixed**

> An undamped ball in an `ArticulatedBody` follows a ballistic arc. At 30 Hz a throw at 6 m/s fell 10 cm short and a ball with restitution 1 came back 20 % too high. A fall along a smooth wall was 16 cm too long after a second: midpoint gravity integration scales by the share of gravity impulse not cancelled by external post-gravity contacts, so free fall, smooth walls and elastic bounces stay exact while smooth slopes, floor edges and frictionless ditches do not lift zero-restitution links. - Free joints used to speed each other up in flight. As the pose changes, the solver now carries the momentum and energy of the body into the new pose. `max_angular_speed` limits how far a joint turns in one step. The joint can keep a higher speed. For spherical capsule links, axial spin and transverse swing are clamped separately so rapid spin about the link axis does not stall swing out of a floor, and passive separating overlaps correct link pose without lifting the centre of mass. - A flat capsule or box link rests on both outermost ends per plane (`OrientedCapsule::resting_ends`, `add_resting`), counting ends whose motion under gravity reaches the plane within `dt`. On tiled floors a replaced edge contact no longer pushes a resting capsule sideways. At 30 Hz the largest drift over 2 s in 200 poses is under 0.30 mm on both a box and 0.1 m tiles. Sliding over the tiles loses at most 0.005 % of speed with no measurable hop. On a slope within static grip, partial unloading no longer lifts the supports off the plane during the gravity half-step. With one point a capsule dropped flat from 1.8 m rebounded to 1.22 m at 240 Hz and spun; it now reaches 1.8 m. - On a stationary level floor with grip, a passive ragdoll can briefly unload a link while its neighbours still carry weight. The solver now checks whether the link will close the gap this step. Losing that contact for a full tick made the pelvis drop nearly 9 mm at 30 Hz. - Contacts share the work stored in compression. Prescribing a rebound speed at each point could let friction add energy through the joints. With friction 0.65, no damping and restitution 0.05, 0.5 or 1, none of 300 drops gained over 1 % at 30, 60 or 240 Hz. Even at restitution 1 a doll can lose more energy to friction at higher step rates. Overlap recovery can still lift a fast spinning body, particularly without friction. - A chain swinging freely on a `fixed_base` samples gravity at both ends of a step and turns at the joint rates predicted halfway through it. A single pendulum keeps its previous step. When a joint reaches the turn limit, gravity now does work over the shortened arc. The joint keeps its angular velocity. - `ArticulatedConfig::angular_damping` is renamed to `angular_damping_rate` (rate in 1/s) so old code referencing the previous unit fails to compile instead of silently changing damping strength:

**C038 · Mixed**

> Links of an `ArticulatedBody` no longer fall through a floor of triangles. The side of a triangle was taken from where the link stood, so one that ended a tick past it was pushed on through, and a fast one jumped over it. A body now keeps where its links were a tick ago, and they go back to the side they came from. Of dolls without motors dropped at 30 Hz, 62 % fell through, now none. - Moving triangles and boxes carry a ragdoll. Bounce, grip and support now use the floor velocity at each contact. A single upward jump moves the links out of the floor without launching them at the speed of the jump. At 30, 60 and 240 Hz all 100 drops in each run ended above the floor, both on a lift rising at 1.5 m/s and after a 10 cm jump, with motors on or off. A fast start can still put a link below the surface briefly. - Keep collider ids and triangle corner order stable across ticks. Motion is usually tracked within half the shortest edge. A lift moving straight across its plane can travel farther when all three corners match, even on a fine horizontal mesh rebuilt in a different order. - A fast link may be past a triangle for a while before it is back: up to 0.4 s at 30 Hz and 0.23 s at 60 Hz in drops at 2 to 30 m/s. - A link that a joint turned by hand moves through a triangle goes back to the side it came from. If it is meant to be there, set `last_root = None` before the step: the way of all links then starts anew. Setting `root_pos` or `root_rot` does that by itself. - New fields, to be filled by who builds the body as a literal and not with `new`: `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors` (empty vectors will do), `last_root` (`None`) and `last_epoch` (0). `new` makes 17 allocations for a doll of 5 links, not 11; a step makes none, as before.

**Scope and evidence:** Separate gravity and thin-floor behavior. The later centered two-link floor control failed 12/16; the archived construction in the reviewer note is superseded. Not proof of the exact original moving-thin-floor trigger.

**C057 · Observed, withheld**

> `Character` jumps as high as `jump_speed² / (2 * gravity)` says, at any tick length: 2 % higher than before at 144 Hz, 6 % at 60 Hz and 11 % at 30 Hz. To keep the height a game was tuned for at a tick of `dt`, set `jump_speed` to `sqrt(jump_speed * max(jump_speed - gravity * dt, 0))`. Zero means it did not leave the ground before. `last_landing_speed` is the speed at the touch, not at the end of that tick.

**C058 · Design change**

> Rename `Body::sweep_integrated` to `sweep_mean_delta` and `sweep_integrated_with` to `sweep_mean_delta_with`. After adding `acceleration_step` to `velocity`, replace `velocity * dt` with `(velocity - acceleration_step * 0.5) * dt` for the displacement. With `None` the displacement is still a position correction.

**C059 · Source only**

> `Dynamics` gains `rebounds`, a reusable scratch vector. Use `..Default::default()` in struct literals or initialize it with `Vec::with_capacity(body_count)`.

**C060 · Observed, withheld**

> `Body::velocity` in `Dynamics` is the velocity at the end of the tick. A body that hangs still on a link reads half a tick of gravity (0.08 m/s at 60 Hz) instead of zero.

**C076 · Present**

> Triangle colliders of a mirrored mesh face outwards: a sphere no longer falls through such a floor in `PlanePatchCache`. `Geometry::contact_sphere` with the centre on a face and the normal of a pick in DevTools point outwards too.

**C078 · Source only**

> The seams of a flat floor of triangles or boxes (axis-aligned, oriented, or mixed) no longer push the links of an `ArticulatedBody`. The neighbour of the face under a link pushed it aside from their common edge: on cells of up to 0.25 m a capsule laid down at rest moved by up to 33 mm in two seconds, and a smooth link at 2 m/s lost up to 1.0 m/s at 60 Hz and most of its speed at 30 Hz. `ArticulatedBody::flatten_seams` turns such contacts into contacts with the face under the link, leaving real edges, walls and steps untouched.

**C103 · Source only**

> Cross-link impulses in `ArticulatedBody` no longer truncate chains past 64 links: `ArticulatedBody::q_chain_scratch` replaces the fixed stack array with zero per-step allocations and bitwise identical results on shorter chains.

**C108 · Observed, withheld**

> A `Body` in `Dynamics` bounces to the height its `restitution` gives, at any tick length. It lost 4 % per bounce at 60 Hz, and with `swept_constraints = false` it hardly bounced at all. With `swept_constraints = false`, a body that a link pulls in that tick does not bounce. With swept constraints, distance links now limit velocity corrections after a bounce. A link can still be stretched when its endpoints are already moving together. Turning that stretch into speed used to accelerate the rebound. Residual stretch can still add energy in later ticks.

**C125 · Observed, withheld**

> Physics rays no longer go through the common edge or corner of triangle colliders: 2 to 12 % of those aimed at one did. Without the `simd` feature of `vela-physics` rays now give the same answers as with it, in a third to a half of the time. `Ray::triangle_distance` tests a triangle without its normal.

**Scope and evidence:** 639/4,000 randomly offset shared-edge launches missed both faces; simple on-edge control hit both. An independent higher-precision edge oracle is needed before adopting the rewrite.

**C126 · Mixed**

> `oriented_capsule_triangle` returns the triangle face normal instead of a noisy direction when the capsule axis passes through or nearly grazes an edge, including far from the origin or nearly parallel to the edge.

**Scope and evidence:** Do not infer a sign bug from a manually wound triangle. Its orientation is distinct from the corrected falling-body floor control.

**C168 · Present**

> Triangle colliders of a mirrored mesh face outwards: a sphere no longer falls through such a floor in `PlanePatchCache`. The picked normal in DevTools points outwards too.

**C235 · Present**

> `SpatialWorld::trace` in an empty world read past the end of its nodes. After colliders were removed without `rebuild`, so did `raycast` and `raycast_any`, and `query`, `overlaps_aabb` and the sweeps panicked. They now miss what is gone, as `query_with_bounds` does.

**C246 · Design change**

> `Body::sweep_integrated` and `sweep_integrated_with` take `delta` as the mean velocity over the tick times `dt`, `(velocity - acceleration_step * 0.5) * dt`. Code that steps bodies by hand and still passes `velocity * dt` gets lower bounces than before: 1.80 instead of 1.87 m after a fall from 2 m at 30 Hz, 2.01 m with the mean.

**C247 · Unverified performance or tooling**

> The time of `Dynamics::step` changed with it: a body that rolls costs 6 ns more per step with `swept_constraints` and 11 ns more without (2.5 %). Free flight with it is 16 % cheaper.

**C248 · Observed, withheld**

> A `Body` in `Dynamics` bounces to the height its `restitution` gives, at any tick length. It lost 4 % per bounce at 60 Hz, and with `swept_constraints = false` it hardly bounced at all. With `swept_constraints = false`, a body that a link pulls in that tick does not bounce. Known limit: at 30 Hz, linked bodies with a `restitution` of 0.9 or more can still gain energy when they land. That is rare, but the worst case is about twice as strong as before.

**C249 · Observed, withheld**

> `Character` jumps as high as `jump_speed² / (2 * gravity)` says, at any tick length: 2 % higher than before at 144 Hz, 6 % at 60 Hz and 11 % at 30 Hz. To keep the height a game was tuned for at a tick of `dt`, set `jump_speed` to `sqrt(jump_speed * (jump_speed - gravity * dt))`. `last_landing_speed` is the speed at the touch, not at the end of that tick.

**C250 · Observed, withheld**

> A `Body` in `Dynamics` bounces to the height its `restitution` gives, at any tick length. It lost 4 % per bounce at 60 Hz, and with `swept_constraints = false` it hardly bounced at all. With `swept_constraints = false`, a body that a link pulls in that tick does not bounce.

**C251 · Design change**

> `Distance` links in `Dynamics` no longer throw bodies when the tick length jumps or after a hard bounce. A rope at ticks of 4 and 33 ms in turn reached 16 times its energy, and a doll with a `restitution` of 1 could rise above the height it fell from. Now links near a body that bounced, and chains of links after a tick more than 30 % longer or shorter than the ones before, may slow bodies down but not speed them up, until the links have calmed down. - It is on by default. `Dynamics::link_guard` tunes it; `tolerance = f32::INFINITY` and `bounce_steps = 0` turn it off. A `Dynamics` literal that names every field needs the new one. - The links guarded after a bounce are the same in any order of `constraints`. To use a `LinkGuard` by hand, call `spread` with the links once a step, then ask `after_bounce`. - Even ticks without bounces give the same result as before. - `Dynamics::step` with links takes 9 to 10 % longer at uneven ticks, and 24 % longer with `swept_constraints = false`, where even ticks also cost up to 2 % more. Scenes without links cost the same. Up to 1.6 % more goes to links while bodies with a `restitution` of 1 bounce. - At uneven ticks links stretch about 15 % more on average. - Known limit: after several pauses of a second or more, each taken as one tick, a rope can still gain energy, though far less than before. Limit `dt` or use a fixed step.

**C254 · Present**

> `ArticulatedBody` has new fields, to be filled by who builds it as a literal and not with `new`: `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors` (empty vectors will do), `last_root` (`None`) and `last_epoch` (0). `new` makes 17 allocations for a doll of 5 links, not 11; a step makes none, as before.

**C255 · Present**

> A link of an `ArticulatedBody` that a joint turned by hand moves through a triangle goes back to the side it came from. If it is meant to be there, set `last_root = None` before the step: the way of all links then starts anew. Setting `root_pos` or `root_rot` does that by itself.

**C256 · Unverified performance or tooling**

> A fast link of an `ArticulatedBody` may be past a triangle for a while before it is back: up to 0.4 s at 30 Hz and 0.23 s at 60 Hz in drops at 2 to 30 m/s.

**C257 · Design change**

> A floor of triangles that moves takes the way of the links along. The body finds where a triangle was by the id of its collider and by its corners, so a triangle that moves farther than half its shortest edge in a tick counts as standing still. That holds from the first tick a floor moves after standing still, and for triangles in `SpatialWorld::dynamic`. Links that did not touch the floor are taken along too if a link of the same body did: of 2000 dolls on a floor of triangles 1 m wide that jumps up by 10 or 30 cm in one tick, up to 3 are left under it, those that do not touch it with any link in that tick. A floor that moves farther in a tick than half the shortest edge of its triangles still goes through the doll: on triangles 0.25 m wide up to 9 are left after 10 cm, all after 20 cm.

**C258 · Present**

> `ArticulatedBody` without damping flies and bounces the same at any `dt`. At 30 Hz a throw at 6 m/s fell 10 cm short, and a ball with restitution 1 came back up to 20 % too high. A body that spins no longer gains speed in the air. A doll of several links can still gain energy when it lands, less than before: with restitution 1 at any rate, with 0.5 and loose joints at 30 and 60 Hz, with 0.05 and loose joints at 30 Hz. A doll at rest at 30 Hz lies up to 7 mm deeper in the floor. `ArticulatedContact` has a new field, `push_bias`; `ArticulatedBody::contact_speed` is new too.

**C259 · Present**

> A fall along a wall or down a steep slope is the same at any `dt` too: only what friction can hold a body on counts as support (`articulated::carries`). Along a smooth wall a body fell 16 cm too far in the first second at 30 Hz. In a ditch without any friction a body at rest now trembles by up to 1 cm at 30 Hz and 3 mm at 60 Hz, before 2 mm and 1 mm.

**C260 · Observed, withheld**

> `ArticulatedConfig::angular_damping` is a rate in 1/s, the same for a link of any size. The torque took the mass in place of the moment of inertia: the old default of 0.08 slowed the spin of balls of 0.5, 0.15 and 0.05 m by 0.8, 8.9 and 80 per second, and one of 0.03 m sped up from 0.1 to 35 rad/s within a second. The default is now 8, close to what a doll of human size had. Replace a value `c` of your own by `c * mass / inertia` about the axis of the spin, `2.5 * c / radius²` for a ball. With the default a large body spins less than before: set 0.8 for the ball of 0.5 m. The default hides that a doll with loose joints gains energy at 30 Hz, it does not cure it. `linear_damping` acts at the centre of mass of a link.

**C261 · Present**

> A light link between heavy ones keeps its own inertia on a spherical joint, where rounding of the heavy ones used to drown it: of 40 000 chains with links of 1 g to 100 kg, 32 218 had a joint acceleration off by more than 10 %, now none. On `Revolute` joints with parallel axes 5046 are left of 12 192: a link about a million times easier to turn than its neighbours turns too slowly.

**C262 · Scoped fix**

> `SpatialInertia::capsule_y` is right for a radius of a millimetre and less.

**Scope and evidence:** Independent f64 mass/inertia reference: 66 of 135 baseline cases exceeded 1 ppm; both candidates 0, max relative error 1.6054e-7. Not a replacement of the contact solver.

**C263 · Mixed**

> Links of an `ArticulatedBody` no longer fall through a floor of triangles. The side of a triangle was taken from where the link stood, so one that ended a tick past it was pushed on through, and a fast one jumped over it. A body now keeps where its links were a tick ago, and they go back to the side they came from. Of 4000 dolls without motors dropped from 1 to 3 m at 30 Hz, 987 fell through, now none. Of 200 dolls lying on a floor that rises at 1 m/s at 60 Hz, 137 did, now none; at 4 m/s all are still left under it. A step of 32 dolls costs more: on a mesh of 17 000 triangles 1.5-1.7 % for dolls of capsules and 2.9-3.4 % for dolls of boxes, in the air 1.3-2 %, lying on a box 0-0.3 % and 0.2-0.7 %. If the world is rebuilt every tick, on the mesh it is 3.7 % and 5.3 %. To know the floor before it moves costs dolls of boxes on the mesh 0.5 % more.

**Scope and evidence:** The original reviewer floor had a faulty placement. Corrected upward centered triangle control: 12/16 multi-link drops below floor. Specific thin-floor crossing code is already present, general contact accuracy is not established.

**C264 · Observed, withheld**

> A capsule that lies on a floor no longer sinks into it and rocks. It touched the floor with one point, the deepest, so one end fell while the other was pushed up. At 30 Hz the centre of a capsule of radius 5 cm and half length 25 cm went 8 cm under the floor and moved at up to 0.4 m/s; now it lies still at 4.8 cm, on a box and on triangles. A link that lies flat on a `Triangle`, `Box` or `OrientedBox` is held at both ends (`OrientedCapsule::resting_ends`), a boxy link too, for against the world it is a capsule. A capsule with restitution 1 that lands flat now keeps 99 % of its energy; at 30 and 60 Hz it had 120-140 %. In `ArticulatedBody::contacts` a link may have two points on one face, and the `depth` of one that gets to the floor within the tick is negative. A doll with loose joints gains 20 % and 25 % less energy than before when it lands at 30 Hz with restitution 0.5 and 0.05, but 2 % more with 1, and up to 7 % more at 60 Hz. A doll with motors gains twice as much with restitution 1 at 30 Hz, 12.5 J/kg in place of 6.2 on average, and none with 0.5. A step of 32 dolls that lie on a box takes 10 % more, for they have a third more points there; on a mesh of triangles 2 m wide 4.3-4.5 % more, 0.25 m wide 0-2.3 %, in the air the same.

**Scope and evidence:** At 30 Hz, target center 0.05 m; box −0.07732 and corrected triangle −0.07399 after 6.6 s. The mass correction alone is not a general remedy.

**C265 · Design change**

> Ragdolls ride on a floor that moves, be it a `Triangle`, a `Box` or an `OrientedBox`, in `SpatialWorld::colliders` or `dynamic`: contacts know its speed (`ArticulatedContact::floor_velocity`). They held a body against the ground at rest. On a lift that went down at 2 m/s it hopped by 4 to 30 cm, on one that went up it stood up to 34 cm deep in the floor, and a platform that went sideways slid away under it. Now a body lies still at 4.8 cm on a lift at 0.5 and 2 m/s, at 30 to 240 Hz. On a platform that sets off at 1 m/s it slips 9 to 12 cm and then goes along. It bounces off a lift as off the ground. The ground beside a lift stands: a body that hops off onto it does not get the speed of the lift. - When a lift that goes up stops at once, the body flies on: 1 cm at 0.5 m/s, 20 cm at 2 m/s. - A floor that jumps for one tick lifts the body and gives it no speed, however far it jumps. One that moves on in the next tick travels: a jump of 10 cm in each of two ticks at 60 Hz throws the body 1.9 m high. - A step of 32 dolls that lie on a floor takes -0.5 to 1 % more. Where the world is rebuilt every tick, or `dynamic` is not empty, a body that falls takes 2-3 % more over triangles 2 m wide and 8-9 % over 0.25 m. A body takes 19 to 24 KB more.

**C266 · Design change**

> New in `articulated`: `Ride`, `LinkTouch`, `floor_corners`, `shifted`, `remember`, `note_near`, `look_ahead`, `is_fast`, `LinkWay::ending`, `FloorMove::{before, share, restless, back, followed, stride, ride, seen}` and the constants `FAST`, `RISE`, `AHEAD` and `NEAR`.

**C274 · Mixed**

> A floor of triangles that moves takes the way of the links along. The body finds where a triangle was by the id of its collider and by its corners, so a triangle that moves farther than half its shortest edge in a tick counts as standing still. That holds from the first tick a floor moves after standing still, and for triangles in `SpatialWorld::dynamic`. Links that did not touch the floor are taken along too if a link of the same body did: of 200 dolls on a floor of triangles 1 m wide that jumps up by 10 to 45 cm in one tick, none is left under it. A floor that moves farther in a tick than half the shortest edge of its triangles still goes through the doll: on triangles 0.25 m wide up to 6 are left after 10 cm, all after 20 cm.

**C287 · Present**

> A floor of triangles that moves takes the way of the links along. The body finds where a triangle was by the id of its collider and by its corners, so a triangle that moves farther than half its shortest edge in a tick counts as standing still.

**C288 · Mixed**

> Links of an `ArticulatedBody` no longer fall through a floor of triangles. The side of a triangle was taken from where the link stood, so one that ended a tick past it was pushed on through, and a fast one jumped over it. A body now keeps where its links were a tick ago, and they go back to the side they came from. Of 4000 dolls without motors dropped from 1 to 3 m at 30 Hz, 987 fell through, now none. Of 200 dolls lying on a floor that rises at 1 m/s at 60 Hz, 137 did, now none; at 4 m/s all are still left under it. A step of 32 dolls costs more: on a mesh of 17 000 triangles 1.5-1.7 % for dolls of capsules and 2.9-3.4 % for dolls of boxes, in the air 1.3-2 %, lying on a box 0-0.3 % and 0.2-0.7 %. If the world is rebuilt every tick, on the mesh it is 3.7 % and 5.3 %.

**Scope and evidence:** See C263. A current thin-floor implementation and a failing general contact fixture coexist; do not classify this as resolved for all drops.

**C296 · Design change**

> `PlanePatchCache` pushes a sphere only where it touches a face. It took the bounding box of a face for the face, so it pushed beside triangles and slopes and threw spheres off ledges. Faces past `max_patches_per_voxel` are no longer dropped, and spheres larger than `query_pad` have voxels of their own size (`PlanePatchConfig::level`), so they no longer miss walls and floors.

</details>

<details>
<summary>Renderer — 10 claims</summary>

**C102 · Not applicable or contradicted**

> `LightingPipeline::render_captured_with_effects` submits what its first hook encoded even if the frame then fails. A character that was skinned in such a frame and then held still kept the pose before it.

**C148 · Design change**

> What the renderer keeps for the size of a screen lives in its `ScreenTargets` now. A program that draws a second picture in every frame, a mirror or a portal, swaps `renderer.screen` with targets of its own and back, and nothing is made anew for it. Until then each swap made these textures again. `ScreenTargets::retire` hands them over as well. Moved, before → now: - `renderer.baked`: `BakedState::target` → `renderer.screen.baked_view`, without the generation. `BakedState::prepass()` returns the bind group alone, `BakedState::target(&screen)` the view. `BakedState::bind` takes `&mut ScreenTargets`. - `renderer.occlusion.pyramid` and `renderer.volumetric.vol_pyramid` → `renderer.screen.pyramid`, one for both, `None` until occlusion culling or fog needs it. `ScreenTargets::depth_pyramid` makes it. `volumetric.vol_pyramid_full_view` → `screen.pyramid.full_view`, `VolumetricGpuState::half_depth_view` → `LitRenderer::half_depth_view`. `Occlusion::prepare` takes the pyramid with the candidates, and `VolumetricGpuState::ensure_resources` no longer asks whether it is shared. - `renderer.volumetric` → `renderer.screen.fog`, whose parts are `None` until a frame needs them. `god_rays_tex`, `god_rays_view`, `god_rays_size` → `god_rays.{texture, view, size}`. `scatter_current`, `scatter_history`, `scatter_views`, `integrated_tex`, `integrated_view`, `froxel_alloc` → `froxels.{current, history, history_views, integrated, integrated_view, size}`. `ping`, `prev_clip`, `history_key` and `history_valid` → the same names in `froxels`: each picture has a history of its own. `VolumetricGpuState::froxel_lut_view`, `god_rays_view` and `ensure_resources` take the `FogTargets`.

**C154 · Scoped fix**

> A second picture in the frame, drawn after swapping `renderer.screen` with targets of its own, has the blurred mips of its own HDR colour (`mip-blur`), and so has the first. Until then they came from whichever screen had last made its textures. The swap is all it needs now: `rebuild_bind_groups` after it is no longer necessary.

**Scope and evidence:** The diagnostic in Renderer/baseline.log:54 is red for an explicitly blue background. The first stricter assertion failed. Rebind by the unique HDR allocation generation (also changes on a new screen) without broad resource transfer. Both candidates now return the requested colors in the two-stage mip regression.

**C155 · Design change**

> In a browser, buffers and textures that the engine replaces give their memory back after the last frame that uses them. They used to wait for the garbage collector, so that the old and the new scene, or every size of a window that is dragged, lay in memory side by side. Your clones of such a resource become invalid: watch the generations. `frees_replaced = false` of `LightingPipeline` and `gpu::Renderer` before the first frame turns it off, and native programs can turn it on.

**C156 · Mixed**

> `LitRenderer::occlusion` that is removed and made again, and a pipeline that takes another scene with `share_gpu_scene`, could go on culling with the depth or the buffers of before: the picture was wrong, and black in a browser. The generations of pools, instance buffers and depth pyramids no longer start from zero, so that no two of them share a number.

**Scope and evidence:** Counter collisions were observed; a wrong binding was not. Do not infer an image defect from equal numbers.

**C179 · Design change**

> `vela_shader::Retired`: a list that destroys what was put into it once no command encoder uses it any longer. `Environment::owned` says whether the renderer may do that.

**C207 · Alternative fix**

> `VirtualStreamer::readback`, a `vela_shader::Readback`, takes the place of `readback_tx`, `readback_rx` and `readback_pending`. `readback.is_pending()` is what the flag was.

**Scope and evidence:** The readback flag and channels still exist. Adopt cancellation recovery only, not this breaking type migration.

**C208 · Alternative fix**

> One `vela_shader::Readback` also takes the place of the channel and the flag of statistics: `stats_readback` of `Occlusion` and `GpuClusterCuller` for `stats_tx`, `stats_rx` and `stats_pending`; `CloudRenderer::stat_readback` for `stat_tx`, `stat_rx` and `stat_pending`; `readback` of `PassTimer` and `TimerSlot` for `tx`, `rx` and `pending`. The methods are the same.

**Scope and evidence:** Preserve the public flag/channel structure. Share a callback completion guard, not a replacement ownership API.

**C209 · Scoped fix**

> Timings and the statistics of culling, occlusion and clouds go on after a frame that was not submitted. One dropped encoder used to stop them for good.

**Scope and evidence:** Confirmed FIFO starvation after a dropped timestamp writer. Separate deferred-source and map-result completion; the real-device regression checks abandoned work and recovery. Not proof of rollback for other state.

**C216 · Mixed**

> `vela_shader::Submission` tells whether the GPU got what you recorded into an encoder, or the encoder was dropped. `Journal` keeps what each frame on its way has changed, to take it back, and `Readback` maps a buffer without blocking and is free again in both cases. The engine uses them for its own state, and your program can for its own. A submission that `wgpu` refuses with a validation error counts as submitted.

**Scope and evidence:** No full journal imported. Drop safety for the readbacks is narrower than safe abandonment of all recorded scene changes.

</details>

<details>
<summary>Scene — 13 claims</summary>

**C012 · Unverified performance or tooling**

> A scene with `InstancedMesh` no longer rewrites and uploads every instance when something moves: `view::InstanceTable` and `lighting::motion::MotionHistory` update only the rows of the objects and instances that moved or were edited. Adding, removing or resizing a mesh still rebuilds the table.

**C017 · Not applicable or contradicted**

> Use `InstanceTable::instanced_spans[col_row].start` in place of `instanced_row_starts[col_row]`. `local_instance_index(row)` remains O(1).

**C040 · Source only**

> `ViewStats::spheres_visible` now sums spheres of visible `SphereCloud` instances at any batch size instead of frustum-culling individual spheres on the CPU up to 4096 spheres. Set `RenderList::count_visible_spheres` (or `with_count_visible_spheres(true)`) to opt in to per-sphere CPU frustum counting at any batch size.

**C047 · Design change**

> `Mesh::add_levels` appends many detail levels in `O(k log k + m)` time instead of repeated `O(n²)` insertions, keeping equal-error order and bounding volumes identical to repeated `Mesh::add_level` calls. `AssetData::instantiate_with_lod_options` and `Lod::into_mesh` use it for multi-level meshes.

**C055 · Unverified performance or tooling**

> `Pathfinder` replaces its binary heap with cyclic Dial buckets backed by a reused arena and a compact visit table for grids up to 1,000,000 cells (with a wide `u64` fallback above that). Pathfinding keeps exact path costs but may pick a different route among equal-cost paths; `Pathfinder`'s public workspace fields changed from `frontier` to `heads`, `used_mask`, `used_summary`, `nodes`, `cells`, `parents`, `cached_width` and `cached_inv_width`.

**C066 · Source only**

> Renderers sharing a `gpu::GpuScene` no longer draw a frame of other geometry with HDR and occlusion culling when one of them pools a mesh between `LightingPipeline::prepare` and `encode` of another. Clusters, baked light and `gpu::Renderer` follow moved geometry too.

**C067 · Mixed**

> Renderers sharing a `gpu::GpuScene` no longer overwrite each other's instance-table rows when the scene is edited between `prepare` and `encode` of two `LightingPipeline` cameras, including when one camera encodes before submit, when an unsubmitted encoder is dropped, or when a direct-upload renderer draws the same scene. Command encoders targeting a shared `GpuScene` must be submitted in `encode` order. Single-camera and same-scene multi-camera frames keep updating one shared `InstanceBuffer` in place, and orphaned or idle spare and staging buffers are released automatically.

**C095 · Source only**

> `Scene::rebase_origin` left `DirectionalLight::target` and `SpotLight::target` in place, so a light anchored with `WorldPos`, or below such a node, turned away. The targets move along now. An application that moved them itself after a shift must stop, or they move twice.

**C120 · Observed, withheld**

> `RenderList::pick` and `Raycaster` no longer miss a mesh where a ray meets the edge or the corner of its triangles. A click at the centre of a sphere could pick its far side.

**Scope and evidence:** Centre and seam misses reproduced separately. The raycaster already bypasses packets for parallel directions. C071 corrects the public packet function, not general mesh-edge precision. At 8,000 units the feedback trial missed two reported instanced hits; require a reference for ray rounding and ties.

**C202 · Design change**

> `workers::PoolState` has a list `jobs` in place of `job`, a panic stays with its `PoolJob`, and `dispatch` takes no `busy` flag. `BusyGuard` and `noop_job` are gone. The `parallel_*` functions and `WorkerPool` are as they were.

**C203 · Design change**

> A long job of `workers` no longer stays on the thread that called it when another thread, a frame for instance, uses the pool at that moment: every caller has a job of its own, and helpers go from one to the next.

**C213 · Source only**

> Instances that moved in a frame that was not submitted are drawn where they are. With sparse changes written on the GPU they used to stay behind until they moved again.

**C267 · Source only**

> A ray narrowed by `Raycaster::layers` hit every sphere cloud, and every mesh of a `RenderList::snapshot` or of a list filled by `copy_pick_from`. These lists now carry their layers (`RenderList::instance_layers`, `cloud_layers`, `layers_at`).

</details>

<details>
<summary>Shaders — 19 claims</summary>

**C042 · Present**

> Two default values of one `constant_id` in the entries of a GLSL shader are an error. The value of the last entry counted for all of them.

**C044 · Observed, withheld**

> `float a[2], b;` in GLSL no longer makes `b` an array as well.

**C056 · Observed, withheld**

> GLSL that compiled and computed something else is an error with the file, the line and what to write instead: - `d[k++] += 3`: the side effect in the index ran twice. Write `uint i = k++; d[i] += 3;`. - `atomicAdd(d[k++], 3)`, and `d[k++]` as an `out` or `inout` argument: the same. So is `f(d[k], k++)`, which used the index after the change. Write `uint i = k;` before the call. - `a && f()` and `a || f()` where `f` changes data: `f` ran always. Write `a ? f() : false` and `a ? true : f()`. `if (a && ray(p, t)) { … }` stays if only that block reads `t`. - `continue` in `do … while` skipped the condition. Put the rest of the body into an `if`. - `float a[2][3]` was three arrays of two, in buffers as well. Write `float[3] a[2]`.

**Scope and evidence:** Actual RADV GLSL cases expected [2,1], [0,0], [1,0] and gave [3,2], [0,1], [1,1]. Hold the broad refusal rules: they can also reject valid code. The diagnostic-only candidate does not fix wrong code.

**C109 · Scoped fix**

> Errors in a GLSL shader with atomics name the line of its source, not one 14 lines further.

**Scope and evidence:** A five-line shader showed line 19 with generated atomic declarations, line 5 otherwise. Both now point at glsl:5:12. Includes/macro mapping and side-effect semantics remain separate.

**C131 · Present**

> Entries of one GLSL shader that declare different blocks at one binding read their own block. All of them read by the layout of the first entry, without an error. The order of entries no longer decides whether a shader compiles, functions may be declared by a prototype and defined later, and two default values of one `constant_id` are an error.

**C132 · Present**

> `textureLod` of a shadow sampler with a level other than the constant 0 is an error: WGSL compares depth at level 0 only, and the level was dropped.

**C133 · Mixed**

> `gl_ClipDistance`, `gl_CullDistance` and `early_fragment_tests` in GLSL are an error. The first two became a plain output at location 0 and the third was dropped, without a word. In place of - `gl_ClipDistance`: pass the distance to the fragment shader and `discard` by it, or write WGSL with `@builtin(clip_distances)` and allow `ShaderFeatures::CLIP_DISTANCES`; - `gl_CullDistance`: move the vertices of the primitive out of view; - `early_fragment_tests`: leave it out if the shader has no side effects, or write WGSL with `@early_depth_test(force)` and allow `ShaderFeatures::SHADER_EARLY_DEPTH_TEST`.

**C135 · Not applicable or contradicted**

> In GLSL the right side of `&&` and `||` no longer runs its calls, atomics and `k++` when the left side decides. `continue` in a `do … while` goes to the condition instead of past it, and `d[k++] += 3`, `atomicAdd(d[k++], v)` and an `out` argument `d[k++]` evaluate the index once. Where a call cannot be put right, as `f(k, d[k++])`, it is an error that names the call.

**Scope and evidence:** The final branch refusal policy does not implement the earlier rewrite promised in the changelog. Side effects remain wrong in the production baseline.

**C136 · Not applicable or contradicted**

> `float a[2][3]` in GLSL is two arrays of three, as the language says, and no longer three of two. In a buffer or a uniform block this moves the elements: a program that wrote its data the other way round to match has to change. `float a[2], b;` no longer makes `b` an array.

**C137 · Mixed**

> `texelFetch(shadow_map, at, 0).x` and other reads of a depth texture without a comparison work in GLSL. Such a read gives one number, so any other use of it than `.x` or `.r` is an error with its file and line.

**C138 · Mixed**

> An error in GLSL starts with its file and line, `lighting.glsl:120: ...`, behind an `#include` as well, and a missing header names the line that asks for it. The code of `SurfaceShader::compile` is `app_surface`. Expanded sources carry comments `//@line` for that.

**C139 · Mixed**

> A GLSL header with `#pragma once` that is first included under an `#if` stays available to entry points that skip that block. `# include` and `# pragma once` with spaces work.

**C239 · Present**

> An input and an output of one GLSL entry point with the same name are an error that names the line. The later declaration hid the earlier one, so the shader read an output that nothing had written. Entry points and stages may still use one name for different things.

**C240 · Source only**

> `Renderer::with_glsl`, `with_node_material` and `with_compiled_shader` panicked in `wgpu` for a material that leaves a binding of `scene_contract` unused, such as the shadow map. They take the layout from the contract now, and `with_shader` does for WGSL that matches it. For textured shaders there is `with_compiled_textured_shader`; `contract_pipelines` makes the pipelines.

**C289 · Source only**

> TSL `while_` takes the condition as a closure and reads it again before every pass, storage and helpers included: `while_(v.get().lt(n), body)` is now `while_(|| v.get().lt(n), body)`.

**C290 · Observed, withheld**

> TSL `wgsl_call` runs exactly once, where it is written, and `Var::get` returns the value of that moment. Calls of a helper without side effects merge only if you change `wgsl_call("f", &args)` to `wgsl_call_pure("f", &args)`.

**Scope and evidence:** Bounded RADV control: a Var::get captured before the assignment observed 9, not 5. Shared atomic and unused atomic controls did behave correctly.

**C291 · Observed, withheld**

> TSL `loop_range` reads its bound once: with `loop_range(start, n.get(), body)` an assignment to `n` in the body changed the number of passes and no longer does. Use `while_` for that.

**C292 · Source only**

> TSL computes a shared expression in the deepest block that holds all of its uses, not at the top of the entry, and after an early `return_void`, `break_` or `continue_`: a branch that is not taken costs nothing. Expressions with derivatives or `textureSample` stay where they were.

**C293 · Mixed**

> TSL computes a heavy expression that a loop does not change once, not on every pass: before the loop if every run of it needs the value, else at the first use in the loop. A loop without passes and a branch in it that is not taken cost nothing.

</details>

<details>
<summary>Shadows — 24 claims</summary>

**C008 · Source only**

> Whole-mesh shadow draws (CSM and local lights) now split per batch by each instance's material coverage during `prepare`, so opaque meshes keep the fragment-less shadow shader even when the material table also contains masked or transparent entries, and transparent entries are skipped instead of discarded in the fragment shader.

**C022 · Present**

> The shadow of a lamp follows a movable mesh that becomes a cutout, or solid again. It kept the old one until something moved.

**C023 · Present**

> Point lights let no light through a closed box along the edges of their shadow cube. Each face covers a little more than 90 degrees now, so a shadow texel is 1.5 % larger at 512.

**C035 · Present**

> `gpu::Renderer` casts no shadow from a mesh with `layers = 0`, as `LightingPipeline` does.

**C107 · Observed, withheld**

> Wide directional soft-shadow penumbras (`radius > 4` texels) now sample two outer equal-area rings (8 taps) first with light-space texel rotation and exit early when all outer taps and the center blocker agree (full umbra or lit), sampling the two inner rings (16 taps total) only inside true penumbras. Narrow contact shadows keep the 8-tap path.

**Scope and evidence:** Measured plateau under wide penumbra (78% at 60 m gap / 0.021 rad). No candidate 16-tap cost/quality proof on all new paths.

**C122 · Source only**

> Under a light with perspective the shadows of `gpu::Renderer` and `software::ShadowMap` no longer shrink and vanish with the distance. There `shadow_bias` and `bias` now count texels of the map: the default is half a texel. A scene shader of your own that reads the shadow map adds `frame.sun.w * 0.5 / q.w`. Parallel lights draw as before.

**C170 · Source only**

> A skinned character that stands still no longer draws its cascade and lamp shadow layers in every frame, and `GpuSkin::prepare` with an unchanged pose no longer counts as an edit of the mesh. A compute pass of your own that writes the pooled vertices of a `GpuSkin` has to call `slot.pose.renew()`, see `PoseRevision`.

**Scope and evidence:** Current P2/P2b preserved held skin after pool growth; N2 gave 0 wrong pixels in all three settled controls. That does not demonstrate absence of an invalidation-cost problem.

**C171 · Source only**

> The shadow maps of the sun, 134 MB at the default size, take memory only while the sun shines. The first frame with sun makes them, and `CascadeConfig::keep_frames` (300) frames without it free them.

**C173 · Present**

> A scene that has lost its last `InstancedMesh` no longer keeps a second table of its rows for shadows in every frame: `InstanceTable::is_current` was `false` from then on.

**C204 · Unverified performance or tooling**

> `SceneLightingExtractor` keeps what it knows of each mesh row in `casters`, a `CasterRows`. It replaces `row_caster_meta` (`casters.meta`), `movable_rows` (`casters.movers`, a bit each), `moved_bits` and `moved_words` (`casters.moved`, `casters.moved_words`), `last_removals`, `last_static_count`, `last_static_digest` and `static_digest_stale`. `mark_moved`, `widen_static_pages`, `bump_static_revision_for_rows` and `tracks_moves` are part of `casters.follow`, `clear_moved` is `casters.clear_moved`, and `remember_baked_page` is `casters.remember`. `RowCasterMeta` has the base map, bounds, radius, and whether the mesh is deformable, clustered or double-sided.

**C205 · Mixed**

> An object that is added, removed or edited no longer makes the lighting look at every other one, nor draw all shadows of the sun again: only the pages of the shadow cache that show it. Objects at rest that are not marked static no longer cost time in every frame. With more meshes than the instance table has rows, the pages of the sun show exactly the meshes that have one: who loses its row leaves them, and who gets one comes in.

**C212 · Source only**

> Shadows of the sun and of lamps are drawn again after a frame that was not submitted. The layers that it had drawn used to count as done, and the shadow stayed where it was.

**C218 · Source only**

> The cookie of a spot light keeps its place on the lamp. It was mirrored and turned by up to 170 degrees whenever the lamp got or lost a shadow slot, which happens as the camera moves. The top of the picture is now the local `+Y` of the lamp's node, so the cookie rolls with the lamp. That is how lamps with a shadow drew it, but for those that are rolled, that shine within 8 degrees of straight up or down, or whose `angle` is above 1.3. These wide lamps and lamps without a shadow drew it mirrored: mirror your texture back if you had made up for that. With a target that passes straight below or above the lamp the picture flips there, which it did not without a shadow: aim by rotation instead, or turn the node so that its `+Y` is level. Code that packs lights itself can call `GpuLocalLight::set_cookie_up`. The cookie now fills the cone exactly. With a shadow it filled the slightly wider shadow map, so there it gets smaller: by 1 % up to an `angle` of 0.6, 2.4 % at the default of 60 degrees and 9 % at 1.3, with maps of 512 texels. A shader of your own reads the layer as `uint(light.attenuation.z)`, without adding 0.5: the fraction is the turn of the cookie.

**C219 · Source only**

> `LocalShadowConfig::depth_bias` is now `depth_bias_texels`, 0.5 by default: a step towards the lamp in shadow texels, not a constant of Reverse-Z depth. `local_shadow_visibility` takes the normal of the triangle, and `GpuLocalShadowSlot::params.w` is `near * far / (far - near)`.

**C220 · Source only**

> A shadowed `SpotLight` with a half-angle above 1.3 rad (74 degrees) is dark behind what stands in its way over the whole cone: it takes six shadow slots, like a point light. Before, its one map ended before the cone did and light went through walls there. It takes only slots that no other lamp needs, and otherwise still gets that one map: raise `local_shadows.budget`.

**C221 · Source only**

> Light of a shadowed `SpotLight` no longer gets past a wall along the rim of its cone: its map covers a little more than the cone, as much as `normal_bias` moves a receiver.

**C222 · Present**

> Light of a shadowed `PointLight` no longer gets out along the edges of the cube its maps form: a lamp in a closed box drew that cube on the floor in thin bright lines.

**C223 · Source only**

> Shadows of spot, point and area lights no longer vanish with distance from the lamp. At 10 m only what stood 0.5 to 1 m off a surface cast one; now a few shadow texels are enough, and a shadow starts at the foot of what casts it. Froxel fog and god rays follow the same rule. With a large map, coarse round meshes can show the shadow of their own facets where light fades: more segments or a larger `normal_bias` hide it.

**C224 · Present**

> The shadow of a lamp follows a movable mesh that gets another `material_id`, such as a cutout.

**C225 · Source only**

> A lamp that leaves the view and comes back no longer draws all its shadow maps again: they rest in their slots until another lamp needs them, and what has changed meanwhile is drawn. The maps stay in memory while a lamp with a shadow is on, even with none in view.

**C226 · Source only**

> A lamp draws its shadow maps again only when something in them has changed. Any static mesh that came, went or moved anywhere had all lamps draw theirs, and so did a removal that moved rows of the instance table; a lamp with a skinned character near it drew again when anything moved.

**C275 · Design change**

> `gpu::Renderer` chooses casters by layers as `LightingPipeline` does: a mesh casts if it is on one of `Renderer::shadow_layers`, by default all, whether the camera sees it or not. A mesh with `layers = 0` casts no more. `RenderList::extract_casters_from_table` and `gpu::build_auto_shadow_view` take the mask as their last argument: pass `u32::MAX`. For the default of three.js, where only what the camera sees casts, set `renderer.shadow_layers` to the camera's layers (in `LightingPipeline`, `settings.csm.shadow_layers` and `settings.local_shadows.shadow_layers`).

**C276 · Source only**

> The shadow map of `gpu::Renderer` stretched to meshes that cast nothing because of their layers. One with `layers = 0` far away made the shadows of the whole scene coarse.

**C277 · Source only**

> Edges of sun shadows no longer jump by about a pixel some time after a scene loads or an object is added. An object at rest was drawn into the shadow cache twice, on two grids, and the second copy stayed until the camera moved. The picture changes in the first frames only: edges there look at once as they did after the jump. Against a shadow map of 8192 texels that is 44.19 dB in place of 45.14 dB, which came from the two grids on top of each other.

</details>

<details>
<summary>Streaming — 42 claims</summary>

**C007 · Design change**

> `asset::residency::ResidencyManager` stores entries in `store::KeyMap<Entry>` with `Entry::pending` boxed (`Option<Box<Upload>>`) and skips full sorting/replanning when all entries are already resident at their target tails within budget. `GeometryPool::trim_resident_bytes` now returns the evicted group count (`u32`), batches free-list coalescing via `RangeFreeList::free_batch`, and coalesces `group_residency` GPU writes.

**C026 · Design change**

> A mesh, transparent draw, shadow caster, or baked-light buffer that exceeds the device's storage buffer limit no longer fails the entire `LightingPipeline` frame. Skipped meshes are cached in `pipe.refused_meshes` until pool room changes, and overflowed vertex-light planes or baked-light records fall back to live light per whole object (`pipe.baked.planes_full`, `pipe.baked.records_full`); objects and their baked light return automatically once room appears.

**C041 · Source only**

> Budgeted streaming of virtual geometry (`StreamingPolicy::Budgeted`) uploads what the camera sees before what only shadows need, and shadows no longer evict it. Shadow views that got nothing for `streaming::SHADOW_WAITS` readbacks go first once, so a camera that never stops does not hold them up. With `max_resident_bytes` below what the camera needs, shadows keep their coarse pages.

**C052 · Mixed**

> One mesh above the streaming budget no longer keeps others from loading: `ResidencyManager::prepare_geometry`, `prepare_meshes` and `prepare_view` return `BufferTooLarge` once everything else is resident, and evict no pages for a mesh that cannot fit the budget or the buffers of the device. `examples/baked.rs` and `examples/large_world.rs` report it once and go on drawing.

**C062 · Present**

> A cluster hierarchy that does not fit into the buffers of the device gives back what it took. Trying again every frame used to fill them until no other one fitted.

**C063 · Present**

> Light maps on clustered meshes show when nothing else in the scene has baked light. Until then such a scene was drawn without it.

**C140 · Design change**

> `render` and `prepare` of `LightingPipeline` and `gpu::Renderer` return `Ok` where a mesh or cloud does not fit into a buffer of the GPU, and draw everything else. Until then they returned `RenderError::Buffer` in every frame and drew nothing. `take_refused()` returns each such mesh and cloud once, with the size that it needs; print it. DevTools warns of it by itself, and a web page gets `WebError::Refused`, code `refused`, after which the picture goes on. Another try waits until there may be room: geometry was freed, a buffer grew, the streaming policy changed or, for a cluster hierarchy, streamed pages left. `prepare_ahead`, `reserve_ahead` and `GeometryPool::ensure` still return the error.

**C141 · Design change**

> The same goes for a scene with more instances than the instance buffer holds, 1.6 million with the usual limit of 128 MiB. `Mesh` objects get room first, then every `InstancedMesh` in the order of the scene, whole or not at all: one that does not fit is left out with its shadows, and smaller ones after it are drawn. Split a very large one into several. Hidden `InstancedMesh` objects take room only while there is enough for everything. Which objects are left out depends on the scene alone, not on the camera. `take_refused()` names each once as `Refused::Instances`. Call `RenderList::fit_device` for a list that you capture yourself.

**C142 · Source only**

> And with more clouds than their buffer holds, 4 million with 128 MiB: all clouds of one shape are drawn or none, in the order of the scene. `take_refused()` has the shapes that are left out as `Refused::Clouds`. The buffer grows to its limit now and not only to the last power of two below it.

**C143 · Source only**

> Wrong baked light of one object (`BakedLightError::Group`, `Layers`, `Surfaces`, `Geometry`) no longer makes `LightingPipeline::render` and `prepare` return an error in every frame. The object takes the live light, the others keep their baked light, and `take_refused()` returns the mistake once as `Refused::BakedLight`. `BakedScene::wrong` has all of them. `NeedsHdr` is still an error, for it is not about one object. `SceneAhead` skips the same objects and names them in `wrong`.

**C144 · Source only**

> Nor does a light map that is not loaded (`BakedLightError::Map`). What the group lights by map takes the live light until the map comes, and `take_refused()` returns each missing map once. Still load the map before its layer gets a weight: the change of light is seen. `SceneAhead::missing_maps` names the maps that the first frame will miss.

**C145 · Mixed**

> Nor does light by vertex that does not fit into its buffer. The objects whose mesh is on the GPU get room first, in the order of the scene, and the others take the live light. `take_refused()` says how many as `BakedLightError::NoRoom`, again only when more do. The same holds when the pages of cluster hierarchies have no room for the few bytes that light needs in them: what is drawn from pages takes the live light until something in the pool changes. And for the records of the light, which a very large `InstancedMesh` with light of its own for every instance can fill: an object without room for its records takes the live light as a whole, and its baked light takes no memory of the GPU. `BakedLighting::prepare_pages` returns nothing now, and not a `Result`: a program that calls it drops the `?`. `BakedLighting::pages_full` has the error.

**C146 · Source only**

> Nor does a mesh with a cluster hierarchy without texture coordinates under a material with maps. `LightingPipeline` draws the whole mesh, with its maps, as if `Mesh::use_clusters` were off. That can be slow: `take_refused()` returns each such mesh and material once as `Refused::UntexturedClusters`, with the number of triangles, and DevTools warns of it. Build the clusters after `Geometry::with_uvs` and enable the Cargo feature `textured-geometry`. `prepare` still returns `RenderError::UntexturedClusters` for a list that you captured yourself without `pipe.materials.fit_clusters(&mut list)`.

**C147 · Design change**

> A light map that differs from the loaded ones in size, format, mips or encoding is refused with `LightMapError::Array`, which names both, and no longer with `LightMapError::Layout`.

**C149 · Unverified performance or tooling**

> The index buffers of the camera grow in steps of 1/8 from 16 MiB on, not to a power of two. `terrain` holds 64 MiB less.

**C150 · Observed, withheld**

> `ResidencyManager::stream_instances` returns `Ok`, no longer `Err`, when a page cannot be read. Check `ResourceStats::failed`, which counts such pages now, and `InstanceStream::failed`, which names them.

**Scope and evidence:** One truncated 64-byte page left two healthy slots present but no active list for 11 ticks. Separate retry budget, partial-success error and eviction semantics need tests before promotion.

**C151 · Mixed**

> `prepare_view`, `prepare_geometry` and `prepare_meshes` still return `BufferTooLarge` for geometry that cannot fit the budget, but only after they prepared everything else. `ResidencyManager::rejected` names all of it, and `ResourceStats::failed` counts it.

**C157 · Mixed**

> One mesh above the budget stopped the meshes and textures after it from loading, and one unreadable instance page hid all the others.

**C158 · Present**

> Geometry that cannot fit into `geometry_bytes` no longer evicts the streamed detail of other meshes every frame.

**C159 · Present**

> `GeometryPool::write_base` and `write_base_from` give back what they took when a mesh does not fit as a whole.

**C160 · Present**

> A hierarchy too large for the buffers is refused before any of it is uploaded, and the buffers no longer grow for it. `BufferTooLarge::required` is then the size of all of it.

**C161 · Present**

> When there is no room to put baked light into the pages of a hierarchy, every frame says so until there is. Only the first one did, and the light never came.

**C162 · Present**

> Clouds stay whole after a frame that was refused for its size or number of clouds. Most of them could vanish until the next change of size.

**C163 · Source only**

> With a small `max_resident_bytes` detail came and went every few frames under a camera at rest, and cached shadows were drawn again each time. Pages in a cached shadow now count as wanted, also when a new hierarchy needs room.

**C164 · Source only**

> Streamed detail follows the camera when a buffer has reached the limit of the device. It used to stay where it was loaded first. Pages leave only if the new one then fits in one piece.

**C165 · Source only**

> A hierarchy that arrives while streamed detail fills the buffers takes the place of some of it, or of all if it needs that much. Before, every frame was refused.

**C169 · Source only**

> A mesh with a cluster hierarchy and a material with maps no longer draws in flat color where the Cargo feature `textured-geometry` is off. It shows its maps and is drawn whole, see above.

**C176 · Design change**

> `lighting::ahead::SceneAhead` and `LightingPipeline::prepare_ahead`: bring the next scene to the GPU in portions while another one is drawn, geometry with all its levels, light by vertex and light UVs. What is prepared keeps its place while the `SceneAhead` lives, and what does not fit is an error that says how much is needed. Parts can move from scene to scene and an `AssetLight` can be replaced: only what is new is sent. `reserve_ahead` makes room once.

**C177 · Design change**

> `BakedLighting::reserve_exact`, `release_dead` and `follow_light`: the buffer of the light at its known size, giving up light nobody has any longer, and keeping the light maps when their asset is replaced. `baked_light --rooms` changes between two scenes and shows the frame times.

**C178 · Design change**

> `GeometryPool::reserve_exact`: `reserve` without rounding up to a power of two, for a scene that does not grow.

**C215 · Scoped fix**

> Streamed detail goes on loading after a frame that was recorded and not submitted. One dropped encoder used to stop its feedback from the GPU for good.

**Scope and evidence:** Confirmed permanently pending on the original dropped-streamer probe. Recover by observing callback destruction, without changing the producer API or pretending the discarded read succeeded.

**C237 · Source only**

> Nor does light by vertex that does not fit into its buffer. The objects whose mesh is on the GPU get room first, in the order of the scene, and the others take the live light. `take_refused()` says how many as `BakedLightError::NoRoom`, again only when more do.

**C238 · Source only**

> A mesh with a cluster hierarchy and a material with maps no longer draws in flat color where the Cargo feature `textured-geometry` is off: `render` returns `RenderError::UntexturedClusters`. Enable the feature, or set `Mesh::use_clusters = false`. Without the feature a program that relied on the flat color now gets this error.

**C243 · Mixed**

> `render` and `prepare` of `LightingPipeline` and `gpu::Renderer` return `Ok` where a mesh or cloud does not fit into a buffer of the GPU, and draw everything else. Until then they returned `RenderError::Buffer` in every frame and drew nothing. `take_refused()` returns each such mesh and cloud once, with the size that it needs; print it. DevTools warns of it by itself, and a web page gets `WebError::Refused`, code `refused`, after which the picture goes on. Another try waits until there may be room: geometry was freed, a buffer grew or the streaming policy changed. `prepare_ahead`, `reserve_ahead` and `GeometryPool::ensure` still return the error, and so does `render` for the instances of the whole scene and for baked light.

**C244 · Source only**

> With a small `max_resident_bytes` detail came and went every few frames under a camera at rest, and cached shadows were drawn again each time. Pages in a cached shadow now count as wanted.

**C245 · Source only**

> A hierarchy that arrives while streamed detail fills the buffers takes the place of some of it. Before, every frame was refused.

**C268 · Design change**

> `render` and `prepare` of `LightingPipeline` and `gpu::Renderer` return `Ok` where a mesh or cloud does not fit into a buffer of the GPU, and draw everything else. Until then they returned `RenderError::Buffer` in every frame and drew nothing. `take_refused()` returns each such mesh and cloud once, with the size that it needs; print it. DevTools warns of it by itself, and a web page gets `WebError::Refused`, code `refused`, after which the picture goes on. Another try waits until there may be room: geometry was freed, a buffer grew, the streaming policy changed or, for a cluster hierarchy, streamed pages left. `prepare_ahead`, `reserve_ahead` and `GeometryPool::ensure` still return the error, and so does `render` for the instances of the whole scene and for baked light.

**C269 · Source only**

> Wrong baked light of one object (`BakedLightError::Group`, `Layers`, `Surfaces`, `Geometry`) no longer makes `LightingPipeline::render` and `prepare` return an error in every frame. The object takes the live light, the others keep their baked light, and `take_refused()` returns the mistake once as `Refused::BakedLight`. `BakedScene::wrong` has all of them. `NeedsHdr` and `Map` are still errors, for they are not about one object. `SceneAhead` skips the same objects and names them in `wrong`.

**C271 · Mixed**

> Nor does light by vertex that does not fit into its buffer. The objects whose mesh is on the GPU get room first, in the order of the scene, and the others take the live light. `take_refused()` says how many as `BakedLightError::NoRoom`, again only when more do. The same holds when the pages of cluster hierarchies have no room for the few bytes that light needs in them: what is drawn from pages takes the live light until something in the pool changes. And for the records of the light, which a very large `InstancedMesh` with light of its own for every instance can fill: an object without room for its records takes the live light as a whole, and its baked light takes no memory of the GPU.

**C285 · Source only**

> Detail of cluster hierarchies loads to the end with every `ResourceBudget::upload_bytes_per_frame` that lets in the hierarchy itself. A group of clusters larger than the budget never came, nor did anything below it. It now goes alone in its frame, the only case that exceeds the budget. While textures or instance pages used up every frame, no group came at all. The most wanted one now gets its bytes in the next frame, so that textures finish later when the budget is small.

**C294 · Design change**

> `render` and `prepare` of `LightingPipeline` and `gpu::Renderer` return `Ok` where a mesh or cloud does not fit into a buffer of the GPU, and draw everything else. Until then they returned `RenderError::Buffer` in every frame and drew nothing. `take_refused()` returns each such mesh and cloud once, with the size that it needs; print it. DevTools warns of it by itself, and a web page gets `WebError::Refused`, code `refused`, after which the picture goes on. Another try waits until there may be room: geometry was freed, a buffer grew or the streaming policy changed. `prepare_ahead`, `reserve_ahead` and `GeometryPool::ensure` still return the error.

**C295 · Source only**

> Nor does light by vertex that does not fit into its buffer. The objects whose mesh is on the GPU get room first, in the order of the scene, and the others take the live light. `take_refused()` says how many as `BakedLightError::NoRoom`, again only when more do. The same holds when the pages of cluster hierarchies have no room for the few bytes that light needs in them: what is drawn from pages takes the live light until something in the pool changes. And for the records of the light, which a very large `InstancedMesh` with light of its own for every instance can fill: an object without room for its records takes the live light as a whole. `BakedLighting::prepare_pages` returns nothing now, and not a `Result`: a program that calls it drops the `?`. `BakedLighting::pages_full` has the error.

</details>

<details>
<summary>Temporal — 16 claims</summary>

**C043 · Scoped fix**

> Dynamic resolution judges a new window size or budget only by frames drawn since the change. The late GPU times of a heavy old view could leave the new one below full resolution for good. `StageTimers::frame_view` numbers the views, `ResolutionController::is_view` tells a change.

**Scope and evidence:** The resize oracle is a controller model; the new-view test also checks actual GPU timestamp slots. Stale samples may remain in general profiler results, not resolution feedback.

**C051 · Present**

> TAA and motion blur follow a turning object far from the origin. The place it came from was off by 0.6 pixels at 16 km, 0.05 at 1 km, for one 5 m from the camera; now by 0.0001.

**C068 · Scoped fix**

> `StageTimers::frame_ms` now records the measured scene interval even when no post-processing pass ran, instead of remaining `None` without a `PostProcessor`.

**Scope and evidence:** Baseline scene-only: latest=0.00537 ms and one-shot absent. Candidate publishes the final interval, even without post. The number is an observation, not a speed result.

**C084 · Source only**

> `Underwater::caustics` keep their place too when the origin shifts. With a `PostProcessor` of your own set `PostProcessor::origin`.

**C086 · Source only**

> `Scene::rebase_origin` no longer costs TAA its history: edges flickered on the frame of the shift and settled over the next twenty. Motion blur and exported motion go on as well.

**C104 · Mixed**

> Exposure adaptation and sun visibility no longer stall at high frame rates: the 1×1 meter target now stores `Rgba32Float` without requiring optional WebGPU features. External half-float `velocity.z` values below `2^-18` fall back to float32 camera-reprojected depth so distant static surfaces keep TAA history without widening the motion texture.

**C211 · Source only**

> Exposure, TAA and motion blur go on from the last frame that was submitted when one was dropped, and not from a picture that nobody had drawn.

**C230 · Present**

> A pixel that is not a number, or too bright for its half float, no longer blackens the whole frame through bloom, nor its neighbors through TAA.

**C253 · Scoped fix**

> Dynamic resolution counts every GPU time. When several frames finished at once it saw only the last of them.

**Scope and evidence:** Bounded per-view timing queue, most recent sample retained for the legacy consumer. Four 20–23 ms retirements at a 10 ms budget produce 0.875 scale with one telemetry tick, not four.

**C279 · Source only**

> TAA at the full resolution bounds its history by six texels in place of nine. It reads the nearest texel of the history only where the depth of the filtered one does not fit. With the smoother edges (see Fixed) post-processing takes 3.47 ms in place of 3.34 ms on an Apple M1 at 2560x1440.

**C280 · Source only**

> TAA smooths the edges of what moves. An edge now follows the nearest surface next to it and keeps its history, which is the blend of both sides; before, moving edges came out rougher than without TAA. Where a velocity texture is given, edges take the velocity of that surface.

**C281 · Source only**

> TAA no longer draws a dark rim beside the sun, lamps and highlights while the view moves.

**C282 · Source only**

> Shutter blur fades a moving object at its edge instead of leaving out what is behind it, so the edge flickers less with TAA. `Temporal::shutter_edges`, off by default, lets the blur reach past the outline too: 2.2 ms more on an Apple M1 at 2560x1440.

**C283 · Source only**

> Shutter blur is as long as the way that a surface goes while the shutter is open. It was up to a pixel longer: 8.9 pixels for a way of 8, now 8.1.

**C284 · Source only**

> Glass, polished metal and liquids reflect an environment as sharply as their roughness asks. Below 0.08 the reflection was that of 0.08. The highlights of lights keep that limit. Pictures change where a scene has an environment (`ibl`) and a material smoother than 0.08; without TAA its small curved parts shimmer more.

**C286 · Design change**

> Transparent surfaces leave no trail under TAA. They have no depth and no motion of their own, so a moving pane came out worse than without TAA. With one in the frame, an Apple M1 takes 0.3 to 0.4 ms more at 2560x1440; frames without any stay as they were. The edge of a pane in motion is now nearly as stepped as without TAA. `Temporal::transparency = false` gives the old picture. Particles take part with the new mode `AlphaLitMask` of `ParticleBlendMode` and `SpriteMode`, and `PostProcessor::transparent` set for each frame that draws them. `LitRenderer::blend_pipeline` now reads the blend constant: a pass of your own that draws with it has to call `set_blend_constant`, with zero for what it did before.

</details>

<details>
<summary>Web — 14 claims</summary>

**C032 · Design change**

> `gpu::check_adapter` reports which downlevel capabilities (`ShaderFeatures`) an adapter lacks for the enabled Cargo features, together with the affected shaders and Cargo features. `gpu::request_device` still opens the device and logs each warning once to stderr and DevTools; a refused engine shader names the missing capability and `check_adapter` in its error label, and `vela-web` forwards adapter warnings and first-frame device errors to `WebApp::error`.

**C111 · Design change**

> `gpu::request_adapter` gives an adapter that Vela can draw with. Without a Vulkan driver `wgpu` often offers OpenGL 3.3, where the first pipeline of the engine panicked. Now such an adapter is passed over for the next one that fits. If there is none, the error `gpu::NoAdapter` names each one found and what it lacks. Desktop OpenGL needs version 4.3, or 4.2 without the Cargo features `csm` and `hdr`. The previews and the examples use it. Applications that call `instance.request_adapter` get a warning from `gpu::request_device`; replace the call with `gpu::request_adapter(&instance, &options)`. `gpu::check_fit` checks one adapter.

**C127 · Design change**

> `vela_web::Options::frames_on_the_way` (default `None`) limits how many submitted frames may wait on the graphics card once the oldest unfinished frame lags behind, skipping extra draws while accumulating `Frame::delta` and still probing a silent or lost device.

**C128 · Design change**

> `vela_web::WebApp::rests` (default `false`) lets an application pause rendering and animation frames while nothing changes so the canvas keeps its picture; input, resize or pixel ratio change, tab return, finished `Loading`, device restore, `Host::with`, `Host::request` and `Context::waker` wake one frame with an ordinary `Frame::delta`, while `Host::read` and `Host::stats` (`Stats::resting`) inspect without waking. A frame that `frames_on_the_way` puts off stays due, so its wake is not lost.

**C129 · Design change**

> `vela_web::Context::compile_ahead(FrameNeeds)` starts compiling first-frame pipelines in `open` before the first `await` so the browser compiles while assets download; `LightingPipeline::pipelines_for` builds the set from `FrameNeeds` (which adds `glass`, `rough_glass`, `clouds` and `Debug`), and `frame_pipelines` delegates to it.

**C153 · Design change**

> A shader that uses what the device of the engine lacks is an error where it is compiled, in a build script too, and names the feature. Before, the device refused it at run time. If you open the device with more, allow it in the contract: `contract.features(device.features().into())`, or by name in a build script. `SurfaceShader::compile_with`, `custom_tonemap_shader_with` and `display_transform_shader_with` take the features. A `ShaderContract { .. }` literal needs `features: ShaderFeatures::DEFAULT`. What is refused, and what allows it: - `enable f16;`, `float16_t`: `ShaderFeatures::SHADER_F16`; - `f64`, `double`: `SHADER_F64`; `i16`, `u16`: `SHADER_I16`; `i64`, `u64`: `SHADER_INT64`; - `var<immediate>`, `push_constant`: `IMMEDIATES`, or use a uniform buffer; - `primitive_index`, `gl_PrimitiveID`: `PRIMITIVE_INDEX`; - `clip_distances`: `CLIP_DISTANCES`; `blend_src`: `DUAL_SOURCE_BLENDING`; - `barycentric`: `SHADER_BARYCENTRICS`; `@early_depth_test`: `SHADER_EARLY_DEPTH_TEST`; - `subgroup*`: `SUBGROUP`, `SUBGROUP_VERTEX` in vertex shaders, `SUBGROUP_BARRIER`; - the rest: the feature that the error names, as in `wgpu::Features`.

**C174 · Design change**

> `Context::compile_ahead` in `vela-web` compiles the pipelines of the first frame while the application loads its files, and `LightingPipeline::pipelines_for` tells which those are without a scene. `gpu::FrameNeeds` says in words what the scene will have, with new fields for glass and clouds. The host compiles what the words left out once the scene is there.

**C175 · Mixed**

> `WebApp::rests` in `vela-web`: an application says that the next frame would show the same, and the page draws nothing until something happens. Input, another size or pixel ratio, the tab that comes back, a file that has arrived, a new device, `Host::with`, `Host::request` and `Context::waker` end the rest. It is off by default. `Host::read` looks at the application without ending it, `Stats::resting` tells, and `examples/web` rests while nobody walks.

**C181 · Mixed**

> `gpu::check_adapter` says what a graphics card lacks of the needs that the shaders of the engine have, and which Cargo features bring those needs. `gpu::request_device` still opens the device and says it once, to the standard error output and to DevTools. A refused shader of the engine names what is missing in its panic. `vela-web` hands both to `WebApp::error`, also when the first frame fails.

**C182 · Design change**

> `CompiledShader::try_create_shader_module` returns an error where a device refuses a shader and `create_shader_module` panics. The hooks of `PostProcessor` use it.

**C278 · Source only**

> `vela_web::fetch::bytes_exact` and `Loading::exact` fail with `network` if another number of bytes arrives. An answer that ends early otherwise counts as the whole file and fails later, while it is decoded. The exact length also goes before `Content-Length`, which counts packed bytes when another origin compresses. `bytes_sized` and `Loading::sized` still take an estimate.

**C297 · Present**

> `vela-lighting` builds for a browser without warnings about unused variables.

**C300 · Present**

> `gpu::device_descriptor` asks for every binding that the passes of the enabled Cargo features need (`gpu::required_resources`), even when the adapter offers fewer. The device request then fails and names the limit; before, a pipeline failed later. On a device with the 16 sampled textures WebGPU guarantees this refuses `texture-buckets-4`, and `ssr` with `hdr-transparency`, `local-shadows` and `spot-cookies` together. `texture-buckets` with `ibl` now fits.

**C301 · Present**

> `cargo run -p vela-web-tests` checks a browser build: a lint, tests in Node and one frame in headless Chrome.

</details>

[Back to the decision](#decision)

## Branch inventory

All 228 frozen remote heads, with `origin/` omitted. “Missing” counts revisions reachable from the tip but not `11cb40e8`; counts overlap. “Reachable” is an ancestry result, not a test of every old behavior. A historical ID on a head does not establish authorship. Ranges are inclusive. The 2,081 claim-to-head memberships are encoded below. “See claims” means no independent branch transplant; scoped anchors refer to the integration map. These are the heads **before** publication.

<details>
<summary>Ancestor — 69 heads</summary>

| Already reachable remote head | Frozen tip |
| --- | --- |
| `agent/fix-v-1` | `68e812422c7b` |
| `agent/fix-v-2` | `e08dbfcb24dd` |
| `agent/fix-v-6` | `1692d9a3ed19` |
| `agent/fix-v-9` | `578fe22fec9b` |
| `agent/fix-x86-build` | `387a4ee1ad57` |
| `agent/p12-assets` | `eb9252d98386` |
| `agent/p12-cold-pipelines` | `f332b68fdc54` |
| `agent/p12-compare` | `f78ff78cba56` |
| `agent/p12-environments` | `0759b5214b6d` |
| `agent/p12-gtao-doc` | `1cc5704cc482` |
| `agent/p12-lazy-rest` | `178a3ad27818` |
| `agent/p12-light-clusters` | `1430694c5c48` |
| `agent/p12-light-format` | `6b7f1eb62840` |
| `agent/p12-light-render` | `5f6800b7014e` |
| `agent/p12-light-virtual` | `174f5d7ffb7b` |
| `agent/p12-limits` | `b210ff9faf08` |
| `agent/p12-material-hook` | `58149bcd30ba` |
| `agent/p12-meshopt-v1` | `ab00698f920c` |
| `agent/p12-mirrored-repeat` | `bd12e2d34b73` |
| `agent/p12-overrides-test` | `80b87f346f5e` |
| `agent/p12-solid-prepass` | `2ec72e0a6a34` |
| `agent/p12-uniformity` | `c2507618e5fe` |
| `agent/p12-web-host` | `3048e17bb879` |
| `agent/poc-CO-4` | `d3a7c48c766e` |
| `agent/poc-T-11` | `0d6d7c1acc1a` |
| `agent/test-consolidation` | `e3108d87cbc4` |
| `feat/0.1.15-pluggable-render-methods-and-hybrid` | `11cb40e8e5c0` |
| `fix/3874bc711f69` | `b6bec7b778de` |
| `fix/AN-1` | `b091183abd29` |
| `fix/CO-4` | `0e1e66482aa9` |
| `fix/atomic-members` | `b1649091e3d1` |
| `fix/atomic-structs` | `69f925325350` |
| `fix/broken-pixels` | `464753308e65` |
| `fix/dag-rows` | `29be4e837541` |
| `fix/duplicate-globals` | `23ddb09a52f7` |
| `fix/empty-prototypes` | `0b483a9c2e6e` |
| `fix/entry-blocks` | `5a97bb76cae8` |
| `fix/fog-tiles` | `be5441c4b96a` |
| `fix/freed-casters` | `25aa4fed302a` |
| `fix/global-values` | `e6f38bd805c4` |
| `fix/hidden-names` | `4d7f510b4b93` |
| `fix/late-rows` | `79ae651efd74` |
| `fix/light-links` | `0736273e46a8` |
| `fix/lost-glsl` | `595970cd97a7` |
| `fix/mirrored-camera` | `7c2b0abc6477` |
| `fix/mirrored-clusters` | `6d513535cd81` |
| `fix/no-bench-batch` | `b6b4efbb0e71` |
| `fix/occlusion-turns` | `ff77031db9c2` |
| `fix/oversized-mesh` | `8264d24f8a3c` |
| `fix/page-light` | `750eac492c63` |
| `fix/prototype-order` | `625ac36cc1dd` |
| `fix/pyramid-resize` | `7836c85a6259` |
| `fix/shadow-level` | `ffd145fff282` |
| `fix/std140-buffers` | `2095a55d51ed` |
| `fix/taa-fog-history` | `3fda25591a43` |
| `fix/tsl-literals` | `16318b676307` |
| `fix/web-clock` | `069b9d889296` |
| `master` | `d586864f6382` |
| `next/bloom-odd-size` | `343b7c98c888` |
| `next/dead-particles` | `439d2f173714` |
| `next/far-boxes` | `c2204f135d92` |
| `next/lavapipe-culling` | `5816e86a4f02` |
| `next/liquid-timestep` | `05d4532eb83d` |
| `next/ragdoll-timestep` | `d20119074eae` |
| `next/selected-fixes` | `20f18845b83a` |
| `next/thin-floor` | `28a5a807a42d` |
| `perf/amd-benchmark-simd` | `eaf0ce0ae616` |
| `perf/web-binding-limits` | `7cf4376ed939` |
| `perf/web-cold-start` | `5080dbe2c6e7` |

</details>

<details>
<summary>Animation — 5 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-anim` | `f8e5f2d01108` | 2 | — | — | Animation probes and an old shadow trial. See current held-pose, envelope, raycast and collision controls. No audit harness or old shader patch belongs in the product. |
| `fix/anim-import` | `685e30ea6149` | 7 | C188–C194 | — | See claims |
| `fix/gltf-refusals` | `2da57bf16d6f` | 11 | C188–C194, C241–C242 | — | See claims |
| `fix/skin-error-example` | `e2a123d5712a` | 1 | — | — | Example-only request to suppress repeated errors and drop failed skeletons; not proven to be the right retry policy for transient errors. No renderer change requested by that patch. |
| `next/vanim-v5` | `e9081dcc460c` | 554 | C001–C013, C015–C060, C062–C106, C108–C130 | — | See claims |

</details>

<details>
<summary>Assets — 5 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-assets` | `ea18be9b31fb` | 5 | — | — | Old asset probes and read-ahead prototype. Existing support disproves several glTF/residency bug assertions. No transfer of test data or the large cache replacement. |
| `fix/bc1-flat-blocks` | `663fc1c6d3be` | 1 | C201 | — | See claims |
| `fix/bc7-flat-blocks` | `a48dbf2aca07` | 2 | C105, C201 | C105 | Subset only |
| `fix/etc2-colour` | `641a53cde720` | 2 | C236 | — | See claims |
| `perf/encoders` | `f9ae576206ac` | 3 | C298–C299 | — | See claims |

</details>

<details>
<summary>Audio — 3 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/U-2` | `b389e431daf0` | 8 | — | — | Current mixer already enforces the voice budget for sends. Preserve current finite-gain and stop-fade behavior; the old CPU timing is not local proof. |
| `fix/audio-budget` | `ae41c514bd5d` | 3 | C197–C198 | — | See claims |
| `fix/audio-steps` | `317cbc6fa899` | 6 | C197–C200 | — | See claims |

</details>

<details>
<summary>Clouds — 5 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/cloud-bindings` | `7f681d2ace81` | 2 | C031 | — | See claims |
| `fix/cloud-buffers` | `58c26bbe52e5` | 98 | C062–C063, C079, C140–C152, C154–C173, C176–C180, C206–C216 | — | See claims |
| `fix/cloud-point-motion` | `8cf19cf696d3` | 1 | C217 | — | See claims |
| `fix/core-soundness` | `ef0684058fee` | 6 | C091–C094, C227 | — | See claims |
| `next/micro-owner-tie` | `de9e1f89732d` | 590 | C001–C130 | — | See claims |

</details>

<details>
<summary>Feedback — 3 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `feat/0.1.15-feedback-fixes-simd-and-features` | `ed7fd4cbb460` | 1 | — | — | The 34 linked historical feedback assertions do not justify adopting the feature aggregate. Later branches diverge from this initial review snapshot, including API and geometry limits. |
| `feat/0.1.15-feedback-reviews-simd-and-forward-extensions` | `c9f783098ce5` | 528 | C007–C013, C015–C060, C062–C106, C108–C130 | — | See claims |
| `next/0.1.15-probes` | `19119b69fce1` | 2 | — | — | Executed 34 native historical review assertions (9 passed, 25 failed), plus the separate web face-mask oracle (failed both default and simd128). Some expectations conflict with current intended behavior; no aggregate adoption. |

</details>

<details>
<summary>Fog — 3 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/culling-fog-nan` | `6bb44bf2556d` | 5 | C228–C230 | P95 | Subset only |
| `fix/fog-in-view` | `1db2f27de4a5` | 2 | C079 | — | See claims |
| `fix/lost-fog-volumes` | `76c1ee5571f9` | 5 | C079, C149, C180 | — | See claims |

</details>

<details>
<summary>Geometry — 10 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/audit-vg-build` | `d1e98bab5b6e` | 3 | — | — | Earlier DAG controls classified by test below. Preserve the original four-parent oracle as historical; current storage differs. No recorded timings or benchmarks promoted. |
| `agent/audit-vg-gpu` | `8fb6b91b33d3` | 4 | — | — | Bounded cone, stretch and root controls; stamp transcription kept separate; forced overflow fixture not run. No instrumentation or outputs merged. |
| `agent/rev-vgeom` | `227ad391202c` | 3 | — | — | Both DAG test generations reconciled; no equivalence between optimized renderer and the old GPU model assumed. Missing comparison assets and private test files stay external. |
| `fix/box-culling` | `b39c30e62e35` | 2 | C024 | — | See claims |
| `fix/dag-group-limit` | `e6b4b7dcd9ae` | 10 | C149, C180, C231–C233 | — | See claims |
| `fix/far-boxes` | `b5cd35c77d10` | 3 | — | — | Already in the renderer: 2c497d04, bd6e13e1 and cba98513 cover 8ecdfd4e, cfbf0ea2 and b5cd35c7. See reviews/Geometry.md:174. Do not duplicate. |
| `fix/lavapipe-culling` | `92ca6c6b8bc1` | 2 | — | — | Both Hi-Z sizing and the indirect draw-count workaround already present. Three llvmpipe pixel checks passed on each checkout. See reviews/Geometry.md:176 and verified/{feature,master}/old-pixel.log. |
| `fix/lost-triangle-count` | `aab934668b53` | 6 | C149, C180 | — | See claims |
| `fix/mirrored-model` | `dc134705400e` | 4 | C167–C168 | — | See claims |
| `fix/one-dimension-dispatch` | `d5ed2b9da6cc` | 11 | C149, C180, C231–C233, C270 | — | See claims |

</details>

<details>
<summary>Integration — 4 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `integration/all-audits` | `699e183a762a` | 1077 | C001–C013, C015–C060, C062–C139 | — | Aggregate withheld |
| `next/all-audits` | `5be975926d12` | 588 | C001–C013, C015–C060, C062–C130 | C253; C262; P95; VOXEL | Aggregate withheld |
| `next/all-fixes` | `cb9b6cc67fdd` | 526 | C007–C013, C015–C060, C062–C106, C108–C130 | — | Aggregate withheld |
| `next/all-fixes-2` | `c639dfde9ec4` | 525 | C007–C013, C015–C060, C062–C106, C108–C130 | C039; C043; C068; C071; C088; C089; C105; C109 | Aggregate withheld |

</details>

<details>
<summary>Lighting — 7 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/area-lamps` | `d52df160a012` | 3 | C195–C196 | — | See claims |
| `fix/node-environment` | `a18c331db08a` | 2 | C048 | — | See claims |
| `fix/node-roughness` | `3cc2f07684fd` | 4 | C048–C049 | — | See claims |
| `fix/node-roughness-floor` | `fd7d65e63287` | 3 | C048–C049 | — | See claims |
| `fix/plain-glass` | `8fc34a9b0d05` | 1 | C272–C273 | — | See claims |
| `fix/planet-example` | `1696788f68ee` | 1 | — | — | Equivalent planet example patch already present (1696788f → 8e51b2d8). |
| `poc/before-transparent` | `5c63eff437c0` | 1 | — | — | Prototype application hook before glass rendering. No proven regression to justify a new pass/ordering contract; keep the existing success/error semantics. |

</details>

<details>
<summary>Particles — 14 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/aetherloom-drag-hit` | `2f2207191067` | 8 | C184–C187 | — | See claims |
| `fix/aetherloom-moving-source` | `7ec5f7f62afb` | 7 | C184–C185, C187 | — | See claims |
| `fix/aetherloom-timestep` | `13afc7131ccc` | 1 | C184 | — | See claims |
| `fix/colony-bounds` | `a6559af5c70d` | 2 | C081–C082 | — | See claims |
| `fix/dead-particles` | `1069edd5a8db` | 4 | C234 | — | See claims |
| `fix/grid-index-size` | `921c4965de35` | 2 | C094 | — | See claims |
| `fix/grid-slices` | `ead38cb12d89` | 3 | C083 | — | See claims |
| `fix/hash-slices` | `f9185d6cbbe6` | 4 | C083 | — | See claims |
| `fix/liquid-offscreen` | `41781fd725d5` | 1 | C252 | — | See claims |
| `fix/liquid-tables` | `be40bdc4ffcb` | 4 | C091–C093 | — | See claims |
| `fix/liquid-timestep` | `ec083c1ecce6` | 1 | — | — | Time-step normalization changes the simulation and tuned scenes; require trajectory, energy and explicit timestep references before changing default behavior. |
| `fix/sprite-streak` | `bf01a4766d23` | 1 | C050 | — | See claims |
| `next/colony-bounds` | `582c26ce27f6` | 3 | C081–C082 | — | See claims |
| `next/sprite-streak` | `40a54fc2ac0b` | 2 | C050 | — | See claims |

</details>

<details>
<summary>Performance — 13 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/audit-frame-path` | `9b40a2c1eab8` | 2 | — | — | Allocation hooks and benchmark knobs are investigative artifacts, not fixes. Isolated write-buffer microcontrols do not establish a general optimization. |
| `agent/audit-simd` | `a2154f4136dc` | 3 | — | — | Current x86-64 parity, reciprocal, rounding and conservativeness controls; not an ARM device test. No SIMD speedup accepted from dissimilar hardware. |
| `agent/rev-perf` | `b06a4321bb18` | 20 | — | — | Whole-frame metrics, optional experiments, and instrumentation. No driver interception, environment injection, or benchmark outputs. A current per-workload comparison is required. |
| `fix/compare-more-examples` | `2910fa0673fd` | 6 | — | — | Tooling extension, not an engine fix. Compare like-for-like timing fields only. Do not combine an old GPU field with a different new field. |
| `fix/compare-order` | `7fca20bd83d3` | 8 | — | — | Comparison scheduling/cache optimization. No correctness failure established by reordered builds. |
| `fix/compare-target` | `19997f715536` | 7 | — | — | Current comparer already separates immutable and working build roots. Additionally prebuilt both frozen archives into isolated targets for this audit. |
| `fix/compare-target-dir` | `6389b496511d` | 9 | — | — | Tooling target override, not a renderer correction. Isolated disk targets used for baseline reproducibility; no path changes in the product. |
| `fix/gpu-suite-features` | `bbdcd80365db` | 4 | — | — | Harness-only feature gates; do not take changes which reduce coverage. Test the actual reduced and full configurations. |
| `fix/no-bench-batch-2` | `3015b4e5c2a4` | 11 | C267 | — | See claims |
| `fix/no-fail-fast` | `7b2c342f6322` | 1 | — | — | Runner behavior only. Both workspace runs explicitly used --no-fail-fast. Not a production fix. |
| `fix/shader-test-pool` | `8e3f65144e54` | 2 | — | — | Test execution optimization. No production defect and no locally demonstrated necessity for a new thread pool. |
| `test/fast-gpu-tests` | `439366e3b09c` | 1 | — | — | Test-only shader compilation speed proposal; stripping diagnostic locations is unsuitable for the current diagnostic controls. |
| `test/shader-layouts` | `37dbc384082d` | 5 | C131–C132 | — | See claims |

</details>

<details>
<summary>Physics — 9 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/empty-world` | `00e6410a18ac` | 1 | C235 | — | See claims |
| `fix/jump-height` | `c334b30c5028` | 4 | C057, C060, C246–C248 | — | See claims |
| `fix/link-energy` | `1dd4c42fe6a1` | 6 | C060, C247, C249–C251 | — | See claims |
| `fix/lying-capsule` | `f4d7e9dc5ec6` | 16 | C254–C266 | — | See claims |
| `fix/mirrored-colliders` | `dc2703b3d380` | 2 | C076 | — | See claims |
| `fix/ragdoll-links` | `b83601479de2` | 12 | C254–C256, C258–C263, C274 | C262 | Subset only |
| `fix/ragdoll-timestep` | `72654f3d02df` | 2 | C258 | — | See claims |
| `fix/thin-floor` | `ad949105905c` | 1 | C254–C256, C287–C288 | — | See claims |
| `fix/voxel-cache-contacts` | `d8e93d3645e3` | 7 | C060, C247–C249, C296 | — | See claims |

</details>

<details>
<summary>Renderer — 3 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `fix/free-replaced` | `0d781d0035ef` | 39 | C062, C079, C149–C151, C155–C168, C170, C178–C180, C183 | — | See claims |
| `fix/two-targets` | `e632143e5146` | 56 | C062–C063, C079, C141–C144, C146–C151, C154–C162, C164, C166–C173, C176–C180, C183, C244–C245, C294–C295 | C154 | Subset only |
| `fix/unsent-frame` | `48bf225007eb` | 97 | C062–C063, C079, C140–C152, C154–C173, C176–C180, C207–C216 | C207; C208; C209; C215 | Subset only |

</details>

<details>
<summary>Scene — 2 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-core` | `989a38e8fb7e` | 3 | — | — | Bounded transforms, SIMD, culling, picking, workers and clock cases. Unsafe positive controls and pool contract violations excluded. No standalone performance claim is accepted from an old sample. |
| `fix/busy-pool` | `80812828df44` | 5 | C202–C203 | — | See claims |

</details>

<details>
<summary>Shaders — 18 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-gates-poc` | `f95c5c684552` | 1 | — | — | Mapped-normal copy is a compiler compatibility workaround. The actual Vulkan lit pipeline and live backend gates are the acceptance tests, not the archived failure. |
| `agent/rev-shader` | `5b349da5195a` | 5 | — | — | Bounded GLSL and TSL fixtures run on current libraries. Wrong-code cases remain real. No wholesale refusal policy, mutator, hostile client or historical harness. |
| `fix/constant-defaults` | `dfa2a6410a9c` | 2 | C042 | — | See claims |
| `fix/glsl-block-member-error` | `ba91b8f9cafe` | 4 | — | — | Name conflict diagnostic proposal. Name resolution and valid shadowing must both be covered; keep separate from the reproduced atomic diagnostic offset. |
| `fix/glsl-contracts` | `c8cf46f99022` | 9 | C131–C132 | — | See claims |
| `fix/glsl-error-lines` | `d0252414bdbf` | 26 | C131–C132, C134–C136, C138–C139 | — | See claims |
| `fix/glsl-global-init` | `aa77203f68c7` | 6 | — | — | Nonconstant global initialization changes evaluation order and legality. No transplant of the compiler lowering without a semantics matrix. |
| `fix/glsl-in-out-names` | `7decc7c8afdc` | 1 | C239 | — | See claims |
| `fix/glsl-nested-arrays` | `8438a85bd67e` | 20 | C131–C132, C134–C136 | — | See claims |
| `fix/glsl-repeated-names` | `d6fc0a509277` | 3 | — | — | Static layer declaration already present by patch equivalence. Broader duplicate-global policy is not necessary for C109. |
| `fix/glsl-side-effects` | `0904e2a82b4f` | 14 | C131–C132, C134–C135 | — | See claims |
| `fix/glsl-unused-binding` | `d8ccecbc856e` | 2 | C240 | — | See claims |
| `fix/shader-features` | `4aeb2c432014` | 33 | C131–C136, C138–C139, C153, C182 | — | See claims |
| `fix/shadow-fetch` | `cd0969a45585` | 37 | C131–C139, C153, C182 | — | See claims |
| `fix/tsl-branch-work` | `283f2accdb59` | 3 | C289–C292 | — | See claims |
| `fix/tsl-loop-invariants` | `4599c9f47756` | 7 | C289–C293 | — | See claims |
| `fix/tsl-reads` | `bcbe15306d57` | 2 | C289–C291 | — | See claims |
| `fix/two-entry-shader` | `1e2b4dc05733` | 3 | C131 | — | See claims |

</details>

<details>
<summary>Shadows — 18 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-lighting` | `79aab401b29d` | 4 | — | — | G2, G3, G4, N1–N6 and N8 controls are specific, not a global parity guarantee. Current G2 primary and light-removal behavior supersede several original claims. |
| `fix/caster-rows` | `3ad811d3a13c` | 3 | C204–C205 | — | See claims |
| `fix/cookie-roll` | `529290666f3f` | 20 | C170, C218–C226 | — | See claims |
| `fix/foreign-lamp-shadow` | `d0fd885fe2de` | 18 | C170, C219–C226 | — | See claims |
| `fix/free-idle-shadow` | `21778fa61439` | 45 | C062, C079, C149–C151, C155–C168, C170–C172, C178–C180, C183 | — | See claims |
| `fix/idle-shadow-memory` | `ec0d857df164` | 3 | C171–C172 | — | See claims |
| `fix/idle-skin-shadow` | `b63678469c09` | 3 | C170 | — | See claims |
| `fix/lamp-edge-redraw` | `9ca95e552925` | 16 | C170, C219–C225 | — | See claims |
| `fix/lamp-material` | `65cb60fa698e` | 2 | C022 | — | See claims |
| `fix/lamp-seams` | `fac3f35e2281` | 2 | C023 | — | See claims |
| `fix/lamp-shadow-distance` | `6659a1785e69` | 1 | C219, C223 | — | See claims |
| `fix/lamp-shadow-material` | `564e520ebf50` | 5 | C170, C224 | — | See claims |
| `fix/shadow-layers` | `f4839a053ad2` | 5 | C275–C276 | — | See claims |
| `fix/shadow-reset` | `6c6629f5f9b0` | 4 | C277 | — | See claims |
| `fix/stale-shadow-rows` | `be5c080a5600` | 1 | — | — | Caster row invalidation is narrower than ordinary transform/skin movement. Existing settled controls do not prove the removed old-row case. Require a distinct row-compaction oracle. |
| `fix/wide-spot-shadow` | `9c11e025dfb2` | 4 | C219–C221, C223 | — | See claims |
| `next/shadow-layers` | `648f722009d2` | 2 | C035 | — | See claims |
| `next/soft-shadow-16` | `63910c368580` | 526 | C007–C013, C015–C060, C062–C130 | — | See claims |

</details>

<details>
<summary>Streaming — 19 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `feat/scene-ahead` | `ed765e37c56c` | 49 | C062–C063, C079, C147, C149–C151, C155–C168, C170–C172, C176–C180, C183 | — | See claims |
| `fix/bad-asset-stops-all` | `b9d824eed0e3` | 8 | C062, C150–C151, C157–C158, C166, C183 | — | See claims |
| `fix/failed-upload-leaks` | `37283e3dce0e` | 13 | C062, C150–C151, C157–C162, C166, C183 | — | See claims |
| `fix/full-shared-buffers` | `3afc0f92ec8c` | 64 | C062–C063, C079, C140–C144, C147, C149–C151, C155–C168, C170–C172, C176–C180, C183, C237–C238 | — | See claims |
| `fix/hierarchy-rollback` | `c9ebf2d2b69b` | 1 | C062 | — | See claims |
| `fix/hierarchy-room` | `e2834a7637a1` | 82 | C062–C063, C079, C140–C152, C154–C173, C176–C180 | — | See claims |
| `fix/mapped-clusters` | `ba2b29e011c3` | 1 | C063 | — | See claims |
| `fix/one-bad-light` | `6197ba25eab7` | 56 | C062–C063, C079, C147, C149–C151, C155–C168, C170–C172, C176–C180, C183, C268–C269 | — | See claims |
| `fix/page-light-room` | `a13293834f37` | 72 | C062–C063, C079, C140–C144, C146–C147, C149–C151, C155–C172, C176–C180, C183, C271 | — | See claims |
| `fix/row-table` | `2ad01935b0a8` | 74 | C062–C063, C079, C140–C147, C149–C151, C155–C173, C176–C180, C183 | — | See claims |
| `fix/silent-untextured` | `9708d0d34fd5` | 2 | C238 | — | See claims |
| `fix/streaming-at-limit` | `1a7e45827692` | 19 | C062, C150–C151, C157–C166, C183 | — | See claims |
| `fix/streaming-budget` | `e9b8896eb0a7` | 98 | C062–C063, C079, C140–C152, C154–C173, C176–C180, C207–C216, C285 | — | See claims |
| `fix/too-large-mesh` | `591d2c34f31b` | 54 | C062–C063, C079, C147, C149–C151, C155–C168, C170–C172, C176–C180, C183, C268 | — | See claims |
| `fix/untextured-clusters` | `59628207b611` | 66 | C062–C063, C079, C140–C144, C146–C147, C149–C151, C155–C172, C176–C180, C183, C237 | — | See claims |
| `next/hierarchy-rollback` | `e813e1b147c6` | 2 | C062 | — | See claims |
| `next/mapped-clusters` | `bc11cd0b15a3` | 2 | C063 | — | See claims |
| `poc/baked-channels` | `4e9829e53511` | 1 | C300–C301 | — | See claims |
| `poc/baked-light` | `f41971f0b9b2` | 4 | C300–C301 | — | See claims |

</details>

<details>
<summary>Temporal — 9 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/rev-post` | `707c2e729335` | 4 | — | — | Some old shader anchors no longer exist; compare actual current outputs separately. Do not import the SSR and temporal tuning bundle or historical shaders. |
| `docs/exposure-percentiles` | `de0efaf5351b` | 1 | — | — | Documentation clarification only; distinct from the P95 timing estimator. No Markdown port. |
| `fix/bloom-odd-size` | `bd9377c92089` | 1 | — | — | Downsample weight change can alter exposure and brightness; require single-pixel energy tests over odd and even extents before changing the shader. |
| `fix/lost-gpu-times` | `eca715dfd10a` | 1 | C253 | C253 | Subset only |
| `fix/shutter-edge` | `92149535cfbc` | 12 | C279–C283 | — | See claims |
| `fix/smooth-reflection` | `0841774b82fa` | 2 | C284 | — | See claims |
| `fix/taa-motion` | `881b58ebd6ec` | 8 | C279–C281 | — | See claims |
| `fix/taa-motion-with-guard` | `0a4b89d5e1fd` | 14 | C228–C230, C279–C281 | P95 | Subset only |
| `fix/taa-transparent` | `7c55a8ea2801` | 15 | C228–C230, C279–C281, C286 | — | See claims |

</details>

<details>
<summary>Web — 9 heads</summary>

| Remote head | Frozen tip | Missing revisions | Historical IDs present | Scoped anchors | Decision |
| --- | --- | --- | --- | --- | --- |
| `agent/p12-fetch-length` | `acca26b02fcd` | 1 | — | — | No independent non-merge anchor here. Browser fetch behavior assessed with the browser stack, not a reason to replay its merge. |
| `feat/compile-ahead` | `8aa4ffa2948b` | 140 | C062–C063, C079, C131–C136, C138–C182 | — | See claims |
| `feat/web-rest` | `a7afea675993` | 135 | C062–C063, C079, C131–C136, C138–C173, C175–C182 | — | See claims |
| `fix/instance-flags` | `a07d593294f0` | 85 | C062–C063, C079, C111, C131–C136, C138–C139, C147, C149–C151, C153, C155–C162, C164, C166–C168, C170–C172, C176–C183, C243–C245 | — | See claims |
| `fix/short-download` | `991b21765600` | 2 | C278 | — | See claims |
| `fix/unfit-adapter` | `503e04d85e86` | 84 | C062–C063, C079, C111, C131–C136, C138–C139, C147, C149–C151, C153, C155–C162, C164, C166–C168, C170–C172, C176–C183, C243–C245 | — | See claims |
| `fix/wasm-unused` | `0a390dc5aa2f` | 1 | C297 | — | See claims |
| `fix/weak-device` | `cbcdd4de7fcf` | 83 | C062–C063, C079, C131–C136, C138–C139, C147, C149–C151, C153, C155–C162, C164, C166–C168, C170–C172, C176–C183, C243–C245 | — | See claims |
| `fix/web-check` | `fc66f888ea69` | 4 | — | — | Test synchronization/time bounds change. Keep the real host and network checks as evidence. Do not relax a failing assertion for timing convenience. |

</details>

[Back to the decision](#decision)

## Revision decisions

All 1,115 outstanding revisions, each once. The 12-digit prefixes are unique within this set. The decision key below describes the review outcome; subjects in the last column are historical labels, not findings. Selected ideas are grouped first. Other non-merges are grouped by the first review anchor’s prefix, followed by merge history. An anchor denotes review scope, not all branches containing the revision. A revision may relate to a claim without being the source of the adopted correction.

<details>
<summary>Decision key — 54 distinct outcomes and scope notes</summary>

| Key | Revisions | What the decision means |
| --- | --- | --- |
| R01 | 349 | Merge context; compare the actual resulting tree, not the ancestry label. No aggregate replay. |
| R02 | 324 | See the corresponding claim IDs. No independent transplant of this revision. |
| R03 | 160 | Audit/report, saved measurements or documentation only. Not a production port. |
| R04 | 115 | Withheld: specific source review cited. No isolated candidate passing the release gate for this revision. |
| R05 | 49 | Test/harness only. No independent product correction selected. |
| R06 | 24 | No first-parent tree change. No independent patch. |
| R07 | 9 | Equivalent non-document patch present in baseline. Do not replay. |
| R08 | 7 | Bounds/alias invariants and scan reorganization on a different worker/hash stack. Not cleared by ordinary numeric parity. No corrupting positive controls run; require dedicated safe API and ownership review. Do not treat as disproved. |
| R09 | 6 | Failed normal-size rest/drop tests are evidence of a problem, not evidence that this particular support, contact, spin or lift heuristic is correct. Need slope, seam, bounce and energy controls. |
| R10 | 5 | Different floor, moving-platform or impact bookkeeping on the joint-solver branch. A static drop is not a moving/rotating floor or compression-work oracle. Withhold. |
| R11 | 5 | Documentation, location of documentation, or commentary for a different implementation. No stand-alone behavior improvement to port. |
| R12 | 5 | See the branch inventory. No independently qualified source patch here. |
| R13 | 4 | Alternative screen ownership stack. Equal generation IDs alone do not prove a wrong binding. Alternating target controls passed; separate multi-view dependency tests still needed. |
| R14 | 4 | Internal kinematic, impulse or solver refactoring assumes the alternative contact stack. Require solver trajectory/energy parity and stable cost before substituting it. |
| R15 | 3 | Cosmetic/conditional follow-ons to a replacement readback interface. The selected cancellation guard preserves existing channel callers; no extra migration. |
| R16 | 3 | Integration glue for other merges/manifests. Their resulting feature sets and conflict history are not the new pipeline. Do not replay these adjustments independently. |
| R17 | 2 | Compiler-wide refusal/source mapping policy. Diagnostic-only remap is independent of the semantics of every accepted program. Require a legal-program acceptance corpus before adopting this. |
| R18 | 2 | Eager destruction changes external-handle and queued-work lifetime. Need memory/binding evidence with application and neural textures; avoid premature destruction. |
| R19 | 2 | Exported motion and TAA are distinct products. Need both stationary-edge motion correctness and temporal quality on the current depth convention before optimizing the search. |
| R20 | 2 | Feature/architecture import cleanup tied to another revision. Reduced native checks already succeed; no corresponding ARM measurements. No extra engine behavior. |
| R21 | 2 | Nested-array layout or aggregate-atomic lowering changes generated code. A fixed diagnostic coordinate is not generated-code validation. Require valid indexing, reflection, copies and side effects on each backend. |
| R22 | 1 | A cache-hit/borrow optimization, not the filter bug. No isolated workload proves a gain or contention cost. Keep separate from the master-only invalidation. |
| R23 | 1 | A public trust boundary change, not a formatting rename. Require an explicit API/safety decision, consumer migration and contract review, not an isolated unsafe declaration. |
| R24 | 1 | C260 rate problem reproduced (r=.03 reaches 35, r=.5 ends near 2.235). Changing damping units/defaults retunes existing simulations and requires an explicit compatibility choice. |
| R25 | 1 | Depends on extension attachment and existing instance UV arrays. Require a live populated-buffer test through attach, growth and redraw. No extension transplant. |
| R26 | 1 | Dropped-encoder cache validity is broader than asynchronous readback recovery. Need submitted-vs-abandoned pixel evidence for fixed lights. Not included in the map remedy. |
| R27 | 1 | Exposure window for sprites requires both motion magnitude and streak end-point image evidence. A shutter integral on opaque geometry does not verify sprite behavior. |
| R28 | 1 | Moving the old pass assembly is unnecessary for consistent world height. Preserve current external texture and history ownership. |
| R29 | 1 | Path restoration required after a historical module split. The retained renderer compiles its current entry points; no new duplicate aliases. |
| R30 | 1 | Relative-axis projector test is meaningful for differently scaled inputs, but not an independently validated replacement of the current forward-extension policy. |
| R31 | 1 | Requires the proposed asynchronous-preparation lifetime contract. No demonstrated leak or shutdown race on the tested current entry points. Do not make shutdown block speculatively. |
| R32 | 1 | Sampler normalization is separate from already-present shadow-level/gradient constant folding. Require parenthesized positive, invalid and macro cases, not another compiler transplant. |
| R33 | 1 | Selected scope: Bound infinite/large sky distances in software and GPU; not a general invalid-input policy. |
| R34 | 1 | Selected scope: Consume a burst in order; count ONE displayed frame. |
| R35 | 1 | Selected scope: Do not clamp total volume after already flooring the radius. |
| R36 | 1 | Selected scope: Duplicate lineage of capsule mass fix; one implementation only. |
| R37 | 1 | Selected scope: Equivalent percentile correction; applied once per implementation. |
| R38 | 1 | Selected scope: Exact uniform BC7 front door only; no distribution change to non-uniform blocks. |
| R39 | 1 | Selected scope: Map cancellation recovery, not the Readback replacement API. |
| R40 | 1 | Selected scope: Master only: synchronize packed sphere/support queries when the filter changes; feature already corrected. |
| R41 | 1 | Selected scope: Nearest-rank P95 in Garden and Terrain plus render_methods on feature. |
| R42 | 1 | Selected scope: Only the numeric NEON slab reductions. Scalar and SSE2 use independently measured sign ordering; reject the aggregate and later FMA regression. |
| R43 | 1 | Selected scope: Only the wasm ordered slab fold and an ordinary public mask regression; no selection of the preceding triangle/FMA or DAG work. |
| R44 | 1 | Selected scope: Parallel lineage of the BC7 proposal, not a second fitter. |
| R45 | 1 | Selected scope: Rebind resolver and mip reductions for the active HDR generation on same-size screen swap, without C148 ownership migration. |
| R46 | 1 | Selected scope: Reject in-flight and retired samples belonging to a previous view. |
| R47 | 1 | Selected scope: Replace history translation by native epoch invalidation; also reject ONNX outputs from the previous epoch on feature only. |
| R48 | 1 | Selected scope: Same timing objective; current-view bounded backlog, no unbounded drain. |
| R49 | 1 | Selected scope: Scene duration published when post processing is absent. |
| R50 | 1 | Selected scope: Statistics/timer drop recovery preserving channels; also grid demand on feature. |
| R51 | 1 | Selected scope: User diagnostic coordinates after generated declarations; no language semantics change. |
| R52 | 1 | Selected scope: World altitude after zone blending, not a change to authored values. |
| R53 | 1 | See C107. Wide penumbra plateau observed. No paired energy/stability/cost proof of the new 16-tap path on all methods. |
| R54 | 1 | The preceding fused kernel returns 0. The revised kernel returns 15 on the old13 ray, as does the existing renderer. AArch64 instruction emulation only. No duplicate triangle change. |

</details>

<details>
<summary>Selected ideas — 20 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `e5c4bb6b7136` | R34 | C043; C253 | `next/all-audits` | `Feed every completed frame interval to its resolution controller in order` |
| `b89a7c66f356` | R41 | P95 | `next/all-audits` | `Take the 95th percentile of a benchmark at its nearest rank` |
| `704d55cb5664` | R35 | C262 | `next/all-audits` | `Get the inertia of capsules thinner than a millimetre right` |
| `1ef577f7c3d5` | R40 | C072; VOXEL | `next/all-audits` | `Invalidate packed voxel colliders when the query filter changes` |
| `9367fa5ab00d` | R43 | C071; C116 | `next/all-fixes-2` | `Keep parallel box faces in the WebAssembly ray interval` |
| `2c973c2ae0b0` | R49 | C068 | `next/all-fixes-2` | `Populate StageTimers::frame_ms when post-processing is inactive` |
| `d2b6cc620866` | R38 | C105 | `next/all-fixes-2` | `Encode flat BC7 blocks exactly while loading` |
| `0ebdb874d9c0` | R42 | C012; C017; C018; C019; C020; C070; C071; C073; C113; C114 | `next/all-fixes-2` | `Address 7 feedback reviews, NEON SIMD kernels, forward extensions, and shell clipping` |
| `3477d935405f` | R33 | C089 | `next/all-fixes-2` | `Draw the sky when sky_max_distance is infinite` |
| `e598d32cc800` | R51 | C056; C109 | `next/all-fixes-2` | `Name the right line in errors of GLSL with atomics` |
| `b37396184242` | R46 | C043 | `next/all-fixes-2` | `Judge a new view only by its own frames in dynamic resolution` |
| `6b49f414bbad` | R52 | C086; C088 | `next/all-fixes-2` | `Hold the height fog in place when the origin shifts` |
| `819db767a156` | R47 | C039; C086 | `next/all-fixes-2` | `Carry the froxel fog history over a shift of the origin` |
| `a48dbf2aca07` | R44 | C105 | `fix/bc7-flat-blocks` | `Encode flat BC7 blocks exactly while loading` |
| `eca715dfd10a` | R48 | C253 | `fix/lost-gpu-times` | `Keep every GPU time for dynamic resolution` |
| `9e1fe3eb5044` | R37 | P95 | `fix/culling-fog-nan; fix/taa-motion-with-guard` | `Take the 95th percentile of a benchmark at its nearest rank` |
| `9d58b98847f2` | R50 | C208; C209 | `fix/unsent-frame` | `Keep timings and statistics after a frame that was not submitted` |
| `8f9805c3a14d` | R39 | C207; C215 | `fix/unsent-frame` | `Keep streaming after a frame that was not submitted` |
| `680f58085851` | R36 | C262 | `fix/ragdoll-links` | `Get the inertia of capsules thinner than a millimetre right` |
| `e632143e5146` | R45 | C154 | `fix/two-targets` | `Bind the screen that a program put in place` |

</details>

<details>
<summary>agent — 59 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `b06a4321bb18` | R04 | — | `agent/rev-perf` | `Keep the view order of instance rows when the scene blends` |
| `e1a841d4cfa9` | R04 | — | `agent/rev-perf` | `Prewarm the resolve pipeline of the configured stages` |
| `fab12e3ffba3` | R04 | — | `agent/rev-perf` | `Request projected texture demand once per image` |
| `36db59f575f8` | R04 | — | `agent/rev-perf` | `Allocate shadow maps only for views that render them` |
| `2cc5feaada35` | R04 | — | `agent/rev-perf` | `Ask the allocator for 16 to 64 MiB blocks` |
| `3bc8aff83d64` | R04 | — | `agent/rev-perf` | `Swap the lighting extractor without allocating` |
| `3b2bbaa07311` | R04 | — | `agent/rev-perf` | `Issue each shadow stream as one multi-draw` |
| `360ad4319493` | R04 | — | `agent/rev-perf` | `Draw whole instances front to back` |
| `4f4fa33149ee` | R04 | — | `agent/rev-perf` | `Skip the cloud noise below the horizon` |
| `169c81f08ab4` | R04 | — | `agent/rev-perf` | `Filter GTAO per traced sample from group-shared taps` |
| `77ebc246b986` | R04 | — | `agent/rev-perf` | `Compile the lighting resolve for the stages and debug view it runs` |
| `bd5cabd899ba` | R04 | — | `agent/rev-perf` | `Give the lighting resolve its raster position again` |
| `b83b7036ee66` | R04 | — | `agent/rev-perf` | `Build the culling, volumetric and resolve pipelines on separate threads` |
| `70a21ccd0482` | R04 | — | `agent/rev-perf` | `Compile the forward-lit pipelines on first use` |
| `d0256f005242` | R03 | — | `agent/rev-perf` | `Summarise live Vulkan resources of an audit run` |
| `5b349da5195a` | R03 | — | `agent/rev-shader` | `Audit report: shader compiler, devtools, GPU setup, examples, tests` |
| `c4ca68db5f53` | R03 | — | `agent/rev-shader` | `Audit: mutation and layout scripts with results` |
| `c6e9a4b0b734` | R03 | — | `agent/rev-perf` | `Pin audit runs to the performance cores` |
| `5f71fd620248` | R04 | — | `agent/rev-shader` | `Audit fix sketches: one statement per TSL atomic, verify emitted WGSL; device, TSL fuzz probes` |
| `2490ae115ea2` | R04 | — | `agent/rev-perf` | `Add pipeline-statistics and A/B comparison scripts to the whole-frame audit` |
| `1587b0d93652` | R03 | — | `agent/rev-shader` | `Audit PoCs: node material parity, hostile devtools clients` |
| `0c3abb42fb14` | R12 | — | `agent/rev-shader` | `Audit PoCs: TSL and GLSL wrong-code probes, differential fuzzer, backend matrix, timestamp coverage` |
| `989a38e8fb7e` | R03 | — | `agent/rev-core` | `Extend core audit probes: pool split break-even, prior-item status, cloud statistics, shared GPU scene` |
| `c276251501fc` | R04 | — | `agent/rev-perf` | `Trace large allocations per call site in the audited examples` |
| `dce04dc22f5b` | R04 | — | `agent/rev-perf` | `Add the whole-frame audit tools: Vulkan timeline layer, frame marks, headless size option` |
| `841e4672af88` | R04 | — | `agent/rev-core` | `Prototype fixes: short move history, no instanced rebuild on camera moves, cloud projection shift, wake sleeping helpers` |
| `f8e5f2d01108` | R03 | — | `agent/rev-anim` | `Add mesh contact PoC, camera drift case and the shadow fix patch` |
| `9bac8ee6ef3c` | R04 | — | `agent/rev-perf` | `Copy the mapped normal out of the surface before passing it by reference, so SPIR-V translation finds its pointer` |
| `1ac3186840bf` | R03 | — | `agent/rev-core` | `Add core audit probes for soundness, parity, pool, picking and frame cost` |
| `1f4da3479ff3` | R12 | — | `agent/rev-anim` | `Add audit PoCs for animation, skinning, envelopes and collision` |
| `79aab401b29d` | R03 | — | `agent/rev-lighting` | `Record InstancedMesh shadow fix trial that keeps the shipped tests green` |
| `9d9c9089e36b` | R03 | — | `agent/rev-lighting` | `Audit lighting: separate settle and layer-reuse gates for skinned casters; record InstancedMesh fix trial` |
| `4cfb6f07fb02` | R04 | — | `agent/rev-lighting` | `Audit lighting PoCs: light grid budget, probe accuracy, fog history, settle A/B and naga pointer fix` |
| `227ad391202c` | R04 | — | `agent/rev-vgeom` | `Audit vgeom re-audit: GPU truncation, occlusion fuzz, pool limit and texture shift PoCs with results` |
| `707c2e729335` | R04 | — | `agent/rev-post` | `Scale the SSR depth slab with the refined ray step` |
| `78283f85e434` | R04 | — | `agent/rev-post` | `Pass material normals through a local for the SPIR-V backend` |
| `aa7eab64f9e6` | R03 | — | `agent/rev-post` | `Extend temporal audit PoCs with motion, meter, cloud and SPIR-V probes` |
| `ea18be9b31fb` | R03 | — | `agent/rev-assets` | `Rename fuzzer RNG step` |
| `51fbae8df268` | R04 | — | `agent/rev-assets` | `Audit PoCs reproduce on unmodified production sources; add sibling cases` |
| `66f202f19b73` | R04 | — | `agent/rev-assets` | `Prototype: on-device demotion, read-ahead and address hashing for residency` |
| `f95c5c684552` | R04 | — | `agent/rev-gates-poc` | `Copy the mapped normal out of the surface before passing it by reference, so SPIR-V translation finds its pointer` |
| `c715efcd7c6c` | R04 | — | `agent/rev-assets` | `Audit PoCs: KTX2 fuzz, streamed content readback, baker cost; proof fix for the lit shader on SPIR-V` |
| `a62e2b384d7b` | R04 | — | `agent/rev-assets` | `Audit PoCs: residency, workers, parser fuzz, glTF conformance, mips, Vulkan lit pipeline` |
| `7f845cac49f1` | R04 | — | `agent/rev-vgeom` | `Proof fix: pass the mapped normal through a local so the lit shader compiles to SPIR-V` |
| `e70cee5af2da` | R04 | — | `agent/rev-vgeom` | `Audit vgeom re-audit: port the harness to 2aecab7, add degenerate input, real assets and kernel parity` |
| `e814fc192972` | R12 | — | `agent/rev-post` | `Add temporal and post audit PoCs` |
| `a96992275c4c` | R04 | — | `agent/rev-lighting` | `Audit lighting PoCs: port prior probes and add shadow-cache, receiver-plane and material tests` |
| `9b40a2c1eab8` | R03 | — | `agent/audit-frame-path` | `Add thread spawn benchmark used for the F6 frame-path finding` |
| `8fb6b91b33d3` | R03 | — | `agent/audit-vg-gpu` | `Audit probe: clippy is_multiple_of` |
| `bb914dcb7371` | R04 | — | `agent/audit-vg-gpu` | `Audit virtual geometry GPU runtime: per-cascade shadow split, crown and far-cascade variants with shadow-map parity, pool repack overrun PoC` |
| `d1e98bab5b6e` | R03 | — | `agent/audit-vg-build` | `Audit vg-build: final baseline run and single-thread meshoptimizer comparison` |
| `df0b6a17d7dd` | R04 | — | `agent/audit-vg-gpu` | `Audit virtual geometry GPU runtime: per-pass shadow timers, ctrl readback, ortho cone PoC, virtual crown A/B` |
| `ba573dec99f7` | R04 | — | `agent/audit-frame-path` | `Audit frame path: allocation counter, phase timers and A/B knobs for per-frame CPU and shadow costs` |
| `a2154f4136dc` | R03 | — | `agent/audit-simd` | `Audit probes: thread-split break-even, cross-crate call cost, garden syscall counts` |
| `e5faf3fe3767` | R03 | — | `agent/audit-vg-build` | `Audit vg-build: results, fix patches (seam lock, root open border), parity and perf PoCs` |
| `99d1cf3f7e34` | R04 | — | `agent/audit-vg-build` | `Add virtual-geometry build audit PoCs: DAG invariants, cut cracks, error honesty, scale, profile, determinism, folds, parent truncation, meshoptimizer reference bench` |
| `3d7fe6fa4b18` | R03 | — | `agent/audit-simd` | `Audit probes: per-call fixed cost of sphere culling per level` |
| `7bfa9d55af7d` | R03 | — | `agent/audit-simd` | `Add CPU SIMD audit probes: parity, conservativeness, f16, rcp, cull, threads, EPOS, splat fix, FMA` |
| `a1bd8c23e1cb` | R04 | — | `agent/audit-vg-gpu` | `Audit virtual geometry GPU runtime: CPU models of cone cull, LOD prune, Hi-Z footprint, stream stamps; upload instrumentation` |

</details>

<details>
<summary>docs — 1 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `de0efaf5351b` | R04 | — | `docs/exposure-percentiles` | `Tell what exposure does when it keeps every sample` |

</details>

<details>
<summary>feat — 8 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `ed7fd4cbb460` | R02 | C018 | `feat/0.1.15-feedback-fixes-simd-and-features` | `Resolve 0.1.15 feedback reviews with SIMD kernels and opt-in features` |
| `7da90c41d6b6` | R05 | C129; C174 | `feat/compile-ahead` | `Let the browser check forget the pipelines it waited for` |
| `ddbb46467bdc` | R05 | C128; C175 | `feat/web-rest` | `Ask for the frames that the browser check waits for in a pause` |
| `fa9917952436` | R02 | C129; C174 | `feat/compile-ahead` | `Compile the first frame's pipelines while the files load` |
| `3d08595e9fc6` | R02 | C128; C175 | `feat/web-rest` | `Rest in the web example, and check a page that rests` |
| `cf440be854c4` | R02 | C128; C175 | `feat/web-rest` | `Let a page draw nothing while nothing on it changes` |
| `a45107a2296e` | R02 | C147; C176; C177 | `feat/scene-ahead; fix/two-targets; fix/weak-device` | `Prepare the next scene in portions while another one is drawn` |
| `b0194f752d21` | R02 | C063 | `feat/scene-ahead; fix/two-targets; fix/weak-device` | `Draw light maps on clusters when no other surface has baked light` |

</details>

<details>
<summary>fix — 1–100 of 309</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `7f681d2ace81` | R03 | — | `fix/cloud-bindings` | `Note clouds after a refused frame in the changelog` |
| `9ca828234586` | R02 | C031 | `fix/cloud-bindings` | `Bind cloud buffers anew after a refused frame` |
| `b39c30e62e35` | R03 | C024 | `fix/box-culling` | `Note the fix in the changelog` |
| `65cb60fa698e` | R03 | C022 | `fix/lamp-material` | `Note the fix in the changelog` |
| `9f7881c7020d` | R02 | C024; C071 | `fix/box-culling` | `Cull boxes with SIMD exactly as the scalar test does` |
| `68a4132b2b18` | R02 | C022; C224 | `fix/lamp-material` | `Draw a lamp shadow again when a movable mesh gets another material` |
| `3cc2f07684fd` | R03 | — | `fix/node-roughness` | `Note the roughness of NodeMaterial in the changelog` |
| `dfa2a6410a9c` | R03 | C042 | `fix/constant-defaults` | `Describe the default value of a constant_id` |
| `292c96253f3f` | R02 | C042 | `fix/constant-defaults` | `Refuse two default values of one constant_id in GLSL` |
| `fac3f35e2281` | R03 | C023 | `fix/lamp-seams` | `Note the fix in the changelog` |
| `114ded829002` | R02 | C023; C222 | `fix/lamp-seams` | `Close the seams between the shadow maps of a point light` |
| `c96510b2dc07` | R04 | — | `fix/node-roughness` | `Shade the woodland of the garden benchmark as its TSL twin` |
| `3c5bbd9d7731` | R02 | C049 | `fix/node-roughness` | `Draw NodeMaterial roughness below 0.08 as 0.08` |
| `ce1e42c682aa` | R04 | — | `fix/node-roughness` | `Leave the environment out of the roughness of a NodeMaterial` |
| `1db2f27de4a5` | R03 | — | `fix/fog-in-view` | `Describe which fog volumes take a place` |
| `dc2703b3d380` | R03 | — | `fix/mirrored-colliders` | `Note the mirrored collider fix in the changelog` |
| `44d192aeb6fa` | R02 | C076 | `fix/mirrored-colliders` | `Keep the outside of mirrored faces in colliders and picks` |
| `33f69ba0b1bd` | R02 | C079 | `fix/fog-in-view` | `Let only fog volumes in view take one of the 256 places` |
| `921c4965de35` | R03 | C083; C094 | `fix/grid-index-size` | `Describe the size check of grid indices` |
| `0369d46acd4c` | R02 | C094 | `fix/grid-index-size` | `Do not let the size of a grid index list wrap` |
| `be40bdc4ffcb` | R03 | C092 | `fix/liquid-tables` | `Describe the checks of a liquid` |
| `4b489aa4b424` | R02 | C092 | `fix/liquid-tables` | `Check the range of a liquid scan against its slices` |
| `557738835301` | R02 | C092 | `fix/liquid-tables` | `Check the bucket tables of a liquid before they are read unchecked` |
| `2051979ef3f2` | R02 | C091; C092 | `fix/liquid-tables` | `Take the row pointer of a liquid step anew for each pass` |
| `f9185d6cbbe6` | R03 | C083 | `fix/hash-slices` | `Describe the checks of a spatial hash` |
| `65bdedf51d72` | R02 | C083 | `fix/hash-slices` | `Do not let the start of a hash scan range wrap` |
| `d96bb8a8d9fd` | R02 | C083 | `fix/hash-slices` | `Move the scans of the spatial hash into their own module` |
| `ae77974ecf26` | R02 | C083 | `fix/hash-slices` | `Check what a spatial hash reads and writes where it is entered` |
| `ef0684058fee` | R02 | C015; C227 | `fix/core-soundness` | `Say what a caller of the trusted scene shader vouches for` |
| `9586ae7a2bed` | R02 | C227 | `fix/core-soundness` | `Keep bounds checks in cloud shaders that are not the engine's own` |
| `8088ada001bb` | R08 | — | `fix/core-soundness` | `Do not let the size of a grid index list wrap` |
| `0794a7fedf78` | R08 | — | `fix/core-soundness` | `Check the range of a liquid scan against its slices` |
| `34d91cb3cbd6` | R08 | — | `fix/core-soundness` | `Check the bucket tables of a liquid before they are read unchecked` |
| `a07d593294f0` | R02 | C172 | `fix/instance-flags` | `Let WGPU_DEBUG reach every example` |
| `503e04d85e86` | R02 | C111; C172; C181 | `fix/unfit-adapter` | `Pass over a graphics card that Vela cannot draw with` |
| `ead38cb12d89` | R08 | — | `fix/grid-slices` | `Do not let the start of a hash scan range wrap` |
| `6389b496511d` | R05 | — | `fix/compare-target-dir` | `Build in CARGO_TARGET_DIR in vela-compare` |
| `430c04d95920` | R08 | — | `fix/grid-slices` | `Move the scans of the spatial hash into their own module` |
| `2da57bf16d6f` | R02 | C241 | `fix/gltf-refusals` | `Say who tells of the glTF extensions that are ignored` |
| `b8a1e2151bcb` | R02 | C241 | `fix/gltf-refusals` | `Take glTF files that require animation pointers or XMP` |
| `b21dbb48383e` | R08 | — | `fix/core-soundness` | `Take the row pointer of a liquid step anew for each pass` |
| `600ab014cc76` | R02 | C241 | `fix/gltf-refusals` | `Take glTF files that require a material extension` |
| `f7a1715e9acf` | R02 | C242 | `fix/gltf-refusals` | `Never bake a skin that .vanim cannot be read with` |
| `685e30ea6149` | R02 | C188 | `fix/anim-import` | `Take glTF primitives without joints on a skinned node` |
| `edadb3360a5a` | R02 | C189 | `fix/anim-import` | `Scale glTF rotations that are not of length one` |
| `f92fa86780ca` | R04 | — | `fix/anim-import` | `Take glTF meshes with uneven morph targets` |
| `4cb8c946a7fa` | R02 | C191 | `fix/anim-import` | `Give a glTF vertex without weights to its first joint` |
| `ad6ea80a2cf5` | R02 | C192 | `fix/anim-import` | `Play glTF keys that share one time as a jump` |
| `46cc87415575` | R02 | C193 | `fix/anim-import` | `Keep an animation when the keys of one channel are bad` |
| `b47d06103de0` | R02 | C194 | `fix/anim-import` | `Leave out glTF animation channels that move nothing known` |
| `529290666f3f` | R03 | C218 | `fix/cookie-roll` | `Tell that a cookie with a shadow gets smaller` |
| `f9f873f7c5c7` | R02 | C218 | `fix/cookie-roll` | `Keep the cookie of a spot light in place` |
| `d09b2d79bc3c` | R08 | — | `fix/grid-slices` | `Check what a spatial hash reads and writes where it is entered` |
| `a6559af5c70d` | R02 | C082 | `fix/colony-bounds` | `Check a sphere grid and a bead field where their public data is read` |
| `317cbc6fa899` | R02 | C200 | `fix/audio-steps` | `Ramp a change of SendGain` |
| `1a219bbd8308` | R02 | C198; C199 | `fix/audio-steps` | `Fade the HRTF filter in and out` |
| `c08de015f093` | R02 | C198; C199; C200 | `fix/audio-steps` | `Move ramps and sends out of the audio crate root` |
| `ae41c514bd5d` | R02 | C197 | `fix/audio-budget` | `Forget the place of a voice that stops sounding by itself` |
| `e9b8896eb0a7` | R02 | C285 | `fix/streaming-budget` | `Load cluster groups under any upload budget` |
| `00e6410a18ac` | R02 | C235 | `fix/empty-world` | `Answer queries of an empty or changed world instead of reading past its end` |
| `c47b4b65ff75` | R02 | C198 | `fix/audio-budget` | `Rank a stopping voice by what is left of its fade` |
| `a0f061ee0108` | R02 | C197 | `fix/audio-budget` | `Fade voices that lose or regain their place in the budget` |
| `1ece38bf326b` | R02 | C081 | `fix/colony-bounds` | `Check the lists of a colony before its step reads them unchecked` |
| `f4d7e9dc5ec6` | R02 | C257; C264 | `fix/lying-capsule` | `Do not take a full list of near floors for all of them` |
| `0a390dc5aa2f` | R02 | C297 | `fix/wasm-unused` | `Build the shadow box test for a browser without warnings` |
| `2f2207191067` | R02 | C186 | `fix/aetherloom-drag-hit` | `Find the moment of an Aetherloom contact under strong drag` |
| `10c982188575` | R02 | C257; C264; C265 | `fix/lying-capsule` | `Leave the ground beside a lift at rest` |
| `58c26bbe52e5` | R02 | C206; C213 | `fix/cloud-buffers` | `Draw everything else when a buffer that all clouds share is too small` |
| `7c55a8ea2801` | R02 | C286 | `fix/taa-transparent` | `Leave no trail behind transparent surfaces under TAA` |
| `aa77203f68c7` | R04 | — | `fix/glsl-global-init` | `Say what to check in GLSL globals after an update of naga` |
| `7fca20bd83d3` | R05 | — | `fix/compare-order` | `Build every example of one side before the other in vela-compare` |
| `8fe2ab8b8785` | R12 | — | `fix/glsl-global-init` | `Store the initial values of GLSL globals that are not constant` |
| `641a53cde720` | R02 | C236 | `fix/etc2-colour` | `Add the differential mode and a search of bases to ETC2` |
| `64cb51f60b9e` | R02 | C236 | `fix/etc2-colour` | `Keep the mean colour of flat ETC2 blocks` |
| `f9ee1565d938` | R02 | C038; C257; C265 | `fix/lying-capsule` | `Carry ragdolls along with a floor that moves` |
| `fd7d65e63287` | R02 | C049 | `fix/node-roughness-floor` | `Draw NodeMaterial roughness below 0.08 as 0.08` |
| `ba91b8f9cafe` | R04 | — | `fix/glsl-block-member-error` | `Refuse a GLSL global that is taken for a member of a later block` |
| `19997f715536` | R05 | — | `fix/compare-target` | `Build the base of vela-compare in a target folder of its own` |
| `a18c331db08a` | R04 | — | `fix/node-environment` | `Shade the woodland of the garden benchmark as its TSL twin` |
| `d2e50f388b9f` | R02 | C048 | `fix/node-environment` | `Leave the environment out of the roughness of a NodeMaterial` |
| `d6fc0a509277` | R04 | — | `fix/glsl-repeated-names` | `Refuse a global GLSL name that is declared twice` |
| `03ccfff01d89` | R07 | — | `fix/glsl-repeated-names` | `Declare the layer of the static shadow maps once` |
| `1696788f68ee` | R07 | — | `fix/planet-example` | `Shade the planet of the shaders example as the engine does` |
| `663fc1c6d3be` | R04 | — | `fix/bc1-flat-blocks` | `Keep the mean colour of nearly flat BC1 blocks` |
| `d5ed2b9da6cc` | R02 | C030; C232; C270 | `fix/one-dimension-dispatch` | `Test, scatter and batch more than 4,194,240 draws` |
| `7decc7c8afdc` | R02 | C239 | `fix/glsl-in-out-names` | `Refuse a GLSL input and output of the same name` |
| `8cf19cf696d3` | R02 | C217 | `fix/cloud-point-motion` | `Move small cloud points with their own cloud` |
| `92149535cfbc` | R02 | C282 | `fix/shutter-edge` | `Let the shutter blur past the outline only on request` |
| `d0fd885fe2de` | R02 | C226 | `fix/foreign-lamp-shadow` | `Draw a lamp's map again when a new geometry has the address of the old one` |
| `bd9377c92089` | R04 | — | `fix/bloom-odd-size` | `Weigh every pixel the same in the first step of bloom` |
| `806b3296fa47` | R02 | C257; C264 | `fix/lying-capsule` | `Hold a link that lies on a floor at both ends` |
| `39147bdd6017` | R02 | C283 | `fix/shutter-edge` | `Blur by the shutter over the way itself` |
| `881b58ebd6ec` | R04 | — | `fix/taa-motion` | `Project once where TAA exports the motion of a texel` |
| `317f378d7343` | R02 | C226 | `fix/foreign-lamp-shadow` | `Draw the shadow maps of a lamp again only for what is in them` |
| `3478353739c1` | R02 | C280 | `fix/taa-motion` | `Take the nearest corner itself at a TAA edge` |
| `24861df81a26` | R02 | C280 | `fix/taa-motion` | `Take the history of a TAA edge as it is` |
| `3ad811d3a13c` | R02 | C204 | `fix/caster-rows` | `Keep the shadow pages to the rows of a full instance table` |
| `cbcdd4de7fcf` | R02 | C153 | `fix/weak-device` | `Learn what a shader needs from the check of its WGSL` |
| `4e6dc0ad14aa` | R02 | C204 | `fix/caster-rows` | `Drop only the shadow pages that a changed caster touches` |
| `e6b4b7dcd9ae` | R02 | C180; C233 | `fix/dag-group-limit` | `Count the virtual geometry that finds the queues of groups and tiles full` |

</details>

<details>
<summary>fix — 101–200 of 309</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `c1b98e70e5a8` | R02 | C232 | `fix/dag-group-limit` | `Cull more than 4,194,240 clusters, tiles or whole instances` |
| `ad83d3a052ec` | R02 | C231 | `fix/dag-group-limit` | `Draw more than 524,280 groups of virtual geometry` |
| `b83601479de2` | R02 | C274 | `fix/ragdoll-links` | `Carry the whole body along with a floor that moves` |
| `b5cd35c77d10` | R07 | — | `fix/far-boxes` | `Say how far transform_box may round` |
| `48bf225007eb` | R02 | C213 | `fix/unsent-frame` | `Name both kinds of drawn shadow layers in every feature set` |
| `3015b4e5c2a4` | R02 | C267 | `fix/no-bench-batch-2` | `Name the layers of a list's instances instance_layers` |
| `754803964bbc` | R15 | — | `fix/unsent-frame` | `Read finished cloud and page readbacks in one condition` |
| `cfbf0ea27492` | R04 | — | `fix/far-boxes` | `Let the box of a cloud hold its spheres far from the origin` |
| `79f5fde85fc3` | R15 | — | `fix/unsent-frame` | `Format the occlusion readback` |
| `6967e97d7e93` | R15 | — | `fix/unsent-frame` | `Read finished occlusion counts in one condition` |
| `fb8aeb206a65` | R03 | — | `fix/unsent-frame` | `Say what is known of the fog after a dropped first frame` |
| `be5c080a5600` | R02 | C204 | `fix/stale-shadow-rows` | `Redraw the old place of a static caster whose row had changed` |
| `55ece23b9c86` | R26 | — | `fix/unsent-frame` | `Draw the fixed layer of a lamp again when the frame that drew it was dropped` |
| `0e85eaae1037` | R02 | C274 | `fix/ragdoll-links` | `Know where a floor was in the first tick it moves` |
| `c334b30c5028` | R02 | C246 | `fix/jump-height` | `Say what delta means in sweep_integrated` |
| `1dd4c42fe6a1` | R02 | C250 | `fix/link-energy` | `Take the bounce of a body for the link guard as the sweep does` |
| `3d45c29a0ad1` | R02 | C250 | `fix/link-energy` | `Guard the same links after a bounce in any order` |
| `a9f4e27bf6a1` | R02 | C261 | `fix/ragdoll-links` | `Skip the blocks that are zero past a loose ball joint` |
| `212d18963174` | R02 | C259 | `fix/ragdoll-links` | `Let only what carries a ragdoll stop its fall` |
| `6bb44bf2556d` | R04 | — | `fix/culling-fog-nan` | `Let TAA average the noise of ambient occlusion, contact shadows and shafts` |
| `4420be6d87ab` | R02 | C230 | `fix/culling-fog-nan; fix/taa-motion-with-guard` | `Keep a broken pixel out of the TAA history and the bloom` |
| `9e71c7d6651e` | R02 | C267 | `fix/no-bench-batch-2` | `Look up the layers of a list once for a ray` |
| `e2834a7637a1` | R02 | C152; C183 | `fix/hierarchy-room` | `Tell of large texture arrays that a program fills itself` |
| `8ecdfd4e2565` | R04 | — | `fix/far-boxes` | `Let boxes hold their vertices far from the origin` |
| `c9ebf2d2b69b` | R02 | C062 | `fix/hierarchy-rollback` | `Give back the buffers of a cluster hierarchy that did not fit` |
| `ba2b29e011c3` | R02 | C063 | `fix/mapped-clusters` | `Draw light maps on clusters when no other surface has baked light` |
| `6e0ce29d5713` | R03 | — | `fix/glsl-contracts` | `Say that textureGrad of a shadow map reads level 0` |
| `a726f632df9b` | R02 | C229 | `fix/culling-fog-nan; fix/taa-motion-with-guard` | `Keep the history of the froxel fog while TAA jitters the camera` |
| `6d8251be5cf4` | R02 | C228 | `fix/culling-fog-nan; fix/taa-motion-with-guard` | `Cull boxes with SIMD exactly as the scalar test does` |
| `9187871a7f82` | R02 | C063; C140; C268 | `fix/too-large-mesh` | `Refuse larger hierarchies without another search of the pages` |
| `03369f290df8` | R03 | C249 | `fix/jump-height` | `Keep the jump speed formula from the root of a negative number` |
| `7ec5f7f62afb` | R02 | C185 | `fix/aetherloom-moving-source` | `Resolve what happens to routed Aetherloom particles within their tick` |
| `e2ed8ff590c1` | R03 | C293 | `fix/tsl-loop-invariants` | `Say where TSL computes a cheap value for a branch in a loop` |
| `3e8582efedfd` | R07 | — | `fix/glsl-contracts` | `See the layout of std140 blocks that are declared as an array` |
| `94e11e3fb2d2` | R02 | C138 | `fix/glsl-error-lines` | `Name the file and line of a refused shadow level and std140 block` |
| `e00b689907e1` | R02 | C138 | `fix/glsl-error-lines` | `Keep the places of GLSL that is written out again` |
| `a3dca7db8786` | R02 | C165; C245 | `fix/streaming-at-limit` | `Let the first cut of a hierarchy displace more than the leaves` |
| `38d80f3bfbeb` | R32 | — | `fix/glsl-contracts` | `See the level of a shadow map whose sampler is in parentheses` |
| `1069edd5a8db` | R02 | C234 | `fix/dead-particles` | `Spend nothing on GPU particles that were never born` |
| `d479633a4048` | R02 | C145; C271 | `fix/page-light-room` | `Upload no baked light for objects whose records have no room` |
| `50e96bb44eef` | R02 | C163; C165; C244 | `fix/streaming-at-limit` | `Spare the pages of cached shadows when a hierarchy needs room` |
| `e406e8144ff7` | R02 | C063; C140; C268; C294 | `fix/too-large-mesh` | `Try a refused hierarchy again when streamed pages leave` |
| `1c693d32b3d0` | R04 | — | `fix/aetherloom-moving-source` | `Say when a custom module of Aetherloom runs` |
| `cc645dc92920` | R02 | C184 | `fix/aetherloom-moving-source` | `End the contacts of an Aetherloom particle between two surfaces` |
| `c641fc5d4e2f` | R02 | C184 | `fix/aetherloom-moving-source` | `Move a pushed Aetherloom particle to where it touches` |
| `c5084a44590d` | R02 | C184 | `fix/aetherloom-moving-source` | `Keep the impacts of pushed Aetherloom particles under heavy drag` |
| `d8e93d3645e3` | R02 | C296 | `fix/voxel-cache-contacts` | `Count the outlines of a voxel block in 32 bits` |
| `aab934668b53` | R02 | C180 | `fix/lost-triangle-count` | `Check at build time that every shadow cascade has its count of lost triangles` |
| `d2aa3672966f` | R02 | C180 | `fix/lost-triangle-count` | `Count the triangles that the queue of the late phase leaves out` |
| `d39b670ab829` | R02 | C023; C222 | `fix/lamp-edge-redraw` | `Close the seams between the shadow maps of a point light` |
| `d265e5b9e8e3` | R02 | C296 | `fix/voxel-cache-contacts` | `Give large spheres voxels of their own size` |
| `8239ff276b5c` | R02 | C296 | `fix/voxel-cache-contacts` | `Keep dynamic colliders when the voxel cache empties itself` |
| `e77d09e7130f` | R02 | C267 | `fix/no-bench-batch-2` | `Keep the layers of a mesh with every copy of a render list` |
| `419cbd0f7f3f` | R02 | C234 | `fix/dead-particles` | `Stop dead GPU particles in the pass that ends the last one` |
| `991b21765600` | R04 | — | `fix/short-download` | `Let the caller choose between an estimate and an exact length of a file` |
| `fc6deb2131c0` | R05 | C202 | `fix/busy-pool` | `Say why the thread tests run one at a time` |
| `2200ecdcf8ae` | R04 | — | `fix/no-bench-batch-2` | `Never cast more occlusion rays than the budget` |
| `8d1c5074fa28` | R19 | — | `fix/taa-motion` | `Skip the look around in TAA with exported motion where nothing moves` |
| `3bc90b406e07` | R19 | — | `fix/taa-motion` | `Keep TAA edges out of the motion that is still being exported` |
| `2910fa0673fd` | R05 | — | `fix/compare-more-examples` | `Compare a time only with the same time of the other build` |
| `5f112dfecb9b` | R05 | — | `fix/compare-more-examples` | `Ask both builds whether they run without the panel` |
| `50c743eea77c` | R05 | — | `fix/compare-more-examples` | `Read the times of an example that writes outside ASCII` |
| `cce80414fade` | R02 | C210 | `fix/unsent-frame` | `Keep the fog history of the last submitted frame` |
| `cb3e304ead02` | R02 | C211 | `fix/unsent-frame` | `Keep the post history of the last submitted frame` |
| `79d2541e7f56` | R02 | C212 | `fix/unsent-frame` | `Draw shadow layers again when their frame was not submitted` |
| `fdfcf305b938` | R02 | C213 | `fix/unsent-frame` | `Write instances again when their frame was not submitted` |
| `4d4e3f430e32` | R02 | C214 | `fix/unsent-frame` | `Take the pose of a skin again when its frame was not submitted` |
| `2d43e70ca4d3` | R02 | C211; C213; C215; C216 | `fix/unsent-frame` | `Tell an encoder that was dropped from one that was submitted` |
| `f2abef1dd7c0` | R04 | — | `fix/ragdoll-links` | `Keep light ragdoll links between heavy ones stable` |
| `e69309a39ac6` | R02 | C137 | `fix/shadow-fetch` | `Read a depth texture in GLSL without comparing` |
| `fc66f888ea69` | R05 | — | `fix/web-check` | `Give the browser check without a GPU ten minutes` |
| `91f1fb64283d` | R05 | — | `fix/web-check` | `Let earlier mouse moves arrive before the check measures a turn` |
| `0ad46cd078e6` | R05 | — | `fix/web-check` | `End a step of the browser check also when no frame comes` |
| `7a0e6a7e1d88` | R05 | — | `fix/web-check` | `Hold a slow file in the browser check until frames were drawn` |
| `b7bf4c3f54e6` | R02 | C277 | `fix/shadow-reset` | `Bake shadow pages before the movable layers are collected` |
| `e614ab277de1` | R13 | — | `fix/two-targets` | `Keep shafts, froxels and their history with the screen` |
| `e7088f09605b` | R04 | — | `fix/ragdoll-links` | `Let light ragdoll links swing at the right period` |
| `b690da4d263c` | R02 | C260 | `fix/ragdoll-links` | `Damp the spin of a ragdoll link by rate, not by mass` |
| `1c66a6e27f88` | R13 | — | `fix/two-targets` | `Keep the depth pyramid with the screen` |
| `d98d731ee836` | R13 | — | `fix/two-targets` | `Keep the target of baked light with the screen` |
| `f26b9d8b5fba` | R02 | C279 | `fix/taa-motion` | `Search for edges in TAA only where the history needs it` |
| `0344c39eea3e` | R02 | C181 | `fix/weak-device` | `Tell the page what the graphics card lacks` |
| `1aa31dd8ebfe` | R02 | C181 | `fix/weak-device` | `Name what a refused shader of the engine needs` |
| `81241134a111` | R02 | C181 | `fix/weak-device` | `Say what a graphics card lacks for the enabled features` |
| `765f940b124d` | R02 | C295 | `fix/row-table; fix/two-targets` | `Keep the row table of a scene that lost its last InstancedMesh` |
| `3436113af524` | R02 | C145; C271; C295 | `fix/page-light-room; fix/two-targets` | `Take the live light where the records of baked light have no room` |
| `0d5f7a92d9fc` | R02 | C145; C271; C295 | `fix/page-light-room; fix/two-targets` | `Take the live light where the pages of the pool have no room for baked light` |
| `ad949105905c` | R04 | — | `fix/thin-floor` | `Keep the links of a ragdoll on their side of a triangle` |
| `d83bd63d61f7` | R02 | C275; C276 | `fix/shadow-layers` | `Keep the shadow bias in metres when the light view gets deeper` |
| `ab38f61c5fba` | R02 | C146; C169 | `fix/two-targets; fix/untextured-clusters` | `Draw a mesh whole where its clusters would lose the maps` |
| `e2a123d5712a` | R04 | — | `fix/skin-error-example` | `Print the error of a skeleton once in the animation example and draw the frame` |
| `082b15267795` | R02 | C275; C276 | `fix/shadow-layers` | `Decide once for a kind of meshes whether it casts` |
| `8f1617bd2ca4` | R02 | C275; C276 | `fix/shadow-layers` | `Fit the shadow map of the core renderer to the layers that cast` |
| `9efffe232068` | R02 | C225 | `fix/lamp-edge-redraw` | `Give the shadow lists of all lamp slots the same room` |
| `dcbc2fc0e095` | R17 | — | `fix/shader-features` | `Name the file and line of GLSL that is lost on the way` |
| `1f2412676019` | R02 | C275; C276 | `fix/shadow-layers` | `Choose the casters of the core renderer by layers` |
| `819d6d5e7da1` | R02 | C225 | `fix/lamp-edge-redraw` | `Allocate the list of resting lamps with the first one` |
| `27df007e98b3` | R02 | C144; C145; C237; C271; C295 | `fix/full-shared-buffers; fix/two-targets` | `Take the live light where baked light has no room or its map is not loaded` |
| `e11c397bd5b2` | R17 | — | `fix/shader-features` | `Refuse GLSL that is lost on the way to WGSL` |
| `90bf1b12f1ba` | R02 | C133; C153 | `fix/shader-features` | `Check shaders against what the device has` |

</details>

<details>
<summary>fix — 201–300 of 309</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `016a6d7bef35` | R02 | C142 | `fix/full-shared-buffers; fix/two-targets` | `Draw the rest of a scene with more clouds than their buffer holds` |
| `222b4947a005` | R02 | C141; C243 | `fix/full-shared-buffers; fix/two-targets` | `Draw the rest of a scene with more instances than the GPU holds` |
| `a10768788615` | R04 | — | `fix/compare-more-examples` | `Judge the CPU time of garden and terrain by the median frame` |
| `b95d6369da92` | R05 | — | `fix/compare-more-examples` | `Let vela-compare build without running` |
| `ee2bd753baa4` | R05 | — | `fix/compare-more-examples` | `Compare examples that print no GPU time` |
| `d15fb8d3fefa` | R02 | C143; C144; C243; C269 | `fix/one-bad-light; fix/two-targets` | `Keep the baked light of a scene when one object has it wrong` |
| `351f61c8664b` | R02 | C026; C063; C140; C143; C243; C268; C294 | `fix/too-large-mesh; fix/two-targets; fix/weak-device` | `Draw everything else when one mesh or cloud does not fit` |
| `f239787340a5` | R02 | C156 | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Give every pool, instance buffer and depth pyramid generations of its own` |
| `99f0a3ebbf35` | R13 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Let the motion passes follow the visibility texture in every frame` |
| `5fa598f356e3` | R02 | C225 | `fix/lamp-edge-redraw` | `Keep the shadow maps of a lamp that leaves the view` |
| `4db85e2d4c4d` | R02 | C240 | `fix/glsl-unused-binding` | `Draw scene shaders that leave a binding of the contract unused` |
| `9c11e025dfb2` | R02 | C220 | `fix/wide-spot-shadow` | `Give wide spots only the shadow slots that no other lamp needs` |
| `718dd03f30d6` | R02 | C202; C203 | `fix/busy-pool` | `Count the helpers that are awake for a job that is alone` |
| `d52df160a012` | R02 | C046; C196 | `fix/area-lamps` | `Keep the rectangle highlight in place on smooth surfaces` |
| `793769f65277` | R02 | C221; C222 | `fix/wide-spot-shadow` | `Leave room for the normal offset in the shadow map of a spot` |
| `f4542ec09f4b` | R02 | C220; C222 | `fix/wide-spot-shadow` | `Shadow the whole cone of a wide spot` |
| `8fc34a9b0d05` | R02 | C272; C273 | `fix/plain-glass` | `Keep the reflection of glass in the plain renderer` |
| `1c3e27d41637` | R02 | C195 | `fix/area-lamps` | `Remove the decay of RectAreaLight` |
| `a4f732932065` | R02 | C196 | `fix/area-lamps` | `Fit the highlight of rectangle lamps to GGX` |
| `c658b3729067` | R02 | C284 | `fix/smooth-reflection` | `Reflect an environment at the roughness of the material` |
| `e76375a16bdf` | R02 | C146; C169; C238 | `fix/silent-untextured; fix/two-targets` | `Refuse a cluster hierarchy that would lose its maps` |
| `31dfd4d28b84` | R02 | C171; C172 | `fix/free-idle-shadow; fix/two-targets; fix/weak-device` | `Free the ambient occlusion and contact shadow textures that are switched off` |
| `0ed86ab2e74c` | R18 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Free the screen targets that a target of the application replaces` |
| `ec083c1ecce6` | R12 | — | `fix/liquid-timestep` | `Make liquid fly the same at any time step` |
| `6648e2191cac` | R02 | C202; C203 | `fix/busy-pool` | `Order the states of the pool's helpers between two callers` |
| `610facf3bf87` | R18 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Free replaced buffers and textures without waiting for the collector` |
| `a907ca5472fc` | R07 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Resize the depth pyramid before the groups that bind it` |
| `b97be4a4f1f9` | R02 | C278 | `fix/short-download` | `Refuse a download that is not as long as it was said to be` |
| `72654f3d02df` | R03 | — | `fix/ragdoll-timestep` | `Say exactly when a ragdoll can still gain energy` |
| `c5faa52bbd01` | R02 | C258 | `fix/ragdoll-timestep` | `Make ragdolls fly and bounce the same at any time step` |
| `d653a2cacf8c` | R02 | C282 | `fix/shutter-edge` | `Fade edges over the way they move in shutter blur` |
| `3db1d1f8f59c` | R02 | C202; C203 | `fix/busy-pool` | `Give every caller of the worker pool a job of its own` |
| `a0eac1e37bf9` | R02 | C178 | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Reserve exactly as much geometry as a scene needs` |
| `a4b01dfc0c74` | R02 | C281 | `fix/taa-motion` | `Keep the sharp history of TAA from ringing black` |
| `adc930fb0b78` | R02 | C250 | `fix/link-energy` | `Leave the link guard off in scenes without links` |
| `481a819ddf5f` | R02 | C171; C172 | `fix/free-idle-shadow; fix/idle-shadow-memory; fix/two-targets; fix/weak-device` | `Take no textures for occlusion that is switched off` |
| `624a20743bd5` | R02 | C171 | `fix/free-idle-shadow; fix/idle-shadow-memory; fix/two-targets; fix/weak-device` | `Make the shadow maps of the sun when it first shines` |
| `cd0eae6d0f4e` | R02 | C249; C250 | `fix/link-energy` | `Stop links from adding energy at uneven ticks and after bounces` |
| `bbdcd80365db` | R05 | — | `fix/gpu-suite-features` | `Ask for glsl, input and gpu where the tests use them` |
| `4a5501c901c0` | R05 | — | `fix/gpu-suite-features` | `Build the engine tests without clouds or virtual-geometry` |
| `a3e441b2b298` | R02 | C279; C280 | `fix/taa-motion` | `Follow the nearest surface at edges in TAA` |
| `8d7410a5ef45` | R02 | C022; C224 | `fix/lamp-shadow-material` | `Draw a lamp shadow again when a movable mesh gets another material` |
| `0467d74ff0e4` | R02 | C138 | `fix/glsl-error-lines` | `Name the file and line of a GLSL error behind an include` |
| `5b9227f4513b` | R03 | C170 | `fix/free-replaced; fix/idle-skin-shadow; fix/two-targets; fix/weak-device` | `Say in the lighting guide when a deforming caster keeps its lamp shadow` |
| `0dc0916d6ef5` | R02 | C293 | `fix/tsl-loop-invariants` | `Compute TSL literals among themselves with 32 bits` |
| `a61234bd4fd2` | R02 | C170 | `fix/free-replaced; fix/idle-skin-shadow; fix/two-targets; fix/weak-device` | `Draw the shadows of a held pose once` |
| `b737c3570a39` | R04 | — | `fix/aetherloom-moving-source` | `Let an Aetherloom source move between steps` |
| `8f5253c7e519` | R02 | C293 | `fix/tsl-loop-invariants` | `Compute what a loop does not change once in TSL` |
| `76c1ee5571f9` | R02 | C079 | `fix/lost-fog-volumes` | `Let only fog volumes in view take one of the 256 places` |
| `6659a1785e69` | R02 | C219; C221; C223 | `fix/lamp-shadow-distance` | `Keep lamp shadows at a distance` |
| `13afc7131ccc` | R02 | C184 | `fix/aetherloom-timestep` | `Make Aetherloom behave alike at any frame rate` |
| `283f2accdb59` | R02 | C292 | `fix/tsl-branch-work` | `Compute a shared TSL expression in the block that needs it` |
| `3d72902f81b5` | R02 | C296 | `fix/voxel-cache-contacts` | `Say when the voxel cache pays off` |
| `7f0635a4b61a` | R02 | C149; C180 | `fix/lost-fog-volumes; fix/lost-triangle-count` | `Round large index buffers of the camera in 1/8 steps` |
| `bc30e099c61c` | R02 | C296 | `fix/voxel-cache-contacts` | `Push spheres off cached faces only where they touch` |
| `88ff50d33497` | R02 | C180 | `fix/lost-fog-volumes; fix/lost-triangle-count` | `Count the triangles that find no room in the cluster buffers` |
| `92bcc6a75110` | R21 | — | `fix/glsl-nested-arrays` | `Read and copy a GLSL struct with an atomic one member at a time` |
| `bf01a4766d23` | R27 | — | `fix/sprite-streak` | `End sprite streaks where the exposure began` |
| `0fd0b4121b61` | R02 | C044; C136 | `fix/glsl-nested-arrays` | `Read the sizes of a GLSL array of arrays in the order of the language` |
| `8b88e17d5420` | R11 | — | `fix/glsl-nested-arrays` | `Say where the index of an inout argument is put right` |
| `41781fd725d5` | R02 | C252 | `fix/liquid-offscreen` | `Cull liquid kernels beside the frustum` |
| `a1ba33aadb55` | R02 | C134 | `fix/glsl-side-effects` | `Keep the index of an environment inside of its block` |
| `3a9de33ed04e` | R02 | C135 | `fix/glsl-side-effects` | `Run the side effects of a GLSL shader as often as the language says` |
| `577e10e6b844` | R02 | C234 | `fix/dead-particles` | `Spend nothing on dead GPU particles` |
| `b9e0aba7aa31` | R02 | C234 | `fix/dead-particles` | `Fade the opacity of alpha-lit GPU particles` |
| `fccff3818e75` | R02 | C060; C108; C246; C248; C249; C250 | `fix/jump-height; fix/link-energy; fix/voxel-cache-contacts` | `Make bodies bounce by their restitution at any tick length` |
| `93dd7208204c` | R02 | C060; C246; C248; C249 | `fix/jump-height; fix/link-energy; fix/voxel-cache-contacts` | `Make the jump height independent of the tick length` |
| `92ca6c6b8bc1` | R04 | — | `fix/lavapipe-culling` | `Draw without an indirect count on llvmpipe` |
| `50dcf85c3e5c` | R07 | — | `fix/lavapipe-culling` | `Compute the size of a depth pyramid level in occlusion tests` |
| `4b469f56fd35` | R02 | C165; C245 | `fix/streaming-at-limit; fix/two-targets; fix/weak-device` | `Make room for the first cut of a new hierarchy` |
| `ff7c12733070` | R02 | C164 | `fix/streaming-at-limit; fix/two-targets; fix/weak-device` | `Evict for detail that a full buffer refuses` |
| `1f9eedf8ed6b` | R02 | C163; C244 | `fix/streaming-at-limit; fix/two-targets; fix/weak-device` | `Keep the pages that a cached shadow cascade shows` |
| `a9554717ad1d` | R04 | — | `fix/glsl-contracts; test/shader-layouts` | `Refuse a level for a shadow map that would be dropped` |
| `7c878eeef6dd` | R04 | — | `fix/glsl-contracts; test/shader-layouts` | `Refuse a std140 storage block that would be read by other rules` |
| `652ab885841c` | R02 | C162 | `fix/failed-upload-leaks; fix/two-targets; fix/weak-device` | `Bind cloud buffers anew after a refused frame` |
| `7c5dbe31ba58` | R02 | C161 | `fix/failed-upload-leaks; fix/two-targets; fix/weak-device` | `Ask again for baked light in pages that had no room for it` |
| `44920dfab080` | R02 | C160 | `fix/failed-upload-leaks; fix/two-targets; fix/weak-device` | `Refuse a hierarchy that cannot fit before uploading it` |
| `8aab359842a2` | R02 | C159 | `fix/failed-upload-leaks; fix/two-targets; fix/weak-device` | `Give back all ranges of geometry that did not fit` |
| `ae2181913629` | R04 | — | `fix/no-bench-batch-2` | `Give every audio source its turn under a small ray budget` |
| `076dab067d53` | R02 | C267 | `fix/no-bench-batch-2` | `Filter the meshes of a render list by the layers of the ray` |
| `99459a9a3dad` | R02 | C167 | `fix/free-replaced; fix/mirrored-model; fix/two-targets; fix/weak-device` | `Keep the outside of mirrored faces in colliders and picks` |
| `7ad51e2e1c97` | R05 | — | `fix/no-bench-batch-2` | `Check ASTC light profile error when profile-astc is disabled` |
| `6073ee218434` | R04 | — | `fix/no-bench-batch-2` | `Mark dirty audio benchmark saves and share source metadata` |
| `5f33df444f00` | R07 | C167 | `fix/free-replaced; fix/mirrored-model; fix/two-targets; fix/weak-device` | `Keep clustered meshes in view of a mirrored camera` |
| `639b0414dee7` | R02 | C167 | `fix/free-replaced; fix/mirrored-model; fix/two-targets; fix/weak-device` | `Draw single-sided clustered meshes under a mirroring transform` |
| `c73d0f7b05b0` | R04 | — | `fix/two-entry-shader; test/shader-layouts` | `Give each entry of a GLSL shader the block it declares` |
| `abafad27355f` | R04 | — | `fix/two-entry-shader; test/shader-layouts` | `Make atomic only the member a GLSL atomic reaches` |
| `b58d74c743ac` | R04 | — | `fix/no-bench-batch-2` | `Gate standalone crate tests on their required features` |
| `97a7f820fb86` | R02 | C152; C183 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Warn of texture arrays that a device may refuse` |
| `9bdf4fff1251` | R02 | C166 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Replace the output of vela-bake in one step` |
| `b436057ff192` | R02 | C151 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Show failed resources in large_world and check --upload at the start` |
| `f6929c1522a5` | R02 | C150; C157 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Draw the other instance pages when one cannot be read` |
| `6c4263f64d55` | R02 | C062 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Give back the buffers of a cluster hierarchy that did not fit` |
| `6ebba2ffede2` | R02 | C158 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Do not evict cluster detail for geometry that cannot fit` |
| `3d06cfee881a` | R02 | C151; C157 | `fix/bad-asset-stops-all; fix/two-targets; fix/weak-device` | `Keep loading after a mesh that cannot fit the budget` |
| `bcbe15306d57` | R02 | C290; C291 | `fix/tsl-reads` | `Keep the value a TSL read had when it was called` |
| `21affc06bb54` | R02 | C289; C291 | `fix/tsl-reads` | `Read the condition of a TSL while_ again before every pass` |
| `8e3f65144e54` | R05 | — | `fix/shader-test-pool` | `Choose the shader variants of the backend test without a scan of every pair` |
| `7dce6af7871a` | R05 | — | `fix/shader-test-pool` | `Translate the shaders for every backend on threads of the test` |
| `d30e9dc2bd9c` | R04 | — | `fix/no-bench-batch-2` | `Add missing clouds feature to garden example required-features` |

</details>

<details>
<summary>fix — 301–309 of 309</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `7b2c342f6322` | R03 | — | `fix/no-fail-fast` | `Keep testing the remaining suites after one fails` |
| `b389e431daf0` | R03 | — | `fix/U-2` | `Record i9-14900K audio benchmark after the voice budget and stop fixes` |
| `f3fcaf6fc0be` | R04 | — | `fix/U-2` | `Free the slot of a stopped voice that cannot be heard` |
| `ddb2f1158715` | R03 | — | `fix/U-2` | `Drop an audio benchmark taken under load` |
| `1077750a81c0` | R03 | — | `fix/U-2` | `Record i9-14900K audio benchmark after inlining the spatial field` |
| `0c993e558af5` | R04 | — | `fix/U-2` | `Inline the spatial field into voice selection` |
| `d8e5356faaef` | R03 | — | `fix/U-2` | `Record i9-14900K audio benchmark with budgeted sends` |
| `53a0873e50cc` | R04 | — | `fix/U-2` | `Measure budgeted sends in the audio benchmark` |
| `ef0eab7dc589` | R04 | — | `fix/U-2` | `Obey the voice budget when rendering with sends` |

</details>

<details>
<summary>integration — 2 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `699e183a762a` | R03 | — | `integration/all-audits` | `Require removal of all audit artifacts and PoCs after verification` |
| `8cb5bc45f369` | R16 | — | `integration/all-audits` | `Reconcile merged Cargo manifests and record outstanding audit work` |

</details>

<details>
<summary>next — 1–100 of 332</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `19119b69fce1` | R05 | — | `next/0.1.15-probes` | `Add review probes for the 0.1.15 feedback branch` |
| `de9e1f89732d` | R03 | — | `next/micro-owner-tie` | `Document cloud motion ownership, shader entry points and per-pixel costs` |
| `d45a1ac90f09` | R02 | C014; C061; C217 | `next/micro-owner-tie` | `Keep micro-splat color and motion ownership together at equal depth` |
| `5be975926d12` | R04 | — | `next/all-audits` | `Group cluster extraction and benchmark metadata collection by responsibility` |
| `cce892d8a06c` | R02 | C137 | `next/all-audits` | `Lower scalar texelFetch reads from GLSL depth textures` |
| `9567083ea21f` | R02 | C166 | `next/all-audits` | `Publish complete bake outputs atomically, including V5 animation files` |
| `ddb6b53f795a` | R02 | C073; C276 | `next/all-audits` | `Fit the shadow map to casters and retain receiver depth` |
| `02fa28194c9a` | R02 | C014; C061; C217 | `next/all-audits` | `Keep motion owners for tiny moving cloud splats with and without fog` |
| `9c93c5ab3af4` | R02 | C116; C267 | `next/all-audits` | `Filter list raycasts by mesh and cloud layers across picking copies` |
| `8d8877d60787` | R02 | C150; C157 | `next/all-audits` | `Keep readable instance pages active when one page fails` |
| `7ff58f34dca0` | R05 | — | `next/all-audits` | `Check that only half precision requires SHADER_F16` |
| `66d3b59d5059` | R05 | — | `next/all-audits` | `Verify shipped shader layouts including cloud fog and camera origins` |
| `745d1e629ce7` | R05 | — | `next/all-audits` | `Gate the clustered instance test on virtual geometry` |
| `2ce839eabfbb` | R05 | — | `next/all-audits` | `Check that every ray budget reaches all audio layers` |
| `d76d925476ff` | R02 | C104 | `next/all-audits` | `Explain exposure fluctuations at the upper percentile` |
| `85dbb815589d` | R03 | — | `next/all-audits` | `Keep testing the remaining suites after one fails` |
| `ef0282745836` | R04 | — | `next/all-audits` | `Print the error of a skeleton once in the animation example and draw the frame` |
| `0cd2b9fb9559` | R04 | — | `next/all-audits` | `Mark dirty audio benchmark saves and share source metadata` |
| `2d18471a4d6e` | R02 | C172 | `next/all-audits` | `Let WGPU_DEBUG reach every example` |
| `0f02dfe1009f` | R22 | — | `next/all-audits` | `Inline voxel cache hits and borrow the spatial neighbor stencil` |
| `87e20a239a1d` | R04 | — | `next/all-audits` | `Tighten spatial queries, virtual voice mixing and BC1 endpoint passes` |
| `d2080c2b2a5d` | R20 | — | `next/all-audits` | `Scope the motion vector type to cloud builds` |
| `b9f286fa3ba5` | R05 | — | `next/all-audits` | `Cover GLSL qualifier names, constant shadow levels and voxel filter changes` |
| `dfcab03d996b` | R07 | — | `next/all-audits` | `Use Naga constant folding for shadow levels and gradients` |
| `6d46d6bc235d` | R07 | — | `next/all-audits` | `Recognize GLSL layout keys only in qualifier lists` |
| `e85b95f15ab8` | R20 | — | `next/all-audits` | `Prepare vector coefficients only on targets with SIMD kernels` |
| `01efe82ca3cd` | R02 | C013; C015 | `next/all-audits` | `Keep the explicit trust boundary for unchecked scene and cloud shaders` |
| `e9081dcc460c` | R03 | — | `next/vanim-v5` | `Document surface speed and opt-in pose reuse` |
| `47492607f4af` | R04 | — | `next/vanim-v5` | `Gate pose reuse on verified phases and a perspective error budget` |
| `2ca4e8957079` | R04 | — | `next/vanim-v5` | `Bound vertex speed over decoded animation intervals` |
| `7e10e302f974` | R04 | — | `next/vanim-v5` | `Distinguish authored keys from evaluated and sparse animation samples` |
| `eaa89d83bc44` | R03 | — | `next/vanim-v5` | `Describe directional animation loading and pose fallback` |
| `3f81ccb028b8` | R04 | — | `next/vanim-v5` | `Stream validated animation blocks from asynchronous host ranges` |
| `fd00d7f2c514` | R04 | — | `next/vanim-v5` | `Expose automatic and fixed key rates with sparse input warnings` |
| `eef8ce1e0abd` | R04 | — | `next/vanim-v5` | `Choose compact animation grids against the original dense motion` |
| `2bac492d1d8a` | R03 | — | `next/vanim-v5` | `Document dense animation input and attachment settings for tool authors` |
| `01cd6e4d311d` | R04 | — | `next/vanim-v5` | `Expose dense animation jobs and channel diagnostics in the baker CLI` |
| `18579f87f545` | R04 | — | `next/vanim-v5` | `Bake multiple clips and shared rigs through one validated archive writer` |
| `4de1c80289bc` | R04 | — | `next/vanim-v5` | `Read dense animation jobs and validate indexed little-endian arrays` |
| `6405951f0688` | R03 | — | `next/vanim-v5` | `Document attachment tolerances and channel diagnostics` |
| `ee6109e34575` | R04 | — | `next/vanim-v5` | `Bound attachment motion in model space and report constant channels` |
| `575105af76c3` | R04 | — | `next/vanim-v5` | `Restore constant animation channels once per page` |
| `6efc4694b562` | R03 | — | `next/vanim-v5` | `Document offline animation baking and explicit channel pruning` |
| `d93c29d14deb` | R05 | — | `next/vanim-v5` | `Exercise protected chains, morphs, half turns, cache keys and raw fallback` |
| `0ef0771b32fd` | R04 | — | `next/vanim-v5` | `Bake dense animation clips with validated surface and attachment tolerances` |
| `77aee5ba052b` | R03 | — | `next/vanim-v5` | `Document range loading and explicit attachment protection` |
| `1d182e679c8a` | R04 | — | `next/vanim-v5` | `Check page capacity and surface identity before exposing decoded data` |
| `915c92a9e301` | R05 | — | `next/vanim-v5` | `Cover legacy dispatch, protected attachments, range seeks and malformed archives` |
| `f6454c1698e6` | R04 | — | `next/vanim-v5` | `Compact channel declarations into checked runs and expose them before binding` |
| `988e0f18f7c5` | R04 | — | `next/vanim-v5` | `Retain attachment requirements across raw range requests and reuse the validated directory` |
| `1cd67133618f` | R04 | — | `next/vanim-v5` | `Load bounded animation ranges and validate prepared archives` |
| `1037f0dd9aa5` | R04 | — | `next/vanim-v5` | `Preserve exact timelines and cubic tangents in raw animation clips` |
| `9e04ae94d4c0` | R04 | — | `next/vanim-v5` | `Decode independent pose pages and preserve protected joint channels` |
| `6b51bd042fb1` | R04 | — | `next/vanim-v5` | `Encode rig identity and validate skin and surface sections` |
| `d619d7dc32b9` | R04 | — | `next/vanim-v5` | `Add bounded VANIM container and range directory` |
| `63910c368580` | R02 | C107 | `next/soft-shadow-16` | `Sample wide soft shadows with 16 taps inside the penumbra` |
| `c639dfde9ec4` | R02 | C107 | `next/all-fixes-2` | `Keep wide soft shadows at 8 taps` |
| `7849035c9e8f` | R31 | — | `next/all-fixes-2` | `Wait for pipelines that compile ahead before the renderer goes away` |
| `43d0355b58cd` | R03 | C021 | `next/all-fixes-2` | `Document forward PBR vertex tint and coverage limits` |
| `2dc8f0af1e0a` | R05 | C021 | `next/all-fixes-2` | `Compare vertex tint with material RGB on metal and masked surfaces` |
| `5f28a72b01ea` | R02 | C021 | `next/all-fixes-2` | `Apply vertex RGB before forward PBR shading on opaque and masked surfaces` |
| `82ede46975aa` | R05 | C114 | `next/all-fixes-2` | `Check PBR prewarming without requiring advanced lighting` |
| `32ca93a76e9e` | R03 | — | `next/all-fixes-2` | `Describe support across gaps and gravity work on limited turns` |
| `987ad239b493` | R05 | — | `next/all-fixes-2` | `Check gravity work and retained speed over a limited swing` |
| `996e30f016c1` | R05 | — | `next/all-fixes-2` | `Check that a tiled seam cannot start a resting capsule rolling` |
| `fd53f8715844` | R05 | — | `next/all-fixes-2` | `Check support when one link lifts slightly off a level floor` |
| `2863b466b00f` | R14 | — | `next/all-fixes-2` | `Reuse the kinematics and impulse passes to refresh the joint tree` |
| `43bbcde3842c` | R02 | C028 | `next/all-fixes-2` | `Account for shortened turns in the gravity impulse of a swinging chain` |
| `979802790d26` | R09 | — | `next/all-fixes-2` | `Ignore stale edge normals when merging resting contacts` |
| `698619d5d37b` | R09 | — | `next/all-fixes-2` | `Keep resting links supported across short gaps` |
| `104ab3380870` | R03 | C021 | `next/all-fixes-2` | `Document vertex tint in direct and HDR lighting and its limits` |
| `4b8d9377361d` | R05 | C021 | `next/all-fixes-2` | `Check lit vertex colors on whole meshes and flat clusters across shader variants` |
| `5c3ec2bdf65b` | R02 | C021 | `next/all-fixes-2` | `Apply opaque vertex tint in direct lighting and HDR visibility passes` |
| `c9f8917045b0` | R05 | — | `next/all-fixes-2` | `Group renderer and shader tests by feature while preserving test names` |
| `5d92ab88891a` | R02 | C073 | `next/all-fixes-2` | `Invalidate cached shadows when forward rendering fails before drawing` |
| `7dfcd5eac58e` | R04 | — | `next/all-fixes-2` | `Refresh winding and changed attributes for individual instances` |
| `5d165566e26b` | R04 | — | `next/all-fixes-2` | `Separate animation conversions and geometry pool compaction` |
| `847858dfb936` | R03 | — | `next/all-fixes-2` | `Clarify shared group and depth behavior for colored meshes` |
| `785dc7540c65` | R05 | — | `next/all-fixes-2` | `Exercise vertex tint across twenty visibility cycles and pool growth` |
| `dae97aaa1654` | R02 | C021 | `next/all-fixes-2` | `Keep vertex color pipelines and share forward bind groups across buffer changes` |
| `6603c0ee1954` | R03 | — | `next/all-fixes-2` | `Document vertex color support and depth view access` |
| `7e3ad3a4230b` | R05 | — | `next/all-fixes-2` | `Check vertex tint, white fallback and forward shader contracts` |
| `7ae58119459d` | R02 | C021 | `next/all-fixes-2` | `Render optional vertex colors in opaque forward passes` |
| `841d9becd273` | R03 | — | `next/all-fixes-2` | `Document mean sweep displacements and rebound handling` |
| `4bca19559bc2` | R05 | — | `next/all-fixes-2` | `Check that a stretched link cannot accelerate a closing pair after a bounce` |
| `54d0a1fe135a` | R02 | C058; C059 | `next/all-fixes-2` | `Limit distance impulses after swept rebounds` |
| `c33d0f368ab0` | R03 | — | `next/all-fixes-2` | `Describe slope support and measured drift across floor tiles` |
| `e6e5b80e93fa` | R05 | — | `next/all-fixes-2` | `Check that partial unloading keeps a foot on a slope` |
| `e648cf9f3681` | R09 | — | `next/all-fixes-2` | `Keep loaded supports on slopes and streamline contact impulses` |
| `f6dc1c339a85` | R03 | — | `next/all-fixes-2` | `Document the safety requirements for cloud shaders` |
| `ae69cedb60a9` | R05 | — | `next/all-fixes-2` | `Guard both cloud shader factories against safe calls` |
| `0e15610f2010` | R02 | C013 | `next/all-fixes-2` | `Require trusted shader sources for both cloud pipeline factories` |
| `74cb22263210` | R03 | — | `next/all-fixes-2` | `Document the packed fog uniform layout` |
| `b85dc6a43ca6` | R05 | — | `next/all-fixes-2` | `Verify fog offsets and build the uniform from owned settings` |
| `19df0e96f1b0` | R02 | C098 | `next/all-fixes-2` | `Pack the fog curve and sky dissolve into one uniform vector` |
| `56c71731f86f` | R02 | C044; C056; C135 | `next/all-fixes-2` | `Take back the rewriting of GLSL side effects and turned arrays` |
| `98dd4e31b217` | R11 | — | `next/all-fixes-2` | `Say in the docs that an out argument with a side effect in its index is refused` |
| `92f4e6fcf584` | R03 | — | `next/all-fixes-2` | `Describe the errors for indices of out and atomic arguments` |
| `03fd8ae9d366` | R05 | — | `next/all-fixes-2` | `Test the errors for indices of out and atomic arguments` |
| `ff5005d22c49` | R02 | C056 | `next/all-fixes-2` | `Refuse a side effect in the index of an out or atomic argument` |

</details>

<details>
<summary>next — 101–200 of 332</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `f51fbd473241` | R03 | — | `next/all-fixes-2` | `Describe the errors for GLSL that would be misread` |
| `0aff96b3670e` | R05 | — | `next/all-fixes-2` | `Test the errors for GLSL that would be misread` |
| `dd93fd205246` | R02 | C056; C134 | `next/all-fixes-2` | `Refuse GLSL that the front end would misread` |
| `77fed6145cb8` | R03 | — | `next/all-fixes-2` | `Describe the forward renderer fixes` |
| `5b1246db43d5` | R03 | C018 | `next/all-fixes-2` | `Document forward rendering, shell cuts and Rust API migration` |
| `90fe3578a213` | R02 | C071; C116 | `next/all-fixes-2` | `Subtract retired triangles before clamping DAG cut counts` |
| `be188419a26f` | R02 | C019; C072; C116 | `next/all-fixes-2` | `Account for inspector commands before publishing them` |
| `fc7444d3ede6` | R02 | C070; C113 | `next/all-fixes-2` | `Preserve small cut caps and their UVs across repeated planes` |
| `4d8015c2c248` | R02 | C069; C113 | `next/all-fixes-2` | `Respect shell side diagonals and reject invalid prism partners` |
| `096524b20b58` | R11 | — | `next/all-fixes-2` | `Attach the EPOS-14 scan documentation to epos14_extremals` |
| `d3b27713ecd2` | R54 | C071; C120 | `next/all-fixes-2` | `Match scalar rounding in the NEON triangle filter` |
| `fb015faa0b88` | R29 | — | `next/all-fixes-2` | `Restore the renderer paths for begin_pass and pipeline` |
| `11e4a5e97572` | R02 | C075; C113 | `next/all-fixes-2` | `Expose the volume baker without glTF and check its public imports` |
| `42fa7447d6c0` | R02 | C115 | `next/all-fixes-2` | `Size forward rendering and opaque hooks for explicit mip views` |
| `c8afe11f0519` | R30 | — | `next/all-fixes-2` | `Scale the projector degeneracy check with its axes` |
| `1abc2cca9c5c` | R02 | C073; C273 | `next/all-fixes-2` | `Apply lighting hooks to glass with separate diffuse and specular weights` |
| `12e4b1c78911` | R02 | C074 | `next/all-fixes-2` | `Apply forward AO after opaque hooks and order uniforms with each draw` |
| `dc88e4de34dc` | R25 | — | `next/all-fixes-2` | `Preserve active instance UV phases when attaching forward extensions` |
| `5271e6f29072` | R02 | C008; C073 | `next/all-fixes-2` | `Use the fixed shadow projection and invalidate cached material coverage` |
| `eda7f4b6668e` | R02 | C073 | `next/all-fixes-2` | `Keep the public textured shader compatible with three map bindings` |
| `f354956a5160` | R02 | C073 | `next/all-fixes-2` | `Share the textured frame layout with Equal depth passes` |
| `c87878f0e276` | R03 | — | `next/all-fixes-2` | `Document removal of unused HeightFogLayer::albedo` |
| `1decabea1c3f` | R05 | — | `next/all-fixes-2` | `Add test verifying GpuFogUniform layout without HeightFogLayer::albedo` |
| `9f414ba89ff1` | R02 | C016 | `next/all-fixes-2` | `Remove unused HeightFogLayer::albedo field` |
| `9c49f39f698a` | R05 | — | `next/all-fixes-2` | `Add regression test for articulated damping rate, rebound, and moving floor` |
| `e52efcec3b43` | R03 | — | `next/all-fixes-2` | `Document unsafe Renderer::with_trusted_shader_and_scene in changelog and shaders skill` |
| `c2b661150637` | R05 | — | `next/all-fixes-2` | `Add GPU test covering unsafe Renderer::with_trusted_shader_and_scene` |
| `c63d9f685563` | R02 | C260 | `next/all-fixes-2` | `Rename ArticulatedConfig::angular_damping to angular_damping_rate` |
| `cae11545e74f` | R23 | — | `next/all-fixes-2` | `Mark Renderer::with_trusted_shader_and_scene as unsafe` |
| `2bc71bb36a92` | R03 | — | `next/all-fixes-2` | `Document GPU sphere cloud height fog in changelog and atmosphere reference` |
| `8f1ae6a4d996` | R02 | C098 | `next/all-fixes-2` | `Apply height fog haze and sun transmission to GPU sphere clouds` |
| `fcc905c1e21c` | R14 | — | `next/all-fixes-2` | `Drop unused point argument from resting_ends and split articulated contact helpers` |
| `aa1cdb6a155e` | R28 | — | `next/all-fixes-2` | `Extract volumetric bind-group assembly and pass encoding into gpu_volumetric_passes` |
| `1c34a8d842dd` | R09 | — | `next/all-fixes-2` | `physics: weight depenetration centre-of-mass lift by squared support share` |
| `14b9236d2767` | R03 | — | `next/all-fixes-2` | `docs: document articulated dual-end support and solver caching` |
| `f5ffe575ebc2` | R09 | — | `next/all-fixes-2` | `physics: gravity-aware dual-end capsule support and seam-safe resting contacts` |
| `45f78763ddf5` | R03 | — | `next/all-fixes-2` | `Document adaptive 16-tap wide soft shadow filter in changelog` |
| `9e4e3f956fc9` | R53 | — | `next/all-fixes-2` | `Adaptively sample wide directional soft shadows with early-out 16-tap disk` |
| `702c73aefbee` | R14 | — | `next/all-fixes-2` | `Reuse root factorization, link axes, and early PGS exit in articulated solver` |
| `86bbb34fc78d` | R03 | — | `next/all-fixes-2` | `Document separated capsule spin clamp and passive depenetration lift` |
| `7d8b117edcaf` | R09 | — | `next/all-fixes-2` | `Decouple capsule spin clamp and passive depenetration centre-of-mass lift` |
| `477524d93b33` | R02 | C112 | `next/all-fixes-2` | `Clarify disabled versus lowered settings in LightingSettings::low docs` |
| `24e7eebb98c6` | R03 | — | `next/all-fixes-2` | `Document fog sun transmittance for HDR effect passes and lit_group0` |
| `9cd7ce162ba0` | R02 | C106 | `next/all-fixes-2` | `Attenuate direct sunlight by fog transmittance on HDR effect passes` |
| `3f8660123636` | R03 | — | `next/all-fixes-2` | `Document StageTimers::frame_ms fallback without post-processing` |
| `1c79cb3a180c` | R03 | C112 | `next/all-fixes-2` | `Document LightingSettings low quality preset` |
| `24f07d44389e` | R02 | C112 | `next/all-fixes-2` | `Add low-cost shading preset to LightingSettings` |
| `1472f179b484` | R03 | — | `next/all-fixes-2` | `Describe exact flat BC7 block encoding in changelog` |
| `27f13d048c30` | R03 | C085 | `next/all-fixes-2` | `Document seamless soil and stone tiling across origin wraps` |
| `4adb0523a9cd` | R02 | C085 | `next/all-fixes-2` | `Tile soil and stone surface detail seamlessly across origin wraps` |
| `f321ae345b37` | R11 | — | `next/all-fixes-2` | `Clarify touched surface buffer lifetime in ArticulatedBody doc comment` |
| `42d505293bb5` | R16 | — | `next/all-fixes-2` | `Fit the merged branches together` |
| `4b4aeaf914d3` | R03 | — | `next/all-fixes-2` | `Document box and mixed tile seam flattening for articulated bodies` |
| `9c4a6b371f45` | R02 | C078 | `next/all-fixes-2` | `Flatten articulated contacts across box and mixed tile seams` |
| `ae5c0b3fca48` | R03 | C067 | `next/all-fixes-2` | `Document shared GpuScene encoder submit-order contract` |
| `5a6a41a58dc6` | R02 | C067 | `next/all-fixes-2` | `Prune orphaned staged instance uploads and guard submit order` |
| `6a036398a758` | R03 | — | `next/all-fixes-2` | `Document float32 meter state and external velocity depth fallback` |
| `f88dda2eafe5` | R02 | C104 | `next/all-fixes-2` | `Store meter state in Rgba32Float and guard external velocity depth subnormals` |
| `4194ed87ce40` | R03 | — | `next/all-fixes-2` | `Document shared GpuScene instance-table isolation in changelog and skills` |
| `dcd290b776e8` | R02 | C067 | `next/all-fixes-2` | `Isolate shared InstanceBuffer updates across concurrent cameras` |
| `e0ef4633ffec` | R03 | — | `next/all-fixes-2` | `Document arbitrary chain depth in articulated cross-link impulses` |
| `101d2651d79f` | R02 | C103 | `next/all-fixes-2` | `Remove the 64-link chain limit in articulated cross-link impulses` |
| `4b74782c6107` | R03 | — | `next/all-fixes-2` | `Describe ragdoll contacts at triangle seams` |
| `1f5083aa79aa` | R02 | C078 | `next/all-fixes-2` | `Keep ragdoll links still on the seams of a triangle floor` |
| `1b4997a5b8e2` | R16 | — | `next/all-fixes-2` | `Fit the merged branches together` |
| `33b2188ba8e8` | R03 | C065 | `next/all-fixes-2` | `Document removal of ClusterDag 32-wedge and 64-neighbor caps` |
| `3bfc7bacf9e2` | R02 | C065 | `next/all-fixes-2` | `Remove 32-wedge and 64-neighbor caps in ClusterDag simplification` |
| `62ee0fbf7fc2` | R03 | — | `next/all-fixes-2` | `Document Dial-bucket Pathfinder tie-breaking and fields in changelog` |
| `710a007c124c` | R02 | C055 | `next/all-fixes-2` | `Accelerate A* pathfinding with cyclic Dial buckets` |
| `a4521e8a1ef2` | R03 | C064 | `next/all-fixes-2` | `Document ClusterDag thin-part coverage fix, mid-range cost and rebake` |
| `d9c53a20eeb1` | R03 | C026 | `next/all-fixes-2` | `Document LightingPipeline buffer-limit isolation in changelog and skills` |
| `c81e817a65b3` | R02 | C026; C143; C268; C294 | `next/all-fixes-2` | `Keep drawing LightingPipeline frames when one object hits a buffer limit` |
| `ae7b9209bde8` | R02 | C064 | `next/all-fixes-2` | `Preserve thin separate parts in ClusterDag simplification` |
| `effcbe8b2904` | R03 | — | `next/all-fixes-2` | `Document GTAO filter and downsample target reuse in changelog` |
| `041b9fd3c042` | R04 | — | `next/all-fixes-2` | `Avoid reallocating ScreenTargets on GTAO filter or downsample switch` |
| `f6ca33ecad66` | R03 | — | `next/all-fixes-2` | `Describe SkinBatch in the changelog and the animation skill` |
| `b4c2f0ef5005` | R04 | — | `next/all-fixes-2` | `Skin crowds that share a mesh in one dispatch` |
| `1b130c4d70f1` | R03 | — | `next/all-fixes-2` | `Document GPU particles row dispatch capacity in changelog` |
| `a46e815d2b32` | R02 | C100 | `next/all-fixes-2` | `Dispatch GPU particles in rows up to 16,777,216 capacity` |
| `00ed37d6a250` | R03 | — | `next/all-fixes-2` | `Document GPU skinning vertex limit and AnimationError::Limit` |
| `c660a07f31f2` | R04 | — | `next/all-fixes-2` | `Dispatch GPU skinning in rows and report exact animation limits` |
| `e649ecd7b6ce` | R03 | — | `next/all-fixes-2` | `Document sphere-cloud tile slicing in changelog` |
| `93e7473af299` | R02 | C099 | `next/all-fixes-2` | `Slice sphere-cloud templates across tile dispatches` |
| `599a858f30e9` | R03 | — | `next/all-fixes-2` | `Document the submitted compute hook in the changelog` |
| `b39a84d5ad96` | R02 | C102 | `next/all-fixes-2` | `Submit what the compute hook encoded when a frame fails` |
| `68027b88b728` | R03 | — | `next/all-fixes-2` | `Describe the fix for geometry moved between prepare and encode` |
| `4d8dc5fb8a1b` | R02 | C066 | `next/all-fixes-2` | `Follow geometry that moves between prepare and encode` |
| `8130950bd7f7` | R03 | — | `next/all-fixes-2` | `Note the limit of batches and sparse edits in the changelog` |
| `dd84c8f33fd2` | R02 | C030; C270 | `next/all-fixes-2` | `Scatter and batch more than 4,194,240 instances` |
| `70c19428c3b6` | R03 | C041 | `next/all-fixes-2` | `Describe the streaming order of camera and shadows` |
| `ce04cb6ba6ed` | R02 | C041 | `next/all-fixes-2` | `Stream what the camera sees before what only shadows need` |
| `f6c79d8c5a57` | R03 | — | `next/all-fixes-2` | `Note the baked-light no-area resolve variant in the changelog` |
| `1b4e45306d93` | R02 | C046 | `next/all-fixes-2` | `Skip area-light shader path in baked visibility resolve when unused` |
| `3362256a58c9` | R03 | — | `next/all-fixes-2` | `Note the area-light highlight fix and resolve speedup in the changelog` |
| `bb2c652a3a75` | R02 | C046; C196 | `next/all-fixes-2` | `Fit rectangle lamp highlights to GGX and stream their evaluation` |
| `c0505b6d9e3c` | R03 | — | `next/all-fixes-2` | `Document WebApp::rests in changelog and web skill` |
| `b73d32b25611` | R02 | C127; C128; C175 | `next/all-fixes-2` | `Let a vela-web page rest while nothing on screen changes` |
| `de2f2e9ae00d` | R03 | C007 | `next/all-fixes-2` | `Document residency fast path and batched DAG trimming in changelog` |
| `14cff4d1bbf3` | R02 | C007 | `next/all-fixes-2` | `Skip idle residency replanning and batch DAG residency evictions` |
| `538ac45fba93` | R03 | — | `next/all-fixes-2` | `Describe the incremental InstancedMesh update in the changelog` |

</details>

<details>
<summary>next — 201–300 of 332</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `d1f71ef4ecb2` | R02 | C012; C017 | `next/all-fixes-2` | `Update only the changed rows of a scene with InstancedMesh` |
| `56f1aa2f17ee` | R03 | — | `next/all-fixes-2` | `Document CompiledClip and slerp4_raw in changelog and animation skill` |
| `4d69b03bb43c` | R03 | — | `next/all-fixes-2` | `Note mirrored cluster normal-cone culling in changelog` |
| `21b99a07cbfd` | R04 | — | `next/all-fixes-2` | `Add CompiledClip and IEEE slerp4_raw for fast clip sampling` |
| `2b2a8f26cdcf` | R02 | C027 | `next/all-fixes-2` | `Cull back-facing normal cones on mirrored single-sided clusters` |
| `5e2d08a061d0` | R03 | C011 | `next/all-fixes-2` | `Note the ETC2 and BC encoder speedup in the changelog` |
| `1bc6230d50f8` | R03 | — | `next/all-fixes-2` | `Note ARM NEON transpose and gather optimizations in the changelog` |
| `234c410bb754` | R02 | C011 | `next/all-fixes-2` | `Inline ETC2 and BC block encoders without regressing ASTC` |
| `6530ebee3386` | R02 | C009 | `next/all-fixes-2` | `Use NEON register transposes and deinterleaved loads on aarch64` |
| `4b5c28a5119c` | R03 | — | `next/all-fixes-2` | `Describe gpu::request_adapter in the changelog and the skill` |
| `b64cf6e891f6` | R02 | C111 | `next/all-fixes-2` | `Pass over a graphics card that Vela cannot draw with` |
| `4814eb7824dc` | R03 | — | `next/all-fixes-2` | `Note the oriented capsule edge normal fix in the changelog` |
| `09520bf4bb43` | R03 | — | `next/all-fixes-2` | `Note the edges of colliders in the changelog and the skill` |
| `4121ef7bedb5` | R03 | — | `next/all-fixes-2` | `Note the picking of edges in the changelog` |
| `b3e2dd97bf24` | R02 | C126 | `next/all-fixes-2` | `Return the triangle face normal when a leaning capsule axis meets an edge` |
| `b283a82967c5` | R02 | C125 | `next/all-fixes-2` | `Hit one of two triangles when a physics ray meets their edge` |
| `99abe9a8c64d` | R02 | C120 | `next/all-fixes-2` | `Hit one of two triangles when a ray meets their edge` |
| `d5a99a6940c8` | R03 | — | `next/all-fixes-2` | `Describe the mips of clamped maps` |
| `85a040510d86` | R02 | C124 | `next/all-fixes-2` | `Bake the mips of clamped maps without their opposite edge` |
| `a7f5f28b98e2` | R03 | C097 | `next/all-fixes-2` | `Describe sounds after a shift of the origin` |
| `19e8735bac8d` | R03 | C096 | `next/all-fixes-2` | `Describe the pitch of a source after a shift of the origin` |
| `459e82f5b6fa` | R02 | C097 | `next/all-fixes-2` | `Move the sounds of the renderer at once when the origin shifts` |
| `1133ef4659df` | R03 | C095 | `next/all-fixes-2` | `Describe light targets after a shift of the origin` |
| `cae43db146e3` | R02 | C096 | `next/all-fixes-2` | `Keep the pitch of a source when the origin moves` |
| `fdd6c8ae72f5` | R03 | C122 | `next/all-fixes-2` | `Describe the shadow bias under a light with perspective` |
| `9116aac3e2bd` | R02 | C122 | `next/all-fixes-2` | `Keep the shadow of a lamp with perspective at a distance` |
| `c76d50581a34` | R03 | — | `next/all-fixes-2` | `Describe the unlimited sky distance` |
| `de728a4ae05e` | R03 | — | `next/all-fixes-2` | `Describe DevTools requests that fall silent` |
| `57973be6a84d` | R02 | C116 | `next/all-fixes-2` | `Give up DevTools requests that fall silent` |
| `acf392a300be` | R11 | — | `next/all-fixes-2` | `Say how exact the elapsed time of Clock is` |
| `9d43ffb2254b` | R03 | — | `next/all-fixes-2` | `Describe the lines in errors of GLSL with atomics` |
| `c0b75c6ac24c` | R03 | — | `next/all-fixes-2` | `Describe single-sided meshes that are drawn whole` |
| `4fbc7efe474b` | R03 | — | `next/all-fixes-2` | `Describe tracks of long paths` |
| `921cbe6f94bf` | R04 | — | `next/all-fixes-2` | `Say where a mesh drops its back faces` |
| `1015430951fb` | R04 | — | `next/all-fixes-2` | `Say how exact the keys of an animation track are` |
| `7801aa0095a7` | R03 | C121 | `next/all-fixes-2` | `Describe the ramp of a paused stream` |
| `2151310e29da` | R03 | — | `next/all-fixes-2` | `Describe dynamic resolution after a change of view` |
| `d82b949326a7` | R02 | C121 | `next/all-fixes-2` | `Ramp a music stream down when it is paused and up when it goes on` |
| `cac88dbf4b29` | R03 | — | `next/all-fixes-2` | `Note per-row whole-mesh shadow cutout split in changelog` |
| `26529b28d3a6` | R02 | C008 | `next/all-fixes-2` | `Split whole-mesh shadow draws by per-row material coverage` |
| `3c833faf6ebe` | R03 | — | `next/all-fixes-2` | `Describe water after a shift of the origin` |
| `af864ac6f0dd` | R02 | C110 | `next/all-fixes-2` | `Shift water with the origin of the scene` |
| `2d03708910c4` | R03 | — | `next/all-fixes-2` | `Describe the sun of the fog after a shift of the origin` |
| `d3ccb7cb0014` | R03 | — | `next/all-fixes-2` | `Describe TAA after a shift of the origin` |
| `b40bcad6ed06` | R03 | — | `next/all-fixes-2` | `Describe the altitude of fog layers` |
| `a6739eddbc71` | R03 | — | `next/all-fixes-2` | `Describe the fog after a shift of the origin` |
| `b996ca059f96` | R02 | C095 | `next/all-fixes-2` | `Move the targets of anchored lights with the origin` |
| `96c17aab6331` | R02 | C039; C086 | `next/all-fixes-2` | `Keep the fog history when a shift turns the sun by rounding` |
| `47b0ba594ab4` | R02 | C086 | `next/all-fixes-2` | `Carry the TAA history over a shift of the origin` |
| `6497c9d2cf7f` | R03 | C033; C080 | `next/all-fixes-2` | `Describe the ramp of a paused voice` |
| `756db04e7d45` | R02 | C033; C080 | `next/all-fixes-2` | `Ramp a voice down when it is paused and up when it goes on` |
| `bfa10ef8b025` | R03 | — | `next/all-fixes-2` | `Describe the ramp of a downmix` |
| `a3361d1ad7f2` | R02 | C087 | `next/all-fixes-2` | `Ramp the channels of a stereo clip when its voice gets or loses an emitter` |
| `7dcbd0dad9b1` | R03 | — | `next/all-fixes-2` | `Describe the cleared ends of the buses` |
| `6f4e1031e830` | R03 | — | `next/all-fixes-2` | `Describe wide queries of a spatial hash` |
| `0d0cb196a2ac` | R02 | C033 | `next/all-fixes-2` | `Clear the whole of both buses in render_with_sends` |
| `8755b757c6d6` | R02 | C037 | `next/all-fixes-2` | `Look at the particles when a radius query spans more cells than there are` |
| `115ebe24c2e3` | R03 | — | `next/all-fixes-2` | `Describe a spatial hash without particles` |
| `b9187c147000` | R03 | — | `next/all-fixes-2` | `Describe the contacts of Aetherloom particles` |
| `4cb1dfd968e1` | R02 | C036 | `next/all-fixes-2` | `Empty a spatial hash that is built from no particles` |
| `1b13fa8c8179` | R02 | C117 | `next/all-fixes-2` | `Bounce Aetherloom particles at the moment of the contact` |
| `cac85e796c14` | R02 | C117 | `next/all-fixes-2` | `Skip the contact checks for Aetherloom emitters without collisions` |
| `54d3226a9d1a` | R03 | — | `next/all-fixes-2` | `Describe the step that deep liquid needs` |
| `af3d63a3ca79` | R02 | C077 | `next/all-fixes-2` | `Stop a pool of small liquid parcels from blowing up in a corner` |
| `18db226beb71` | R03 | — | `next/all-fixes-2` | `Describe clouds under a flipped camera` |
| `dc350a458356` | R03 | — | `next/all-fixes-2` | `Describe the moving arena of a colony` |
| `8915fdf8306e` | R02 | C025 | `next/all-fixes-2` | `Draw sphere clouds under a camera with a flipped axis` |
| `0df78a65da54` | R02 | C045 | `next/all-fixes-2` | `Move the arena of a colony along with its worms` |
| `349edfd9c802` | R03 | — | `next/all-fixes-2` | `Describe the motion of a turning object far away` |
| `6b2fd45a6f7d` | R02 | C051 | `next/all-fixes-2` | `Track a turning object far from the origin without an error` |
| `ab918987723f` | R03 | — | `next/all-fixes-2` | `Note the limit of clusters, tiles and instances in the changelog` |
| `df61fe211c66` | R02 | C232 | `next/all-fixes-2` | `Cull more than 4,194,240 clusters, tiles or whole instances` |
| `59096cfebf88` | R03 | — | `next/all-fixes-2` | `Document idle lighting GPU memory release and keep-frame hysteresis` |
| `7d1e4f18b07b` | R04 | — | `next/all-fixes-2` | `Release idle volumetric, sunless contact-shadow and light-grid index GPU memory` |
| `8e92bcdb9254` | R03 | — | `next/all-fixes-2` | `Describe the textures of occlusion that is switched off` |
| `3b1ddc7c9c8b` | R02 | C172 | `next/all-fixes-2` | `Take no textures for occlusion that is switched off` |
| `648f722009d2` | R03 | C035 | `next/shadow-layers` | `Note the fix in the changelog` |
| `aedb0b7e5720` | R02 | C035 | `next/shadow-layers` | `Cast no shadow from a mesh on no layer in the core renderer` |
| `40a54fc2ac0b` | R03 | — | `next/sprite-streak` | `Note the length of sprite streaks in the changelog` |
| `506b0f62f875` | R04 | — | `next/sprite-streak` | `End sprite streaks where the exposure began` |
| `5599358541f6` | R03 | — | `next/all-fixes-2` | `Document Mesh::add_levels in changelog and geometry skill` |
| `643d40f6a3be` | R02 | C047 | `next/all-fixes-2` | `Add Mesh::add_levels to avoid quadratic LOD insertion` |
| `dce904eb9854` | R03 | — | `next/all-fixes-2` | `Describe ragdoll contacts on lifts and moving meshes` |
| `7fe1404514c6` | R10 | — | `next/all-fixes-2` | `Find a lifted triangle in its column after a mesh reorder` |
| `edbd50069588` | R10 | — | `next/all-fixes-2` | `Evaluate the velocity of a rotating floor at each contact point` |
| `451f688e2dfd` | R14 | — | `next/all-fixes-2` | `Share the impulse projection pass and skip redundant friction norms` |
| `692efa6bfe25` | R10 | — | `next/all-fixes-2` | `Track a lift across a jump longer than a mesh edge` |
| `3eb138638aaf` | R10 | — | `next/all-fixes-2` | `Call a list of near floors short only if a floor is missing` |
| `0f407326a383` | R02 | C038; C257; C265 | `next/all-fixes-2` | `Solve articulated contacts in the frame of a moving floor` |
| `0460b716cfa7` | R03 | — | `next/all-fixes-2` | `Document opt-in per-sphere CPU visibility count in changelog and scene skill` |
| `9e1465714759` | R02 | C040 | `next/all-fixes-2` | `Skip per-sphere CPU frustum culling for ViewStats::spheres_visible by default` |
| `60a81b496ab1` | R03 | — | `next/all-fixes-2` | `Describe ragdoll flight, contact work and anchored swings` |
| `868d3c5b00c5` | R02 | C028 | `next/all-fixes-2` | `Integrate free pendulum chains at the midpoint of their swing` |
| `19caf9f88045` | R10 | — | `next/all-fixes-2` | `Return only stored compression work in articulated impacts` |
| `6f561f9c69b1` | R02 | C028 | `next/all-fixes-2` | `Keep the momentum and energy of a ragdoll while its joints turn` |
| `5fe1403ff7f3` | R02 | C264 | `next/all-fixes-2` | `Support a flat articulated link at both ends` |
| `3960a846a535` | R03 | — | `next/all-fixes-2` | `Document two-pass build order of vela-compare in changelog` |
| `326f71ed93a5` | R05 | — | `next/all-fixes-2` | `Build all base examples before new examples in vela-compare` |
| `867da5ac0a07` | R03 | — | `next/all-fixes-2` | `Document adapter capability checks and refused shader labels` |
| `06119a6e5264` | R02 | C032; C133; C181 | `next/all-fixes-2` | `Report missing graphics card capabilities for engine shaders` |

</details>

<details>
<summary>next — 301–332 of 332</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `d6506e3c6dec` | R03 | — | `next/all-fixes-2` | `Document vela-compare non-GPU metrics, --args and --build-only` |
| `f6fbeed30cfa` | R04 | — | `next/all-fixes-2` | `Support non-GPU examples, --metric, --args, --build-only and CPU medians in vela-compare` |
| `63ea71c98f5d` | R03 | — | `next/all-fixes-2` | `Document Context::compile_ahead and pipelines_for in changelog and skills` |
| `288e231fb758` | R03 | — | `next/all-fixes-2` | `Document Options::frames_on_the_way in changelog and web skill` |
| `83dcdbddc475` | R04 | — | `next/all-fixes-2` | `Compile first-frame pipelines ahead while assets load in vela-web` |
| `301b65e92520` | R02 | C127; C175 | `next/all-fixes-2` | `Limit unfinished frames in flight in vela-web` |
| `811f73b960e3` | R03 | — | `next/all-fixes-2` | `Describe caustics after a shift of the origin` |
| `78bbca884fd6` | R02 | C084 | `next/all-fixes-2` | `Keep underwater caustics in place when the origin shifts` |
| `bff75ad7bd90` | R03 | — | `next/all-fixes-2` | `Describe soil and stone after a shift of the origin` |
| `738b6912cb2e` | R02 | C085 | `next/all-fixes-2` | `Keep soil and stone in place when the origin shifts` |
| `f87d94916939` | R03 | — | `next/all-fixes-2` | `Describe the bounds of the fog` |
| `4cb7b3f58308` | R02 | C090; C098 | `next/all-fixes-2` | `Keep senseless numbers of the fog from blackening the picture` |
| `895b8042fd84` | R03 | — | `next/all-fixes-2` | `Say that the device can refuse a mesh too` |
| `a5b2e0858ac4` | R02 | C052 | `next/all-fixes-2` | `Refuse a mesh that the device cannot hold before evicting pages` |
| `e3eb52d59075` | R03 | — | `next/all-fixes-2` | `Note clouds after a refused frame in the changelog` |
| `f35f4945e032` | R03 | — | `next/all-fixes-2` | `Describe arrays of arrays in GLSL` |
| `a46b9649f17c` | R03 | — | `next/all-fixes-2` | `Describe the side effects of GLSL` |
| `7220f8d453a4` | R21 | — | `next/all-fixes-2` | `Read the sizes of a GLSL array of arrays in the order of the language` |
| `c6e65b7bcbdf` | R02 | C134 | `next/all-fixes-2` | `Run the side effects of a GLSL shader as often as the language says` |
| `2d2399a6d642` | R02 | C031 | `next/all-fixes-2` | `Bind cloud buffers anew after a refused frame` |
| `d8b77d98ff77` | R24 | — | `next/all-fixes-2` | `Damp the spin of a ragdoll link by rate, not by mass` |
| `bc11cd0b15a3` | R03 | C063 | `next/mapped-clusters` | `Describe light maps on clusters` |
| `d3f8b49624a1` | R02 | C063 | `next/mapped-clusters` | `Draw light maps on clusters when no other surface has baked light` |
| `584f480ef41e` | R03 | — | `next/all-fixes-2` | `Describe jumps and bounces at any tick length` |
| `59936564c2b1` | R02 | C058; C246 | `next/all-fixes-2` | `Say what delta means in sweep_integrated` |
| `9c254ac2a712` | R02 | C058; C060; C108 | `next/all-fixes-2` | `Make bodies bounce by their restitution at any tick length` |
| `77fe891ad54b` | R02 | C057; C058 | `next/all-fixes-2` | `Make the jump height independent of the tick length` |
| `e813e1b147c6` | R03 | C062 | `next/hierarchy-rollback` | `Describe the freed buffers of a cluster hierarchy` |
| `a08883c167b1` | R02 | C062 | `next/hierarchy-rollback` | `Give back the buffers of a cluster hierarchy that did not fit` |
| `582c26ce27f6` | R03 | — | `next/colony-bounds` | `Describe the checks of a colony` |
| `e2c8aab9e31f` | R02 | C082 | `next/colony-bounds` | `Check a sphere grid and a bead field where their public data is read` |
| `58430c6aa150` | R02 | C081 | `next/colony-bounds` | `Check the lists of a colony before its step reads them unchecked` |

</details>

<details>
<summary>perf — 3 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `f9ae576206ac` | R02 | C299 | `perf/encoders` | `Bake ASTC, ETC2 and BC1 materials on every core` |
| `a63ebebb7c4d` | R02 | C299 | `perf/encoders` | `Share the walk over blocks between the BC1 and BC7 encoders` |
| `f6e6645ce42c` | R02 | C299 | `perf/encoders` | `Fit ASTC weights several texels at a time` |

</details>

<details>
<summary>poc — 6 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `5c63eff437c0` | R04 | — | `poc/before-transparent` | `Prototype passes of the application before the glass` |
| `4e9829e53511` | R04 | — | `poc/baked-channels` | `Prototype: baked light beside the geometry in the asset, not for merging` |
| `f41971f0b9b2` | R04 | — | `poc/baked-light` | `Prototype: set both groups of baked light together` |
| `8c5b2840dbc3` | R04 | — | `poc/baked-light` | `Prototype: one word per pixel, maps read in the resolve` |
| `154d2068bb66` | R04 | — | `poc/baked-light` | `Prototype: check baked light in Chrome against computed pixels` |
| `2e51974f8f95` | R04 | — | `poc/baked-light` | `Prototype: baked light through the prepass, not for merging` |

</details>

<details>
<summary>test — 2 revisions</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `439366e3b09c` | R05 | — | `test/fast-gpu-tests` | `Build the shaders of the GPU tests without line numbers` |
| `37dbc384082d` | R05 | — | `test/shader-layouts` | `Check Rust structs against the layout of the shipped shaders` |

</details>

<details>
<summary>Merge history — 1–100 of 373</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `c9f783098ce5` | R01 | C018 | `feat/0.1.15-feedback-reviews-simd-and-forward-extensions` | `Merge pull request #3 from HardframeStudios/next/all-fixes` |
| `0f2ad0b5cd49` | R01 | — | `next/all-audits` | `Merge remaining renderer, asset, shader and benchmark fixes` |
| `176e4cc1fbcf` | R01 | — | `next/all-audits` | `Merge audit regressions before adapting depth texture reads` |
| `b92a7e887ee9` | R01 | — | `next/all-audits` | `Merge GLSL contract fixes and voxel filter invalidation` |
| `faa4050d32a7` | R01 | — | `next/all-audits` | `Merge the sixteen-tap penumbra filter` |
| `fdf1a8c7b69d` | R01 | — | `next/all-audits` | `Merge selected engine fixes and sand simulation with the animation and renderer updates` |
| `6c274cd82861` | R01 | — | `integration/all-audits` | `Merge poc/before-transparent into the audit integration branch` |
| `2917b880ea92` | R01 | — | `integration/all-audits` | `Merge poc/baked-channels into the audit integration branch` |
| `4bb76efa00f0` | R06 | — | `integration/all-audits` | `Merge fix/wasm-unused into the audit integration branch` |
| `ba2eac59506c` | R06 | — | `integration/all-audits` | `Merge fix/sprite-streak into the audit integration branch` |
| `7fe67a0f7dd4` | R01 | — | `integration/all-audits` | `Merge fix/skin-error-example into the audit integration branch` |
| `ec6a382d7723` | R06 | — | `integration/all-audits` | `Merge fix/planet-example into the audit integration branch` |
| `edf690f4f57f` | R01 | — | `integration/all-audits` | `Merge fix/plain-glass into the audit integration branch` |
| `4d0b34cd5559` | R01 | — | `integration/all-audits` | `Merge fix/no-fail-fast into the audit integration branch` |
| `ea3f4efc721d` | R06 | — | `integration/all-audits` | `Merge fix/mapped-clusters into the audit integration branch` |
| `376d6eb1ecfa` | R01 | — | `integration/all-audits` | `Merge fix/lost-gpu-times into the audit integration branch` |
| `cd40383122d2` | R06 | — | `integration/all-audits` | `Merge fix/liquid-timestep into the audit integration branch` |
| `067a7b62e5a4` | R01 | — | `integration/all-audits` | `Merge fix/liquid-offscreen into the audit integration branch` |
| `481d0482d669` | R06 | — | `integration/all-audits` | `Merge fix/hierarchy-rollback into the audit integration branch` |
| `4e169781affb` | R06 | — | `integration/all-audits` | `Merge fix/empty-world into the audit integration branch` |
| `9934176b9afb` | R01 | — | `integration/all-audits` | `Merge fix/cloud-point-motion into the audit integration branch` |
| `ab9748741202` | R06 | — | `integration/all-audits` | `Merge fix/bloom-odd-size into the audit integration branch` |
| `fff5e910fe8c` | R01 | — | `integration/all-audits` | `Merge docs/exposure-percentiles into the audit integration branch` |
| `4962aa767913` | R06 | — | `integration/all-audits` | `Merge agent/rev-gates-poc into the audit integration branch` |
| `56624e41a72b` | R06 | — | `integration/all-audits` | `Merge agent/p12-fetch-length into the audit integration branch` |
| `2ae6cb06bbbb` | R01 | — | `integration/all-audits` | `Merge fix/smooth-reflection into the audit integration branch` |
| `a0bc373dc18c` | R01 | — | `integration/all-audits` | `Merge fix/short-download into the audit integration branch` |
| `038eb402ecd1` | R01 | — | `integration/all-audits` | `Merge fix/glsl-unused-binding into the audit integration branch` |
| `7bc5dd436897` | R01 | — | `integration/all-audits` | `Merge fix/etc2-colour into the audit integration branch` |
| `1aff0c2eecc6` | R06 | — | `integration/all-audits` | `Merge fix/colony-bounds into the audit integration branch` |
| `9dc71150bd78` | R01 | — | `integration/all-audits` | `Merge fix/bc7-flat-blocks into the audit integration branch` |
| `c8a0a9bd5eee` | R01 | — | `integration/all-audits` | `Merge agent/rev-anim into the audit integration branch` |
| `3cfdf1ebd13b` | R01 | — | `integration/all-audits` | `Merge agent/audit-frame-path into the audit integration branch` |
| `c6df110f0d21` | R01 | — | `integration/all-audits` | `Merge perf/encoders into the audit integration branch` |
| `5efa1a164239` | R06 | — | `integration/all-audits` | `Merge fix/node-roughness-floor into the audit integration branch` |
| `f33cf8e2e522` | R06 | — | `integration/all-audits` | `Merge fix/idle-shadow-memory into the audit integration branch` |
| `3dba8b9e6d1b` | R06 | — | `integration/all-audits` | `Merge fix/grid-slices into the audit integration branch` |
| `d9f2e5ac2026` | R06 | — | `integration/all-audits` | `Merge fix/far-boxes into the audit integration branch` |
| `55109ba5100b` | R01 | — | `integration/all-audits` | `Merge fix/caster-rows into the audit integration branch` |
| `4f770f553285` | R01 | — | `integration/all-audits` | `Merge fix/area-lamps into the audit integration branch` |
| `36a80cd60cd7` | R01 | — | `integration/all-audits` | `Merge agent/rev-vgeom into the audit integration branch` |
| `10c1a9c4d83b` | R01 | — | `integration/all-audits` | `Merge agent/rev-core into the audit integration branch` |
| `49873259c77a` | R01 | — | `integration/all-audits` | `Merge agent/audit-vg-build into the audit integration branch` |
| `7291669e8a03` | R01 | — | `integration/all-audits` | `Merge agent/audit-simd into the audit integration branch` |
| `34e6d9a864e1` | R01 | — | `integration/all-audits` | `Merge poc/baked-light into the audit integration branch` |
| `c5475aeaaf5b` | R01 | — | `integration/all-audits` | `Merge fix/shadow-reset into the audit integration branch` |
| `9d4364c5c1e9` | R06 | — | `integration/all-audits` | `Merge fix/mirrored-model into the audit integration branch` |
| `4dda51146694` | R06 | — | `integration/all-audits` | `Merge fix/jump-height into the audit integration branch` |
| `37789053e205` | R01 | — | `integration/all-audits` | `Merge fix/gpu-suite-features into the audit integration branch` |
| `146dd399a68e` | R06 | — | `integration/all-audits` | `Merge fix/dead-particles into the audit integration branch` |
| `07de29d00984` | R01 | — | `integration/all-audits` | `Merge agent/rev-post into the audit integration branch` |
| `1fba63e87a15` | R01 | — | `integration/all-audits` | `Merge agent/rev-lighting into the audit integration branch` |
| `f11fb5111fc3` | R01 | — | `integration/all-audits` | `Merge agent/audit-vg-gpu into the audit integration branch` |
| `35b6f95e1595` | R01 | — | `integration/all-audits` | `Merge test/shader-layouts into the audit integration branch` |
| `9426e2b95858` | R01 | — | `integration/all-audits` | `Merge fix/shadow-layers into the audit integration branch` |
| `42d73a9e658c` | R01 | — | `integration/all-audits` | `Merge fix/culling-fog-nan into the audit integration branch` |
| `6cce912a28ba` | R01 | — | `integration/all-audits` | `Merge fix/busy-pool into the audit integration branch` |
| `415a141cf429` | R01 | — | `integration/all-audits` | `Merge agent/rev-shader into the audit integration branch` |
| `7f6a85a566ef` | R01 | — | `integration/all-audits` | `Merge agent/rev-assets into the audit integration branch` |
| `99766651108b` | R01 | — | `integration/all-audits` | `Merge fix/link-energy into the audit integration branch` |
| `69a1d281cc4d` | R06 | — | `integration/all-audits` | `Merge fix/glsl-global-init into the audit integration branch` |
| `78723a85866e` | R06 | — | `integration/all-audits` | `Merge fix/core-soundness into the audit integration branch` |
| `583b664a9465` | R01 | — | `integration/all-audits` | `Merge fix/audio-steps into the audit integration branch` |
| `8538ac62165d` | R01 | — | `integration/all-audits` | `Merge fix/voxel-cache-contacts into the audit integration branch` |
| `66c1d024cde7` | R01 | C289 | `integration/all-audits` | `Merge fix/tsl-loop-invariants into the audit integration branch` |
| `e1ce3c80d597` | R01 | — | `integration/all-audits` | `Merge fix/aetherloom-drag-hit into the audit integration branch` |
| `a1ca014fc67f` | R01 | — | `integration/all-audits` | `Merge fix/U-2 into the audit integration branch` |
| `d19e5037e4a9` | R01 | — | `integration/all-audits` | `Merge fix/compare-target-dir into the audit integration branch` |
| `ab5c8ee714bf` | R01 | — | `integration/all-audits` | `Merge fix/one-dimension-dispatch into the audit integration branch` |
| `c715c568fcc5` | R01 | — | `integration/all-audits` | `Merge fix/no-bench-batch-2 into the audit integration branch` |
| `e0ff94f0f522` | R01 | — | `integration/all-audits` | `Merge fix/gltf-refusals into the audit integration branch` |
| `85ce54162d4d` | R01 | — | `integration/all-audits` | `Merge fix/shutter-edge into the audit integration branch` |
| `0624e76edec8` | R01 | — | `integration/all-audits` | `Merge fix/taa-transparent into the audit integration branch` |
| `514f969e719f` | R01 | — | `integration/all-audits` | `Merge fix/lying-capsule into the audit integration branch` |
| `8f40035f01db` | R01 | — | `integration/all-audits` | `Merge fix/cookie-roll into the audit integration branch` |
| `ed7e1a961131` | R01 | — | `integration/all-audits` | `Merge agent/rev-perf into the audit integration branch` |
| `f923b29905aa` | R01 | — | `integration/all-audits` | `Merge fix/shadow-fetch into the audit integration branch` |
| `5ce53bfc2810` | R01 | — | `integration/all-audits` | `Merge fix/instance-flags into the audit integration branch` |
| `190bea5d6dc3` | R01 | — | `integration/all-audits` | `Merge fix/streaming-budget into the audit integration branch` |
| `5f5294f236b2` | R01 | — | `integration/all-audits` | `Merge fix/cloud-buffers into the audit integration branch` |
| `67f8792ed7fd` | R01 | — | `integration/all-audits` | `Merge feat/compile-ahead into the audit integration branch` |
| `478f438343cb` | R06 | — | `integration/all-audits` | `Merge feat/0.1.15-feedback-reviews-simd-and-forward-extensions into the audit integration branch` |
| `2992ec105203` | R01 | — | `integration/all-audits` | `Merge next/soft-shadow-16 into the audit integration branch` |
| `3333e2552515` | R01 | — | `integration/all-audits` | `Merge next/vanim-v5 into the audit integration branch` |
| `cb9b6cc67fdd` | R01 | — | `next/all-fixes` | `Merge pull request #2 from HardframeStudios/next/all-fixes-2` |
| `a30490e98070` | R01 | — | `feat/0.1.15-feedback-reviews-simd-and-forward-extensions; integration/all-audits` | `Merge pull request #1 from HardframeStudios/next/all-fixes` |
| `38b8354472c8` | R01 | C021 | `next/all-fixes-2` | `Merge vertex-colour` |
| `d2c7dea5127b` | R01 | — | `next/all-fixes-2` | `Merge vertex-colour` |
| `2499333846fa` | R01 | — | `next/all-fixes-2` | `Merge set-2-merged` |
| `1b50f2a43c3a` | R01 | — | `next/all-fixes-2` | `Merge ragdoll-rest` |
| `fec36cfe906a` | R01 | C012; C017 | `next/all-fixes-2` | `Merge the next set of fixes` |
| `d028d3a4de93` | R01 | — | `next/all-fixes-2` | `Merge jump-height` |
| `d8dd719454ec` | R01 | — | `next/all-fixes-2` | `Merge ragdoll-stack` |
| `00b49894377f` | R01 | — | `next/all-fixes-2` | `Merge trusted-unsafe` |
| `ae69b4f74a61` | R01 | — | `next/all-fixes-2` | `Merge unused-api` |
| `ac7eaa6c0873` | R01 | — | `next/all-fixes-2` | `Merge fix/hash-slices` |
| `5330daf00057` | R01 | — | `next/all-fixes-2` | `Merge fix/occlusion-turns` |
| `5f7060d5905e` | R01 | — | `next/all-fixes-2` | `Merge fix/liquid-tables` |
| `78eb3549b9e1` | R01 | — | `next/all-fixes-2` | `Merge next/colony-bounds` |
| `b31003e8d81f` | R01 | — | `next/all-fixes-2` | `Merge next/far-boxes` |

</details>

<details>
<summary>Merge history — 101–200 of 373</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `91078dcac0af` | R01 | — | `next/all-fixes-2` | `Merge next/hierarchy-rollback` |
| `6a5348cad214` | R01 | — | `next/all-fixes-2` | `Merge next/liquid-timestep` |
| `1895ee4e9556` | R01 | — | `next/all-fixes-2` | `Merge next/mapped-clusters` |
| `46a4dea8dae2` | R01 | — | `next/all-fixes-2` | `Merge fix/grid-index-size` |
| `c7c65e0f115c` | R01 | — | `next/all-fixes-2` | `Merge fix/broken-pixels` |
| `11bebc286e4e` | R01 | — | `next/all-fixes-2` | `Merge fix/taa-fog-history` |
| `85102a6e32dc` | R01 | — | `next/all-fixes-2` | `Merge next/sprite-streak` |
| `9df3209e265b` | R01 | — | `next/all-fixes-2` | `Merge next/shadow-layers` |
| `fecf73370c25` | R01 | — | `next/all-fixes-2` | `Merge fix/pyramid-resize` |
| `77823244684e` | R01 | — | `next/all-fixes-2` | `Merge fix/page-light` |
| `b2b22f49326b` | R01 | — | `next/all-fixes-2` | `Merge fix/late-rows` |
| `d8c919b4bb7f` | R01 | — | `next/all-fixes-2` | `Merge fix/lamp-material` |
| `3c2ffb63c59f` | R01 | — | `next/all-fixes-2` | `Merge fix/dag-rows` |
| `476a1e1e0d0b` | R01 | — | `next/all-fixes-2` | `Merge fix/box-culling` |
| `b974c32770e3` | R01 | — | `next/all-fixes-2` | `Merge fix/shadow-level` |
| `2a1bba124cfd` | R01 | — | `next/all-fixes-2` | `Merge fix/prototype-order` |
| `a73ab08509d3` | R01 | — | `next/all-fixes-2` | `Merge fix/light-links` |
| `44b790da76a5` | R01 | — | `next/all-fixes-2` | `Merge fix/hidden-names` |
| `110164f2348c` | R01 | — | `next/all-fixes-2` | `Merge fix/fog-in-view` |
| `6317dc47a6e8` | R01 | — | `next/all-fixes-2` | `Merge fix/entry-blocks` |
| `8e01d66b3c7f` | R01 | — | `next/all-fixes-2` | `Merge fix/empty-prototypes` |
| `8f08887bdd3a` | R01 | — | `next/all-fixes-2` | `Merge fix/constant-defaults` |
| `c970ad4f703e` | R01 | — | `next/all-fixes-2` | `Merge fix/atomic-structs` |
| `aed3e3d3237a` | R01 | — | `next/all-fixes-2` | `Merge fix/mirrored-camera` |
| `de3be36b8ed2` | R01 | — | `next/all-fixes-2` | `Merge fix/mirrored-clusters` |
| `f9ef8d3176d7` | R01 | — | `next/all-fixes-2` | `Merge fix/lamp-seams` |
| `40256f62f66c` | R01 | — | `next/all-fixes-2` | `Merge fix/node-roughness` |
| `28341b303a3a` | R01 | — | `next/all-fixes-2` | `Merge next/dead-particles` |
| `8db3cf7e1d53` | R01 | — | `next/all-fixes-2` | `Merge fix/cloud-bindings` |
| `9edb04479885` | R01 | — | `next/all-fixes-2` | `Merge fix/oversized-mesh` |
| `51f4e3041ebd` | R01 | — | `next/all-fixes-2` | `Merge next/ragdoll-timestep` |
| `7d99e83e93cd` | R01 | — | `next/all-fixes-2` | `Merge next/thin-floor` |
| `4d3286e40120` | R01 | — | `next/all-fixes-2` | `Merge fix/mirrored-colliders` |
| `992cbed92fdd` | R01 | — | `next/all-fixes-2` | `Merge fix/fog-tiles` |
| `0788b7acaaae` | R01 | — | `next/all-fixes-2` | `Merge fix/freed-casters` |
| `a3ad453ee745` | R01 | — | `next/all-fixes-2` | `Merge fix/global-values` |
| `69bc5a8fc7f4` | R01 | — | `next/all-fixes-2` | `Merge fix/duplicate-globals` |
| `02a12c33a174` | R01 | — | `next/all-fixes-2` | `Merge fix/lost-glsl` |
| `540bedd527e4` | R01 | — | `next/all-fixes-2` | `Merge fix/std140-buffers` |
| `d2cd11492c57` | R01 | — | `next/all-fixes-2` | `Merge fix/tsl-literals` |
| `5d5ab662f670` | R01 | — | `next/all-fixes-2` | `Merge fix/atomic-members` |
| `d6872cfa04d6` | R01 | — | `next/all-fixes-2` | `Merge next/lavapipe-culling` |
| `5c694ee73325` | R01 | — | `next/all-fixes-2` | `Merge current master into the jump height changes` |
| `9a74edf04433` | R01 | C056 | `next/all-fixes-2` | `Merge glsl-advice` |
| `0322eced6c14` | R01 | — | `next/all-fixes-2` | `Merge trusted-unsafe` |
| `725c15d8ecae` | R01 | — | `next/all-fixes-2` | `Merge ragdoll-stack` |
| `aa2ac5df509f` | R01 | — | `next/all-fixes-2` | `Merge dual-support` |
| `40bbbf3a16e2` | R01 | — | `next/all-fixes-2` | `Merge dual-support` |
| `7e62a85433d5` | R01 | — | `next/all-fixes-2` | `Merge cloud-fog` |
| `c98bfe4d3087` | R01 | — | `next/all-fixes-2` | `Merge dual-support` |
| `ef94deb933f9` | R01 | — | `next/all-fixes-2` | `Merge cloud-tile-slices` |
| `10e3ff958d85` | R01 | — | `next/all-fixes-2` | `Merge cloud-flip` |
| `6ee2a8b33f77` | R01 | — | `next/all-fixes-2` | `Merge fog-numbers` |
| `7d23dcc2c026` | R01 | — | `next/all-fixes-2` | `Merge fog-sun` |
| `c20a674fe2ec` | R01 | — | `next/all-fixes-2` | `Merge soft-shadow-steps` |
| `864adac706dd` | R01 | C038; C257; C265 | `next/all-fixes-2` | `Merge moving-floor` |
| `4fee4780b0e0` | R01 | — | `next/all-fixes-2` | `Merge spin-depenetration` |
| `bf6bd2ebf676` | R01 | — | `next/all-fixes-2` | `Merge ragdoll-energy` |
| `60e4d8fc941f` | R01 | C078 | `next/all-fixes-2` | `Merge tile-seams` |
| `e04c2a2d0acb` | R01 | — | `next/all-fixes-2` | `Merge low-preset` |
| `ea98862bb5d9` | R01 | — | `next/all-fixes-2` | `Merge fog-sun-surfaces` |
| `ecd1158d07e0` | R01 | — | `next/all-fixes-2` | `Merge frame-ms-no-post` |
| `5bacd046ecbc` | R01 | — | `next/all-fixes-2` | `Merge low-preset` |
| `a6efb72038b5` | R01 | — | `next/all-fixes-2` | `Merge timestep-halfstep` |
| `320c1f74cbd0` | R01 | — | `next/all-fixes-2` | `Merge bc7-flat-blocks` |
| `cc5cc065330b` | R01 | — | `next/all-fixes-2` | `Merge soil-seam` |
| `dd10fe17fd33` | R01 | C078 | `next/all-fixes-2` | `Merge tile-seams` |
| `fc922c5ad70e` | R01 | — | `next/all-fixes-2` | `Merge instance-table` |
| `c94852102d82` | R01 | — | `next/all-fixes-2` | `Merge exposure-precision` |
| `849c9323045d` | R01 | — | `next/all-fixes-2` | `Merge articulated-long-chain` |
| `0c04836b7842` | R01 | — | `next/all-fixes-2` | `Merge capsule-seam` |
| `67ede33eef55` | R01 | — | `next/all-fixes-2` | `Merge dag-wide-rings` |
| `318d82272f3c` | R01 | — | `next/all-fixes-2` | `Merge dag-thin-parts` |
| `503ebf142e06` | R01 | — | `next/all-fixes-2` | `Merge buffer-refusal` |
| `bd9d09553232` | R01 | — | `next/all-fixes-2` | `Merge instanced-dirty` |
| `c60300d0806f` | R01 | — | `next/all-fixes-2` | `Merge gtao-filter-switch` |
| `3d18822e26f1` | R01 | — | `next/all-fixes-2` | `Merge astar-buckets` |
| `95e7bbfcf363` | R01 | — | `next/all-fixes-2` | `Merge submit-compute-hook` |
| `160baaed1bbd` | R01 | — | `next/all-fixes-2` | `Merge skinning-rows` |
| `3f2965c5278b` | R01 | — | `next/all-fixes-2` | `Merge particles-rows` |
| `cd1781a151a8` | R01 | — | `next/all-fixes-2` | `Merge cloud-tile-slices` |
| `af8d6e29a9ef` | R01 | — | `next/all-fixes-2` | `Merge unfit-adapter` |
| `9632099501b1` | R01 | — | `next/all-fixes-2` | `Merge weak-device` |
| `0a49bb8bd5b5` | R01 | — | `next/all-fixes-2` | `Merge camera-stream-priority` |
| `abd43546f174` | R01 | — | `next/all-fixes-2` | `Merge compare-order` |
| `d359a4077444` | R01 | — | `next/all-fixes-2` | `Merge compare-cpu` |
| `79f062ba0269` | R01 | — | `next/all-fixes-2` | `Merge compile-ahead` |
| `e0185cabaecd` | R01 | — | `next/all-fixes-2` | `Merge web-rest` |
| `20b7661bff0f` | R01 | — | `next/all-fixes-2` | `Merge frames-on-the-way` |
| `00268a403f71` | R01 | — | `next/all-fixes-2` | `Merge bake-inline` |
| `71a61d743aae` | R01 | — | `next/all-fixes-2` | `Merge skin-batch` |
| `3a3952545b5c` | R01 | — | `next/all-fixes-2` | `Merge batch-lod-levels` |
| `182c1aae805f` | R01 | — | `next/all-fixes-2` | `Merge clip-sample` |
| `4c717a20c9ce` | R01 | — | `next/all-fixes-2` | `Merge arm-transpose` |
| `ca1e43fea4a2` | R01 | C027 | `next/all-fixes-2` | `Merge mirrored-cone` |
| `b2b7c3f583bb` | R01 | — | `next/all-fixes-2` | `Merge capsule-edge-normal` |
| `656df1a02751` | R01 | — | `next/all-fixes-2` | `Merge physics-edges` |
| `1ea081a966df` | R01 | C120 | `next/all-fixes-2` | `Merge ray-edges` |
| `cca7270ad714` | R01 | — | `next/all-fixes-2` | `Merge clamped-mips` |
| `6c8e633ca564` | R01 | — | `next/all-fixes-2` | `Merge lamp-distance` |

</details>

<details>
<summary>Merge history — 201–300 of 373</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `13132df83905` | R01 | — | `next/all-fixes-2` | `Merge fog-numbers` |
| `4a64ffa30031` | R01 | — | `next/all-fixes-2` | `Merge sky-distance` |
| `238b7b629ff0` | R01 | — | `next/all-fixes-2` | `Merge silent-clients` |
| `8816e35eae63` | R01 | — | `next/all-fixes-2` | `Merge clock-precision` |
| `74c95eeff0cb` | R01 | — | `next/all-fixes-2` | `Merge atomic-lines` |
| `84131dd54acd` | R01 | — | `next/all-fixes-2` | `Merge single-sided` |
| `7fe8787bd895` | R01 | — | `next/all-fixes-2` | `Merge track-precision` |
| `34370ebf446e` | R01 | — | `next/all-fixes-2` | `Merge music-pause` |
| `4670be2c8d4f` | R01 | — | `next/all-fixes-2` | `Merge resize-timings` |
| `7fcf3b983463` | R01 | — | `next/all-fixes-2` | `Merge caustics-shift` |
| `233786d7a21c` | R01 | — | `next/all-fixes-2` | `Merge soil-shift` |
| `6df5866c0078` | R01 | — | `next/all-fixes-2` | `Merge water-shift` |
| `a2e5f7c96ab4` | R01 | — | `next/all-fixes-2` | `Merge sound-shift` |
| `a8fd8649761a` | R01 | — | `next/all-fixes-2` | `Merge anchored-sound` |
| `ba0ce01f183c` | R01 | — | `next/all-fixes-2` | `Merge anchored-lights` |
| `9305518a5292` | R01 | — | `next/all-fixes-2` | `Merge taa-origin` |
| `f53a9d72c414` | R01 | — | `next/all-fixes-2` | `Merge fog-sun` |
| `0cfd5d58e6f0` | R01 | — | `next/all-fixes-2` | `Merge fog-height` |
| `e2e0ac21d651` | R01 | — | `next/all-fixes-2` | `Merge fog-origin` |
| `09b897b47145` | R01 | — | `next/all-fixes-2` | `Merge pause-ramp` |
| `0f00abf3be82` | R01 | — | `next/all-fixes-2` | `Merge downmix-ramp` |
| `50bbb4f65e69` | R01 | — | `next/all-fixes-2` | `Merge send-tails` |
| `6cdb1bcde797` | R01 | — | `next/all-fixes-2` | `Merge wide-query` |
| `f9c7434b36ce` | R01 | — | `next/all-fixes-2` | `Merge empty-hash` |
| `c3ffb9f912e2` | R01 | — | `next/all-fixes-2` | `Merge aetherloom-rest` |
| `6f47a0031721` | R01 | — | `next/all-fixes-2` | `Merge liquid-burst` |
| `887d53a93295` | R01 | — | `next/all-fixes-2` | `Merge colony-shift` |
| `eda4a0eef347` | R01 | — | `next/all-fixes-2` | `Merge cloud-flip` |
| `0529bb1661b7` | R01 | — | `next/all-fixes-2` | `Merge far-spin` |
| `2d4ea5212add` | R01 | — | `next/all-fixes-2` | `Merge whole-shadow-cutouts` |
| `c384a4b92dd6` | R01 | — | `next/all-fixes-2` | `Merge sphere-stats` |
| `1ea5dc9ccc9f` | R01 | — | `next/all-fixes-2` | `Merge residency-fast` |
| `a3a10326a24f` | R01 | — | `next/all-fixes-2` | `Merge object-rows` |
| `5aca7f7dccf8` | R01 | — | `next/all-fixes-2` | `Merge flat-rows` |
| `7e2ce260487d` | R01 | — | `next/all-fixes-2` | `Merge baked-no-area` |
| `640b9609ee08` | R01 | — | `next/all-fixes-2` | `Merge area-highlight` |
| `5da1a4088e6b` | R01 | — | `next/all-fixes-2` | `Merge device-refusal` |
| `edfa6c2a8704` | R01 | — | `next/all-fixes-2` | `Merge idle-lighting-memory` |
| `012fe9f153d6` | R01 | — | `next/all-fixes-2` | `Merge broken-pixels` |
| `2c4580f895be` | R01 | — | `next/all-fixes-2` | `Merge pyramid-resize` |
| `4609b2f5c1e6` | R01 | — | `next/all-fixes-2` | `Merge shadow-layers` |
| `be51e1623f54` | R01 | — | `next/all-fixes-2` | `Merge taa-fog-history` |
| `38266bc4b618` | R01 | — | `next/all-fixes-2` | `Merge box-culling` |
| `39a6efe6dfdb` | R01 | — | `next/all-fixes-2` | `Merge late-rows` |
| `e2a4df009905` | R01 | — | `next/all-fixes-2` | `Merge dag-rows` |
| `3a1f55e54f18` | R01 | — | `next/all-fixes-2` | `Merge lamp-material` |
| `51c7c13c04d6` | R01 | — | `next/all-fixes-2` | `Merge sprite-streak` |
| `5b2cb7edb214` | R01 | — | `next/all-fixes-2` | `Merge page-light` |
| `d766710dc9ec` | R01 | — | `next/all-fixes-2` | `Merge fog-in-view` |
| `3a2bd34a9260` | R01 | — | `next/all-fixes-2` | `Merge light-links` |
| `c9ae021a86c9` | R01 | — | `next/all-fixes-2` | `Merge empty-prototypes` |
| `de100420e01f` | R01 | — | `next/all-fixes-2` | `Merge constant-defaults` |
| `833bf21c1b8c` | R01 | — | `next/all-fixes-2` | `Merge hidden-names` |
| `7f5809ce29a6` | R01 | — | `next/all-fixes-2` | `Merge shadow-level` |
| `0786f3a29954` | R01 | — | `next/all-fixes-2` | `Merge prototype-order` |
| `622337557343` | R01 | — | `next/all-fixes-2` | `Merge atomic-structs` |
| `ba047c008874` | R01 | — | `next/all-fixes-2` | `Merge entry-blocks` |
| `79e4013f3f05` | R01 | — | `next/all-fixes-2` | `Merge nested-arrays` |
| `b4ccb4d4828c` | R01 | — | `next/all-fixes-2` | `Merge side-effects` |
| `63461c7a0914` | R01 | — | `next/all-fixes-2` | `Merge lamp-seams` |
| `44cf1fbb780b` | R01 | — | `next/all-fixes-2` | `Merge node-roughness` |
| `3b2706349db0` | R01 | — | `next/all-fixes-2` | `Merge dead-particles` |
| `3bd530faa55b` | R01 | — | `next/all-fixes-2` | `Merge cloud-bindings` |
| `a852a469b1ab` | R01 | — | `next/all-fixes-2` | `Merge oversized-mesh` |
| `673fa8757ad5` | R01 | — | `next/all-fixes-2` | `Merge mirrored-camera` |
| `054c6601d34c` | R01 | — | `next/all-fixes-2` | `Merge mirrored-clusters` |
| `0ac06d65995c` | R01 | — | `next/all-fixes-2` | `Merge ragdoll-timestep` |
| `37e84c9ffbe4` | R01 | — | `next/all-fixes-2` | `Merge thin-floor` |
| `ba9e93cc81af` | R01 | — | `next/all-fixes-2` | `Merge mirrored-colliders` |
| `00476ebcb1e0` | R01 | — | `next/all-fixes-2` | `Merge fog-tiles` |
| `e09bff68e02f` | R01 | — | `next/all-fixes-2` | `Merge freed-casters` |
| `22913de18528` | R01 | — | `next/all-fixes-2` | `Merge global-values` |
| `bce3a4d962d5` | R01 | — | `next/all-fixes-2` | `Merge duplicate-globals` |
| `f4fbb72eef83` | R01 | — | `next/all-fixes-2` | `Merge lost-glsl` |
| `2685e14d6d34` | R01 | — | `next/all-fixes-2` | `Merge std140-buffers` |
| `f16b42cc186a` | R01 | — | `next/all-fixes-2` | `Merge tsl-literals` |
| `5f41e317f28c` | R01 | — | `next/all-fixes-2` | `Merge atomic-members` |
| `e09a05144ec1` | R06 | — | `next/all-fixes-2` | `Merge lavapipe-culling` |
| `4446019e9400` | R01 | — | `next/all-fixes-2` | `Merge far-boxes` |
| `47b241c0b2eb` | R01 | — | `next/all-fixes-2` | `Merge bloom-odd-size` |
| `81947eae0f63` | R01 | — | `next/all-fixes-2` | `Merge liquid-timestep` |
| `1e7482b6b2e2` | R01 | — | `next/all-fixes-2` | `Merge mapped-clusters` |
| `3b1b2157b523` | R01 | — | `next/all-fixes-2` | `Merge hierarchy-rollback` |
| `274acc78e4d7` | R01 | — | `next/all-fixes-2` | `Merge grid-index-size` |
| `f374c5a968a5` | R01 | — | `next/all-fixes-2` | `Merge liquid-tables` |
| `48a9d771e8ee` | R01 | — | `next/all-fixes-2` | `Merge hash-slices` |
| `5235cd1cab02` | R01 | — | `next/all-fixes-2` | `Merge colony-bounds` |
| `54cab9a2be6f` | R01 | — | `next/all-fixes-2` | `Merge occlusion-turns` |
| `fd8cd5dc9f57` | R01 | — | `next/all-fixes-2` | `Merge fast-gpu-tests` |
| `cca27b6902a1` | R01 | — | `next/all-fixes-2` | `Merge lavapipe-culling` |
| `d4cbf8ce12a9` | R01 | — | `next/all-fixes-2` | `Merge batched page eviction with baked light of refused pages` |
| `c10f024eca0e` | R01 | — | `next/all-fixes-2` | `Use link damping rates for the articulated force pass` |
| `f24f7a4482aa` | R01 | — | `next/all-fixes-2` | `Use scale-aware joint inertia for momentum projection` |
| `af7f0a9d014d` | R01 | — | `next/all-fixes-2` | `Merge timestep corrections for flight and floor support` |
| `2ebfb3a89ec9` | R01 | — | `next/all-fixes-2` | `Merge triangle floor tracking for articulated bodies` |
| `a6199a38225a` | R01 | — | `fix/shutter-edge` | `Merge the shutter blur that fades edges into the cheaper TAA` |
| `0a4b89d5e1fd` | R01 | — | `fix/taa-motion-with-guard` | `Merge the cheaper motion export of TAA` |
| `e87836711e17` | R01 | — | `fix/taa-motion-with-guard` | `Merge the guard against broken pixels into the TAA edge fix` |
| `8aa4ffa2948b` | R01 | — | `feat/compile-ahead` | `Merge feat/web-rest: shader needs from one check` |
| `a7afea675993` | R01 | — | `feat/web-rest` | `Merge fix/weak-device: shader needs from one check` |

</details>

<details>
<summary>Merge history — 301–373 of 373</summary>

| SHA | Decision | Claims / finding | Review anchor(s) | Historical subject |
| --- | --- | --- | --- | --- |
| `32a2f3d0c77e` | R01 | — | `fix/dag-group-limit` | `Merge fix/lost-triangle-count with master` |
| `4090cc0112df` | R01 | — | `feat/compile-ahead` | `Merge feat/web-rest: current master` |
| `1f058bd7cb21` | R01 | — | `feat/web-rest` | `Merge master: 0.1.15` |
| `2f2e85a40749` | R01 | — | `feat/web-rest` | `Merge fix/hierarchy-room: scenes that outgrow a buffer` |
| `a21c560a69be` | R01 | — | `feat/web-rest` | `Merge fix/weak-device: shader checks on the current master` |
| `16f67112720e` | R01 | — | `fix/unsent-frame` | `Merge the geometry room fixes and the new master` |
| `8cd019b87be5` | R01 | — | `feat/compile-ahead` | `Merge feat/web-rest: the browser check asks for its frames` |
| `313b8a77770d` | R01 | — | `fix/no-bench-batch-2` | `Merge master into fix/no-bench-batch-2` |
| `3afc0f92ec8c` | R06 | — | `fix/full-shared-buffers` | `Merge fix/silent-untextured with master` |
| `a13293834f37` | R01 | — | `fix/page-light-room` | `Merge fix/untextured-clusters with master` |
| `2ad01935b0a8` | R01 | — | `fix/row-table` | `Merge fix/page-light-room with master` |
| `59628207b611` | R01 | — | `fix/untextured-clusters` | `Merge fix/full-shared-buffers with master` |
| `865621687cf1` | R01 | — | `fix/full-shared-buffers` | `Merge fix/one-bad-light with master` |
| `d51fe3fdae07` | R01 | — | `fix/hierarchy-room` | `Merge fix/row-table with master` |
| `9ca95e552925` | R06 | — | `fix/lamp-edge-redraw` | `Merge the lamp shadow material fix with the new master` |
| `6c6629f5f9b0` | R01 | — | `fix/shadow-reset` | `Merge master into fix/shadow-reset` |
| `af638ffe7808` | R01 | — | `fix/weak-device` | `Merge fix/shader-features: current master` |
| `d8ccecbc856e` | R01 | — | `fix/glsl-unused-binding` | `Merge master into fix/glsl-unused-binding` |
| `6197ba25eab7` | R01 | — | `fix/one-bad-light` | `Merge fix/too-large-mesh with master` |
| `ed765e37c56c` | R01 | — | `feat/scene-ahead` | `Merge fix/free-idle-shadow with master` |
| `21778fa61439` | R01 | — | `fix/free-idle-shadow` | `Merge fix/free-replaced with master` |
| `591d2c34f31b` | R01 | — | `fix/too-large-mesh` | `Merge feat/scene-ahead with master` |
| `0d781d0035ef` | R01 | — | `fix/free-replaced` | `Merge fix/streaming-at-limit with master` |
| `dc134705400e` | R01 | — | `fix/mirrored-model` | `Merge master into the mirrored model fixes` |
| `c5b087da169c` | R01 | — | `fix/lamp-edge-redraw` | `Merge master into the lamp shadow fixes` |
| `564e520ebf50` | R01 | — | `fix/lamp-shadow-material` | `Merge fix/idle-skin-shadow with the new master` |
| `b9d824eed0e3` | R01 | — | `fix/bad-asset-stops-all` | `Merge master` |
| `37283e3dce0e` | R01 | — | `fix/failed-upload-leaks` | `Merge fix/bad-asset-stops-all with master` |
| `1a7e45827692` | R01 | — | `fix/streaming-at-limit` | `Merge fix/failed-upload-leaks with master` |
| `80812828df44` | R01 | C202 | `fix/busy-pool` | `Merge master` |
| `ec0d857df164` | R01 | — | `fix/idle-shadow-memory` | `Merge master into fix/idle-shadow-memory` |
| `4aeb2c432014` | R01 | — | `fix/shader-features` | `Merge fix/glsl-error-lines: current master` |
| `cd0969a45585` | R01 | — | `fix/shadow-fetch` | `Merge fix/shader-features: current master` |
| `4599c9f47756` | R01 | — | `fix/tsl-loop-invariants` | `Merge master` |
| `b63678469c09` | R01 | — | `fix/idle-skin-shadow` | `Merge master into fix/idle-skin-shadow` |
| `f4839a053ad2` | R01 | — | `fix/shadow-layers` | `Merge master into fix/shadow-layers` |
| `9708d0d34fd5` | R01 | — | `fix/silent-untextured` | `Merge master into fix/silent-untextured` |
| `0841774b82fa` | R01 | — | `fix/smooth-reflection` | `Merge master into fix/smooth-reflection` |
| `d0252414bdbf` | R01 | — | `fix/glsl-error-lines` | `Merge fix/glsl-nested-arrays: current master` |
| `8438a85bd67e` | R01 | — | `fix/glsl-nested-arrays` | `Merge fix/glsl-side-effects: current master` |
| `0904e2a82b4f` | R01 | — | `fix/glsl-side-effects` | `Merge fix/glsl-contracts: current master` |
| `c8cf46f99022` | R01 | — | `fix/glsl-contracts` | `Merge fix/two-entry-shader: current master` |
| `1e2b4dc05733` | R01 | — | `fix/two-entry-shader` | `Merge master: validated modules are reflected without a second parse` |
| `f07507d51e16` | R01 | — | `fix/shadow-fetch` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `ec17766052a1` | R01 | — | `fix/weak-device` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `575ea4d8c764` | R01 | — | `fix/shader-features` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `9305cea30d3a` | R01 | — | `fix/glsl-error-lines` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `9a794ea6e31b` | R01 | — | `fix/glsl-nested-arrays` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `6da419e66b21` | R01 | — | `fix/glsl-side-effects` | `Merge fix/glsl-contracts: say what textureGrad of a shadow map reads` |
| `1655629375e9` | R01 | — | `fix/page-light-room` | `Merge fix/too-large-mesh: cheap refusals` |
| `ddc4b0eafad7` | R01 | — | `fix/hierarchy-room` | `Merge fix/page-light-room: cheap refusals` |
| `01d5066e3fc4` | R01 | — | `fix/shadow-fetch` | `Merge fix/glsl-error-lines: places of GLSL that is written out again` |
| `8e6f511dfe50` | R01 | — | `fix/weak-device` | `Merge fix/glsl-error-lines: places of GLSL that is written out again` |
| `fefac602ba54` | R01 | — | `fix/shader-features` | `Merge fix/glsl-error-lines: places of GLSL that is written out again` |
| `aa772aba2a84` | R01 | — | `fix/glsl-error-lines` | `Merge fix/glsl-contracts: shadow samplers in parentheses and arrays of std140 blocks` |
| `7ad7c94d0554` | R01 | — | `fix/glsl-nested-arrays` | `Merge fix/glsl-contracts: shadow samplers in parentheses and arrays of std140 blocks` |
| `f0b47ca76ab4` | R01 | — | `fix/glsl-side-effects` | `Merge fix/glsl-contracts: shadow samplers in parentheses and arrays of std140 blocks` |
| `bbc8e064356a` | R01 | — | `fix/hierarchy-room` | `Merge fix/page-light-room: room for hierarchies and light` |
| `f845caf6a7c2` | R01 | — | `fix/page-light-room` | `Merge fix/too-large-mesh: refused hierarchies watch the pages` |
| `f47a0c45c138` | R01 | — | `fix/too-large-mesh` | `Merge fix/streaming-at-limit: hierarchies take the place of more pages` |
| `3b49b83b3bfe` | R01 | — | `feat/web-rest` | `Merge remote-tracking branch 'origin/fix/web-check' into agent/feat-web-rest` |
| `0d85a41d85cf` | R01 | — | `fix/ragdoll-links` | `Merge branch 'agent/fix-thin-floor' into agent/fix-ragdoll-links` |
| `8f1ea91291bd` | R01 | — | `fix/weak-device` | `Merge fix/too-large-mesh: the page tells both what the card lacks and what did not fit` |
| `bbe9f481e8c1` | R01 | — | `fix/full-shared-buffers; fix/two-targets` | `Merge fix/silent-untextured: one stamp says which object has which row` |
| `25615b503a25` | R01 | — | `fix/shader-features` | `Merge branch 'fix/glsl-error-lines' into agent/fix-shader-features` |
| `1034eca0542a` | R01 | — | `feat/scene-ahead; fix/two-targets; fix/weak-device` | `Merge fix/free-idle-shadow: the motion passes follow the screen, generations of their own` |
| `21681ade5fb0` | R01 | — | `fix/free-idle-shadow; fix/two-targets; fix/weak-device` | `Merge fix/free-replaced: the motion passes follow the screen, generations of their own` |
| `87b677b505ba` | R01 | — | `fix/lamp-edge-redraw` | `Merge remote-tracking branch 'origin/fix/lamp-shadow-material' into agent/fix-lamp-edge-redraw` |
| `1f2597efe3b2` | R01 | — | `fix/free-idle-shadow; fix/two-targets; fix/weak-device` | `Merge fix/idle-shadow-memory into the freeing of replaced resources` |
| `c80cdeb89151` | R01 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Merge fix/mirrored-model: the limits of its flag bits hold for the moved code too` |
| `76d66342891e` | R01 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Merge fix/lost-fog-volumes with fix/lost-triangle-count in it` |
| `1264439e760e` | R01 | — | `fix/free-replaced; fix/two-targets; fix/weak-device` | `Merge fix/idle-skin-shadow: keep the number of a pose while the pool grows` |
| `acca26b02fcd` | R01 | — | `agent/p12-fetch-length` | `Merge branch 'agent/p12-cold-pipelines' into agent/p12-fetch-length: a first frame compiles only what it draws with` |

</details>

[Back to the decision](#decision)

## Historical tests

These are the 173 named historical tests, not the results of current product CI. “Ran to completion” means that the diagnostic reached its endpoint or used the explicitly labeled identical-body evidence. It does not mean it found no bugs. A failed historical expectation can mean the old defect is already gone. The ten exclusions are not passes.

<details>
<summary>agent/audit-vg-build — 16 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `audit/vg_build/audit_vg_build.rs` | `a_dag_invariants` | bounded older API adaptation | ran to completion | Original four-parent trigger retained. Current canonicalization API and bounded geometry; see runs/scaled/earlier/earlier.rs. |
| `audit/vg_build/audit_vg_build.rs` | `b_cut_cracks` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (compatible baseline fixture), not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `c_error_honesty` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (compatible baseline fixture), not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `d_scale_invariance` | bounded older API adaptation | ran to completion | Original four-parent trigger retained. Current canonicalization API and bounded geometry; see runs/scaled/earlier/earlier.rs. |
| `audit/vg_build/audit_vg_build.rs` | `e_level_profile` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `f_build_perf` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `g_lattice_idempotence` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (compatible baseline fixture), not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `h_determinism` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `i_duplicate_edges` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `j_terrain1500_root` | bounded older API adaptation | ran to completion | 64 × 64 in the bounded generation. The old >4-parent condition is not the current >16 storage test. |
| `audit/vg_build/audit_vg_build.rs` | `k_folds_per_level` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `l_parent_truncation_residency` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. The scaled scene completed with no printed offender. It does not establish the original 1500-grid bound. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `m_level_uniform_cracks` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `n_perf_phases` | bounded older API adaptation | ran to completion | For queue health only. 64-grid first-level control, no release-speed inference. |
| `audit/vg_build/audit_vg_build.rs` | `o_stuck_vs_scale` | identical source reused | ran to completion | Identical test body and common.rs. Cited later generation (bounded or adapted), not a second execution. Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vg_build/audit_vg_build.rs` | `p_parallel_parity` | bounded older API adaptation | ran to completion | A scaled earlier run has an obsolete 1M label (8,000 keys); the current unscaled later run also reports 160,801 welded vertices with matching partition and borders. |

</details>

<details>
<summary>agent/audit-vg-gpu — 9 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `audit/vg_gpu/poc.rs` | `checked_instance_stretch_bounds_max_singular_value` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `checked_root_group_is_zero` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_cone_cull_center_without_radius` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_cone_cull_first_person_terrain` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_cone_cull_ortho_direction_convention` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_hiz_pyramid_footprint_is_conservative` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_lod_prune_not_monotone_in_f32` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vg_gpu/poc.rs` | `poc_pool_repack_mixed_flat_and_dag_overruns` | not executed | excluded | Deliberately drives the historical pool beyond a limit. Not exercised against a live driver. See current resource accounting evidence. |
| `audit/vg_gpu/poc.rs` | `poc_stream_request_stamp_wraps_under_atomic_max` | bounded numerical transcription | ran to completion | Old arithmetic transcription only: 32,668 ticks vs 2 in the control. Not a live sample of the current shader or a measured 9.1-minute stall. Numerical transcription, not an end-to-end assertion on the current pipeline. |

</details>

<details>
<summary>agent/rev-anim — 33 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `crates/vela-animation/tests/audit_collision.rs` | `c1_wall_contact_freezes_the_body` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c1b_fix_keeps_the_body_free` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c2_floor_seams` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c2b_random_floor_heights` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c3_random_sweeps_match_f64` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c4_random_worlds_do_not_tunnel` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c5_spheres_match_brute_force` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_collision.rs` | `c6_flat_shapes_and_non_finite_input` | baseline harness | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a1_sampling_matches_the_spec` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a2_clock_drift_on_long_clips` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a3_clock_edges` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a4_lod_and_culling_keep_phase` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a5_fades` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a6_fade_freezes_the_outgoing_clip` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `a7_quantization_at_world_scale` | compatible baseline fixture | ran to completion | — |
| `crates/vela-animation/tests/audit_playback.rs` | `b1_archive_fuzz` | not executed | excluded | Untrusted archive mutation corpus excluded; non-adversarial playback covered independently. |
| `crates/vela-animation/tests/audit_playback.rs` | `b2_archive_amplification` | not executed | excluded | Resource-amplification case excluded; no claim about resilience under adversarial inputs. |
| `crates/vela-animation/tests/audit_playback.rs` | `s1_cpu_skinning_matches_f64` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `e1_envelopes_contain_random_rigs` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `e2_envelope_tightness` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `g1_rest_transforms` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `g2_influences` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `g3_flat_normals_under_morphs` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `g4_channels` | baseline harness | ran to completion | — |
| `crates/vela-bake/tests/audit_animation.rs` | `g5_siblings` | baseline harness | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p1_gpu_matches_f64` | compatible baseline fixture | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p2_pool_growth_restores_the_bind_pose` | compatible baseline fixture | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p2b_held_frame_after_streaming_shows_the_bind_pose` | compatible baseline fixture | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p3_shadow_of_a_skinned_mesh_freezes` | compatible baseline fixture | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p4_picking_uses_the_bind_pose` | compatible baseline fixture | ran to completion | — |
| `tests/audit_anim_gpu.rs` | `p5_crowd_dispatch_cost` | bounded or adapted | ran to completion | 20 actors × 256 vertices, 32 bones. Small dispatch control, not the throughput of a 1,000-actor crowd. Inherited output labels say 1000. Actual scaled workload: 20 actors × 256 vertices × 32 bones. Not a release comparison. |
| `tests/audit_mesh_contact.rs` | `m1_sphere_against_transformed_meshes` | baseline harness | ran to completion | — |
| `tests/audit_mesh_contact.rs` | `m2_transformed_boxes_are_conservative` | baseline harness | ran to completion | — |

</details>

<details>
<summary>agent/rev-assets — 41 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `crates/vela-bake/tests/audit_cost.rs` | `deterministic` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_cost.rs` | `encoder_uses_one_thread` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_cost.rs` | `images_pin_the_whole_file` | bounded or adapted | ran to completion | 192 × 96 sphere instead of 1,400 × 700. A 48-byte texture held 48 bytes, not the asset. Historical MiB counter truncates the test file size. |
| `crates/vela-bake/tests/audit_cost.rs` | `version_errors` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_fuzz.rs` | `gltf_and_glb` | not executed | excluded | Mutation workload intentionally excluded; regular glTF extraction, baking and channel controls executed. |
| `crates/vela-bake/tests/audit_fuzz.rs` | `native_container` | not executed | excluded | Arbitrary container mutations excluded; bounded, valid load paths exercised separately. |
| `crates/vela-bake/tests/audit_fuzz.rs` | `obj_text` | not executed | excluded | Mutation workload intentionally excluded. No malformed-input assurance. |
| `crates/vela-bake/tests/audit_gltf.rs` | `array_layer_limit` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_gltf.rs` | `external_paths_stay_inside` | not executed | excluded | Path-boundary experiment excluded, not a pass for untrusted assets. |
| `crates/vela-bake/tests/audit_gltf.rs` | `optional_extensions_are_dropped` | compatible baseline fixture | failed historical expectation | The historical test requires an ignored transform. KHR_texture_transform changes baked bytes. This falsifies that oracle. |
| `crates/vela-bake/tests/audit_gltf.rs` | `samplers_are_dropped` | compatible baseline fixture | failed historical expectation | The historical test requires ignored sampler settings. CLAMP_TO_EDGE output differs from default; this is not a current test failure. |
| `crates/vela-bake/tests/audit_gltf.rs` | `sparse_count_bomb` | not executed | excluded | Resource-amplification workload excluded; not a pass for untrusted assets. |
| `crates/vela-bake/tests/audit_gltf.rs` | `transforms_indices_and_topologies` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_gltf.rs` | `unused_content_is_baked` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_gltf.rs` | `valid_files_rejected` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_gltf.rs` | `vertex_colors_cost_bytes_only` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_mips.rs` | `cutout_coverage_and_fringe` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_mips.rs` | `layers_share_the_largest_extent` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_mips.rs` | `repeat_border_is_clamped` | compatible baseline fixture | ran to completion | — |
| `crates/vela-bake/tests/audit_mips.rs` | `srgb_average_normals_and_sizes` | compatible baseline fixture | ran to completion | — |
| `crates/vela-texture/tests/audit_ktx.rs` | `mutations` | not executed | excluded | Untrusted compressed-asset mutation case excluded. |
| `tests/audit_content.rs` | `instance_slots_hold_their_page` | compatible baseline fixture | ran to completion | — |
| `tests/audit_content.rs` | `precision_after_rebase` | compatible baseline fixture | ran to completion | — |
| `tests/audit_content.rs` | `rebase_border_and_children` | compatible baseline fixture | failed historical expectation | Today the operation errors with ParentedAnchor: anchors must be roots. Other controls: zero errors in 20 rebases at 1 AU, no border jiggling. |
| `tests/audit_content.rs` | `streamed_texels_match_the_file` | compatible baseline fixture | ran to completion | — |
| `tests/audit_residency.rs` | `atlas_demand_ignores_uv_range` | compatible baseline fixture | ran to completion | — |
| `tests/audit_residency.rs` | `creation_burst` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_residency.rs` | `deep_node_chain` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_residency.rs` | `demotion_deadlock` | compatible baseline fixture | failed historical expectation | Positive bug assertion no longer true. Current admission progresses; see the independent ledger and bandwidth controls. |
| `tests/audit_residency.rs` | `demotion_waits_for_bandwidth_forever` | compatible baseline fixture | ran to completion | — |
| `tests/audit_residency.rs` | `geometry_trim_cost` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_residency.rs` | `index_syscalls` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_residency.rs` | `ledger_and_convergence` | compatible baseline fixture | ran to completion | — |
| `tests/audit_residency.rs` | `one_bad_image_stops_all` | compatible baseline fixture | failed historical expectation | Positive bug assertion no longer true. Current healthy images make progress despite bad input. |
| `tests/audit_residency.rs` | `one_big_mesh_stops_all` | compatible baseline fixture | ran to completion | — |
| `tests/audit_residency.rs` | `one_window_per_frame` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_residency.rs` | `update_cost` | bounded or adapted | ran to completion | Reduced input in runs/scaled/residency.rs. Do not infer original peak resource usage or throughput. |
| `tests/audit_vulkan.rs` | `lit_pipeline_on_vulkan` | baseline harness | ran to completion | — |
| `tests/audit_vulkan.rs` | `wgsl_to_spirv` | baseline harness | ran to completion | Actual exported scene.wgsl and post_post.wgsl passed as the WGSL environment variable. Not a vacuous no-argument call. |
| `tests/audit_workers.rs` | `loads_starve_frame_jobs` | baseline harness | ran to completion | — |
| `tests/audit_workers.rs` | `wakeup_hits_a_busy_helper` | baseline harness | ran to completion | — |

</details>

<details>
<summary>agent/rev-core — 5 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `tests/audit_core.rs` | `devtools_pick_of_a_gpu_view` | baseline harness | ran to completion | — |
| `tests/audit_core.rs` | `instance_upload_bytes_when_only_the_camera_moves` | baseline harness | ran to completion | — |
| `tests/audit_core.rs` | `offcenter_clouds_gpu_vs_software` | baseline harness | ran to completion | — |
| `tests/audit_core.rs` | `shared_scene_two_renderers_upload` | baseline harness | ran to completion | — |
| `tests/audit_core.rs` | `software_vs_gpu_image_difference` | baseline harness | ran to completion | — |

</details>

<details>
<summary>agent/rev-lighting — 28 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `crates/vela-bake/tests/audit_normal_y.rs` | `green_is_not_flipped_by_the_bake` | baseline harness | ran to completion | — |
| `tests/audit_brdf_energy.rs` | `dielectric_furnace_total` | baseline harness | ran to completion | — |
| `tests/audit_brdf_energy.rs` | `metal_furnace_low_roughness` | baseline harness | ran to completion | — |
| `tests/audit_light_falloff.rs` | `falloff_table` | baseline harness | ran to completion | — |
| `tests/audit_light_falloff.rs` | `z_slices_prior_l12` | baseline harness | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `c1_nan_light_and_tiny_targets` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `c2_steady_state_generations` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `c3_mapped_normal_frames` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `c4_gpu_white_furnace` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n1_instanced_mesh_freezes_movable_shadows` | compatible baseline fixture | ran to completion | After 60 frames, instanced case 0 wrong pixels/230,400; control 31. Historical persistent freeze not reproduced. |
| `tests/audit_rev_lighting.rs` | `n2_skinned_caster_shadow_follows_pose` | compatible baseline fixture | ran to completion | Separate bounded invocation completed for all three controls. No wrong pixels out of 230,400 in each. |
| `tests/audit_rev_lighting.rs` | `n3_settled_casters_thrash_static_pages` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n3b_settle_gpu_cost` | bounded or adapted | ran to completion | 64 statics, 32 movers, 50 frames. Not a benchmark or a persistent freeze oracle. Original: zero usable samples for both variants; printed zero is not a measurement. Separate control explicitly supplied a directional light, shadow stages and polled after each fence: 10 samples/variant, median .015 vs .016 ms, no reliable ranking. |
| `tests/audit_rev_lighting.rs` | `n4_normal_map_tilts_receiver_plane` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n4b_normal_map_in_penumbra` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n5_penumbra_steps` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n6_smooth_normal_receiver_plane` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting.rs` | `n8_orientation_without_probe` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `g1_light_grid_budget` | bounded or adapted | ran to completion | Reduced 160 × 90 and 320 × 180, 8 and 32 lights, 8 Ki vs 1 Mi entries. Not evidence for full-resolution capacity. All 8 extent/count/radius combinations accounted for, each 0.0% wrong and 0.0% black at printed precision. The first 7 ran before timeout 124; final high-radius 32-light case completed in a separate invocation. |
| `tests/audit_rev_lighting2.rs` | `g2_surface_sun_ignores_fog_path` | compatible baseline fixture | ran to completion | Current result actually includes primary-surface attenuation. Not an oracle for the four auxiliary HDR shaders. |
| `tests/audit_rev_lighting2.rs` | `g3_froxel_history_noise` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `g4_light_off_lag` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `i1_small_sun_in_panorama` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `i2_prefilter_samples` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `r1_flat_ground_visibility` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `r2_silhouette_normals` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `r3_dfg_and_multiscatter` | compatible baseline fixture | ran to completion | — |
| `tests/audit_rev_lighting2.rs` | `r4_sky_weight` | compatible baseline fixture | ran to completion | — |

</details>

<details>
<summary>agent/rev-vgeom — 41 named tests</summary>

| Historic source | Test | Method | Outcome | Interpretation |
| --- | --- | --- | --- | --- |
| `audit/vgeom/audit_vgeom.rs` | `a_dag_invariants` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `b_cut_cracks` | compatible baseline fixture | ran to completion | Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `c_error_honesty` | compatible baseline fixture | ran to completion | Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `d_scale_invariance` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `e_level_profile` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `f_build_perf` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `g_lattice_idempotence` | compatible baseline fixture | ran to completion | Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `h_determinism` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `i_duplicate_edges` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `j_terrain1500_root` | bounded or adapted | ran to completion | 64 × 64 in the bounded generation. The old >4-parent condition is not the current >16 storage test. |
| `audit/vgeom/audit_vgeom.rs` | `k_folds_per_level` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `l_parent_truncation_residency` | bounded or adapted | ran to completion | The scaled scene completed with no printed offender. It does not establish the original 1500-grid bound. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `m_level_uniform_cracks` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `n_perf_phases` | bounded or adapted | ran to completion | For queue health only. 64-grid first-level control, no release-speed inference. |
| `audit/vgeom/audit_vgeom.rs` | `o_stuck_vs_scale` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. Reuse refers to the identical original function body, not a second execution. |
| `audit/vgeom/audit_vgeom.rs` | `p_parallel_parity` | compatible baseline fixture | ran to completion | A scaled earlier run has an obsolete 1M label (8,000 keys); the current unscaled later run also reports 160,801 welded vertices with matching partition and borders. |
| `audit/vgeom/audit_vgeom.rs` | `q_unquantized_dag_decode` | compatible baseline fixture | ran to completion | Cluster counts and own-box containment differ from exact per-vertex correspondence at higher LOD. Not a proof of a wrong cut. |
| `audit/vgeom/audit_vgeom.rs` | `r_last_resort_unlock_all` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `s_duplicated_faces` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `t_memory_and_packing_bound` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. |
| `audit/vgeom/audit_vgeom.rs` | `u_error_inflation` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. |
| `audit/vgeom/audit_vgeom.rs` | `v2_where_is_the_error` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `v_quality_vs_meshopt` | bounded or adapted | ran to completion | Vela samples and per-level errors only. No external reference executable or .clod trace supplied; the comparison column is missing, not a tie. |
| `audit/vgeom/audit_vgeom.rs` | `w_meshlet_quality` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. |
| `audit/vgeom/audit_vgeom.rs` | `x_cut_upper_bound` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `y_cluster_limits` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/audit_vgeom.rs` | `z_screen_triangle_sizes` | bounded or adapted | ran to completion | Bounded geometry in runs/scaled/vg.rs; labels may describe the old scale. |
| `audit/vgeom/gpu_model.rs` | `g10_pool_repack_mixed_flat_and_dag` | not executed | excluded | Repeated forced pool-overrun case withheld; source only. No GPU memory safety claim. |
| `audit/vgeom/gpu_model.rs` | `g1_g2_cone_perspective` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vgeom/gpu_model.rs` | `g6_cone_ortho` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vgeom/gpu_model.rs` | `n1_crossfade_rank_monotone` | historical CPU model | ran to completion | Numerical transcription, not an end-to-end assertion on the current pipeline. |
| `audit/vgeom/rev_gpu.rs` | `ga_budget_truncation` | baseline harness | ran to completion | — |
| `audit/vgeom/rev_gpu.rs` | `gb_occlusion_fuzz` | baseline harness | ran to completion | — |
| `audit/vgeom/rev_gpu.rs` | `gc_pool_limit` | baseline harness | ran to completion | — |
| `audit/vgeom/rev_gpu.rs` | `gd_resident_bytes` | baseline harness | ran to completion | — |
| `audit/vgeom/rev_new.rs` | `aa_shapes` | bounded compatible fixture | ran to completion | — |
| `audit/vgeom/rev_new.rs` | `ab_assets` | bounded or adapted | ran to completion | Generated 289-vertex, 512-triangle UV grid, no historical third-party models. Geometry and UV cases reached 512 → 256 → 128. |
| `audit/vgeom/rev_new.rs` | `ac_measure_parity` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/rev_new.rs` | `ad_measure_cost` | bounded or adapted | ran to completion | 256 faces, eight samples. Diagnostic only, not the original 2,048-face timing. |
| `audit/vgeom/rev_new.rs` | `ae_stall_reasons` | compatible baseline fixture | ran to completion | — |
| `audit/vgeom/rev_new.rs` | `af_uv_error` | bounded compatible fixture | ran to completion | — |

</details>

### Source and record catalog

All 289 catalog entries (272 different byte sequences). The source location is relative to the **historical** head in the branch inventory, not to the current checkout. Statements about evidence are descriptive only; no probe, archived binary, driver, sample or executable script is included. The same source may account for several named tests above. Counts in these tables are not additive.

<details>
<summary>Animation — 7 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/rev-anim` | `audit/anim/shadow_deformation.patch` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-anim` | `crates/vela-animation/examples/audit_anim_bench.rs` | scaled workload | Reduced animation import/encoding timing; not a release speed claim. |
| `agent/rev-anim` | `crates/vela-animation/tests/audit_collision.rs` | individual named tests | 8 cases: 8 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-anim` | `crates/vela-animation/tests/audit_playback.rs` | individual named tests | 10 cases: 8 ran to completion, 2 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-anim` | `crates/vela-bake/tests/audit_animation.rs` | individual named tests | 7 cases: 7 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-anim` | `tests/audit_anim_gpu.rs` | individual named tests | 6 cases: 6 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-anim` | `tests/audit_mesh_contact.rs` | individual named tests | 2 cases: 2 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |

</details>

<details>
<summary>Assets — 9 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/rev-assets` | `crates/vela-bake/tests/audit_cost.rs` | individual named tests | 4 cases: 4 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `crates/vela-bake/tests/audit_fuzz.rs` | individual named tests | 3 cases: 3 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `crates/vela-bake/tests/audit_gltf.rs` | individual named tests | 9 cases: 2 failed historical expectation, 5 ran to completion, 2 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `crates/vela-bake/tests/audit_mips.rs` | individual named tests | 4 cases: 4 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `crates/vela-texture/tests/audit_ktx.rs` | individual named tests | 1 cases: 1 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `tests/audit_content.rs` | individual named tests | 4 cases: 3 ran to completion, 1 failed historical expectation. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `tests/audit_residency.rs` | individual named tests | 12 cases: 2 failed historical expectation, 10 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `tests/audit_vulkan.rs` | individual named tests | 2 cases: 2 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-assets` | `tests/audit_workers.rs` | individual named tests | 2 cases: 2 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |

</details>

<details>
<summary>Core — 33 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/poc-CO-4` | `audit/core/.gitignore` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/poc-CO-4` | `audit/core/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/poc-CO-4` | `audit/core/run.sh` | not executed as supplied | Review-only shell orchestration. Historical engine pair built independently for accept/churn/readers. |
| `agent/poc-CO-4` | `audit/core/src/bin/accept.rs` | historical A/B | 7ee3d55 vs d3a7c48c, 256 instances. Not a comparison against the new renderer. |
| `agent/poc-CO-4` | `audit/core/src/bin/churn.rs` | historical A/B | Same historical pair, 18 frames per mode, 256 instances; no release-speed inference. |
| `agent/poc-CO-4` | `audit/core/src/bin/fuzz_motion.rs` | bounded parity | 96 frames, 59 incremental, 449 moved; no mismatches. |
| `agent/poc-CO-4` | `audit/core/src/bin/fuzz_rows.rs` | bounded parity | Seeds 0..3, 441 tables, 125 incremental; no mismatch. |
| `agent/poc-CO-4` | `audit/core/src/bin/neighbours.rs` | bounded fixture | Current scope control; separate from pre-prototype A/B. |
| `agent/poc-CO-4` | `audit/core/src/bin/readers.rs` | historical A/B after setup failure | First 256-instance case exhausted 64 bullets during 67 despawns (swap_remove on an empty vector). Unchanged binary completed both default and RESTING=1 at 512, 128 bullets, all five modes. Never counted as a new-renderer experiment. |
| `agent/poc-CO-4` | `audit/core/src/lib.rs` | harness helper | Library scaffolding for archived executables under this source root. Not a standalone mode or production library. |
| `agent/poc-CO-4` | `audit/post/half.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/main.rs` | mode dispatcher | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/meter.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/resolve.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/rig.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/spirv.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-CO-4` | `audit/post/stage.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/rev-core` | `audit/core/.gitignore` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-core` | `audit/core/Cargo.lock` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-core` | `audit/core/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-core` | `audit/core/src/bin/control.rs` | not executed | Deliberately unsafe control. No broad soundness conclusion. |
| `agent/rev-core` | `audit/core/src/bin/correct.rs` | compatible baseline fixture | Clock accumulation and rebase. Adapted expected root-only anchor rejection. |
| `agent/rev-core` | `audit/core/src/bin/fuzz_table.rs` | bounded parity | 880 comparisons. Randomized valid data, not arbitrary mutation. |
| `agent/rev-core` | `audit/core/src/bin/perf.rs` | scaled workload | All five frame modes. Scales up to 4,096 nodes; not the million-object estimate. |
| `agent/rev-core` | `audit/core/src/bin/pick.rs` | bounded fixture | Source-only extrapolations do not supersede the measured rays and frustum controls. |
| `agent/rev-core` | `audit/core/src/bin/pool.rs` | selected modes | admit and starve. Worker saturation, intentional leaks and panicking payload paths excluded. |
| `agent/rev-core` | `audit/core/src/bin/race.rs` | bounded parity | One bounded data parity run. Neither a positive race control nor sanitizer evidence. |
| `agent/rev-core` | `audit/core/src/bin/regress.rs` | bounded fixture | Hierarchy, slot retirement and stale handle controls. |
| `agent/rev-core` | `audit/core/src/bin/simd_parity.rs` | selected modes | Finite option only. Scalar tail rejected 12/3000 edge rays. Not exhaustive. |
| `agent/rev-core` | `audit/core/src/bin/sound.rs` | not executed | Unsafe memory and lifetime experiments excluded. |
| `agent/rev-core` | `audit/core/src/bin/split.rs` | scaled workload | Bounded split parity; timing under concurrent load not an optimization verdict. |
| `agent/rev-core` | `audit/core/src/lib.rs` | harness helper | Library scaffolding for archived executables under this source root. Not a standalone mode or production library. |
| `agent/rev-core` | `tests/audit_core.rs` | individual named tests | 5 cases: 5 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |

</details>

<details>
<summary>FramePerf — 32 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/audit-frame-path` | `audit/frame_path/alloc_counter.rs` | support only | Allocator observer; no product integration. |
| `agent/audit-frame-path` | `audit/frame_path/ppmdiff.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/audit-frame-path` | `audit/frame_path/probe.rs` | support only | Frame profiling hooks. Do not transplant external counters into renderer. |
| `agent/audit-frame-path` | `audit/frame_path/spawn_bench.rs` | scaled workload | 2/4/8 workers, 4 warmups, 10 measured; not a workstation-wide speed claim. |
| `agent/audit-frame-path` | `examples/audit_write_buffer.rs` | scaled workload | Queue transfer floors; benefits of merging not qualified on the full renderer. |
| `agent/audit-simd` | `audit/simd/.gitignore` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/audit-simd` | `audit/simd/Cargo.lock` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/audit-simd` | `audit/simd/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/audit-simd` | `audit/simd/README.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/audit-simd` | `audit/simd/src/bench_cull.rs` | scaled workload | Bounded calls and samples only. EPOS banner retains the old 2000 count; actual parity iterations = 100. New and old standalone timings are not comparable. |
| `agent/audit-simd` | `audit/simd/src/bench_epos.rs` | scaled workload | Bounded calls and samples only. EPOS banner retains the old 2000 count; actual parity iterations = 100. New and old standalone timings are not comparable. |
| `agent/audit-simd` | `audit/simd/src/conserv.rs` | baseline diagnostic | x86-64 controls only; no ARM benchmark credit. |
| `agent/audit-simd` | `audit/simd/src/f16.rs` | baseline diagnostic | x86-64 controls only; no ARM benchmark credit. |
| `agent/audit-simd` | `audit/simd/src/fma.rs` | baseline diagnostic | x86-64 controls only; no ARM benchmark credit. |
| `agent/audit-simd` | `audit/simd/src/main.rs` | selected modes | Scalar/AVX2 numerical controls and reduced lane modes. No NEON speed proof and no application of splat prototype. |
| `agent/audit-simd` | `audit/simd/src/parity.rs` | baseline diagnostic | x86-64 controls only; no ARM benchmark credit. |
| `agent/audit-simd` | `audit/simd/src/rcp.rs` | baseline diagnostic | x86-64 controls only; no ARM benchmark credit. |
| `agent/audit-simd` | `audit/simd/src/splat_fix.rs` | not executed | Prototype unsafely specialized kernel; not required for production per-lane correctness and not enabled. |
| `agent/audit-simd` | `audit/simd/src/thresholds.rs` | scaled workload | Bounded calls and samples only. EPOS banner retains the old 2000 count; actual parity iterations = 100. New and old standalone timings are not comparable. |
| `agent/audit-simd` | `audit/simd/src/xcrate.rs` | scaled workload | Bounded calls and samples only. EPOS banner retains the old 2000 count; actual parity iterations = 100. New and old standalone timings are not comparable. |
| `agent/rev-perf` | `audit/whole_frame/__pycache__/analyze.cpython-314.pyc` | not executed | Historical bytecode; not a separate source-level control. |
| `agent/rev-perf` | `audit/whole_frame/ab.py` | not executed as supplied | Historical analysis, matrix generation or A/B tooling tied to archived data and driver-layer instrumentation. Not independent release evidence. |
| `agent/rev-perf` | `audit/whole_frame/analyze.py` | not executed as supplied | Historical analysis, matrix generation or A/B tooling tied to archived data and driver-layer instrumentation. Not independent release evidence. |
| `agent/rev-perf` | `audit/whole_frame/layer/.gitignore` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-perf` | `audit/whole_frame/layer/VkLayer_vela_audit.json` | non-executable input / record | Layer descriptor not enabled. |
| `agent/rev-perf` | `audit/whole_frame/layer/layer.c` | not executed | Intercepting driver instrumentation excluded. Native backend tests used without installing or injecting this layer. |
| `agent/rev-perf` | `audit/whole_frame/matrix.sh` | not executed as supplied | Historical orchestration, dependent on local paths, external builds or instrumentation. Not run as an arbitrary script. |
| `agent/rev-perf` | `audit/whole_frame/memory.py` | not executed as supplied | Historical analysis, matrix generation or A/B tooling tied to archived data and driver-layer instrumentation. Not independent release evidence. |
| `agent/rev-perf` | `audit/whole_frame/stats.py` | not executed as supplied | Historical analysis, matrix generation or A/B tooling tied to archived data and driver-layer instrumentation. Not independent release evidence. |
| `agent/rev-perf` | `audit/whole_frame/table.py` | not executed as supplied | Historical analysis, matrix generation or A/B tooling tied to archived data and driver-layer instrumentation. Not independent release evidence. |
| `agent/rev-perf` | `examples/audit_floor.rs` | scaled workload | Empty submit, 1/16 passes and writes, debug-linked; no production gate. |
| `agent/rev-perf` | `src/audit.rs` | support only | Historic instrumentation alters the pipeline and timing; not a release baseline. |

</details>

<details>
<summary>Geometry — 124 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/audit-vg-build` | `audit/vg_build/audit_vg_build.rs` | individual named tests | 16 cases: 16 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/audit-vg-build` | `audit/vg_build/build_clod.sh` | not executed as supplied | Historical orchestration, dependent on local paths, external builds or instrumentation. Not run as an arbitrary script. |
| `agent/audit-vg-build` | `audit/vg_build/clod_bench.cpp` | external comparison unavailable | Requires an independent meshoptimizer or cluster-LOD comparator/configuration. No .clod reference available here. Vela-only samples do not establish a comparative win. |
| `agent/audit-vg-build` | `audit/vg_build/common.rs` | shared test helper | Helper shared by two DAG generations. See body hashes in the case table for actual evidence reuse. |
| `agent/audit-vg-build` | `audit/vg_build/fix_a_seam_lock.patch` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/audit-vg-build` | `audit/vg_build/fix_ab_combined.patch` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/audit-vg-build` | `audit/vg_build/fix_b_root_open_border.patch` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/audit-vg-build` | `audit/vg_build/fix_c_fold_guard_rejected.patch` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/audit-vg-build` | `audit/vg_build/results/baseline_abcm.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-build` | `audit/vg_build/results/baseline_all.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-build` | `audit/vg_build/results/fix_ab_abcem.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-build` | `audit/vg_build/results/st_compare.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/cmp.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_base_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_base_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_base_3.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_crowns_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_crowns_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/ab_crowns_3.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_counts.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_gaps_default.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_gaps_no_clustered_shadows.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_pass_ts_no_clustered_shadows.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_streams.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/garden_virtual_crowns_counts.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/A_base_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/A_base_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/B_dag_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/B_dag_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/C_bt.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/C_flat_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/C_flat_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/D_far2_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/D_far2_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/E_dagfar2_1.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/E_dagfar2_2.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/cnt_A.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/cnt_B.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/cnt_D.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/gpu_logs/round3/cnt_E.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/parse2.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/poc.rs` | individual named tests | 9 cases: 8 ran to completion, 1 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/audit-vg-gpu` | `audit/vg_gpu/poc_output.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/audit-vg-gpu` | `crates/vela-lighting/src/audit_probe.rs` | support only | Instrumentation for historical slots; not linked into the production renderer. |
| `agent/rev-vgeom` | `audit/vgeom/REPORT.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/rev-vgeom` | `audit/vgeom/audit_vgeom.rs` | individual named tests | 27 cases: 27 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-vgeom` | `audit/vgeom/build_clod.sh` | not executed as supplied | Historical orchestration, dependent on local paths, external builds or instrumentation. Not run as an arbitrary script. |
| `agent/rev-vgeom` | `audit/vgeom/clod_bench.cpp` | external comparison unavailable | Requires an independent meshoptimizer or cluster-LOD comparator/configuration. No .clod reference available here. Vela-only samples do not establish a comparative win. |
| `agent/rev-vgeom` | `audit/vgeom/clod_dump.cpp` | external comparison unavailable | Requires an independent meshoptimizer or cluster-LOD comparator/configuration. No .clod reference available here. Vela-only samples do not establish a comparative win. |
| `agent/rev-vgeom` | `audit/vgeom/common.rs` | shared test helper | Helper shared by two DAG generations. See body hashes in the case table for actual evidence reuse. |
| `agent/rev-vgeom` | `audit/vgeom/env.sh` | not executed as supplied | Historical orchestration, dependent on local paths, external builds or instrumentation. Not run as an arbitrary script. |
| `agent/rev-vgeom` | `audit/vgeom/glb_dump.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-vgeom` | `audit/vgeom/gpu_model.rs` | individual named tests | 4 cases: 3 ran to completion, 1 excluded. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-vgeom` | `audit/vgeom/meshlet_bench.cpp` | external comparison unavailable | Requires an independent meshoptimizer or cluster-LOD comparator/configuration. No .clod reference available here. Vela-only samples do not establish a comparative win. |
| `agent/rev-vgeom` | `audit/vgeom/results/a_inv.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/b_cut_cracks.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/batch1.done` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/c_error_honesty.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/d_scale_invariance.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/e_level_profile.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/g_lattice_idempotence.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/gpu_model.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/h_determinism.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/i_duplicate_edges.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/j_terrain1500_root.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/k_folds_per_level.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/l_parent_truncation_residency.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/m_level_uniform_cracks.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/meshlet_meshopt.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/n_perf_phases.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/o_stuck_vs_scale.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/p_parallel_parity.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/q_unquantized.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/r_last_resort.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/s_duplicated.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/s_duplicated_meshopt.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/st_compare.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/t_memory.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/u_error_inflation.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/v2_where.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/v_quality.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/w_meshlet.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/x_cut_bound.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/y_limits.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results/z_screen_tris.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/a_dag_invariants.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/af_uv_error.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/b_cut_cracks.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/c_error_honesty.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/d_scale_invariance.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/e_level_profile.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/f_build_ab.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/g_lattice_idempotence.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/gpu_model.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/gpu_tests_streaming_demo_unfixed.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/h_determinism.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/i_duplicate_edges.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/j_terrain1500_root.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/k_folds_per_level.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/m_level_uniform_cracks.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/n_perf_phases.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/o_stuck_vs_scale.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/p_parallel_parity.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/q_unquantized_dag_decode.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/r_last_resort_unlock_all.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_gpu_gpudriven.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_gpu_lavapipe.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_gpu_nvidia.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_new.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_new_25465df.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/rev_new_uv.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/s_duplicated_faces.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/st_compare.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/t_memory_and_packing_bound.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/u_error_inflation.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/v2_where_is_the_error.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/v_quality.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/w_meshlet_quality.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/x_cut_upper_bound.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/y_cluster_limits.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/results_2aecab7/z_screen_triangle_sizes.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-vgeom` | `audit/vgeom/rev_gpu.rs` | individual named tests | 4 cases: 4 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-vgeom` | `audit/vgeom/rev_new.rs` | individual named tests | 6 cases: 6 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-vgeom` | `audit/vgeom/run_st_compare.sh` | not executed as supplied | Historical orchestration, dependent on local paths, external builds or instrumentation. Not run as an arbitrary script. |

</details>

<details>
<summary>Shaders — 18 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/rev-shader` | `audit/shader/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-shader` | `audit/shader/REPORT.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/rev-shader` | `audit/shader/equiv.py` | generator / analysis only | Historical language transformation or layout comparison tooling. Current value, compilation and diagnostic controls have separate outputs. |
| `agent/rev-shader` | `audit/shader/equiv.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-shader` | `audit/shader/layout.py` | generator / analysis only | Historical language transformation or layout comparison tooling. Current value, compilation and diagnostic controls have separate outputs. |
| `agent/rev-shader` | `audit/shader/mut_results.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-shader` | `audit/shader/mutate.py` | not executed | Broad source mutation excluded; use targeted shader controls instead. |
| `agent/rev-shader` | `audit/shader/muts.json` | non-executable input / record | Saved input or metrics, not a test result on the candidate. |
| `agent/rev-shader` | `audit/shader/src/bin/backends.rs` | baseline diagnostic | 138 entry points; warnings include unsupported ES/WebGL features and unspecialized overrides. Not equivalent to the actual browser pipeline. |
| `agent/rev-shader` | `audit/shader/src/bin/device_probe.rs` | bounded fixture | Default vs no optional features, five formats, zero/mismatched dimensions, 8 bounded resizes. Device-loss recovery separately covered by Chromium. |
| `agent/rev-shader` | `audit/shader/src/bin/devtools_probe.rs` | not executed | Hostile-client experiments excluded. Browser host and ordinary DevTools use are independent. |
| `agent/rev-shader` | `audit/shader/src/bin/glsl_fuzz.rs` | not executed | Directed bounded value and validation controls instead of open-ended mutator. |
| `agent/rev-shader` | `audit/shader/src/bin/glsl_poc.rs` | bounded fixture | Layout, short circuit, control flow, atomics, index effects. Exponential/deep stress not used. |
| `agent/rev-shader` | `audit/shader/src/bin/node_parity.rs` | baseline diagnostic | Seven displayed metallic/dielectric cases: maximum 1 out of 255; no pixel over 2. |
| `agent/rev-shader` | `audit/shader/src/bin/timers.rs` | scaled workload | Timestamp and pass accounting controls with reduced shader loop duration. |
| `agent/rev-shader` | `audit/shader/src/bin/tsl_fuzz.rs` | not executed | Broad differential fuzzing and resource stress excluded; targeted TSL fixtures instead. |
| `agent/rev-shader` | `audit/shader/src/bin/tsl_poc.rs` | bounded fixture | Atomic values and pre-assignment Var::get observed; no recursive child process tests. |
| `agent/rev-shader` | `audit/shader/src/lib.rs` | harness helper | Library scaffolding for archived executables under this source root. Not a standalone mode or production library. |

</details>

<details>
<summary>Shadows — 53 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/rev-lighting` | `audit/fog/Cargo.lock` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-lighting` | `audit/fog/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-lighting` | `audit/fog/README.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/rev-lighting` | `audit/fog/REPORT.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/rev-lighting` | `audit/fog/cpu_all.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/fog/patches/vf1_octave_shadow.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/fog/patches/vf3_handoff_radial.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/fog/patches/vf5_lfv_once.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/fog/patches/vf6_froxel_lookup.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/fog/ppmdiff.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-lighting` | `audit/fog/ppmstat.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-lighting` | `audit/fog/regions.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-lighting` | `audit/fog/shaftstat.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-lighting` | `audit/fog/src/handoff.rs` | fog support module | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/fog/src/main.rs` | historical CPU model | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/fog/src/refmodel.rs` | fog support module | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/fog/src/slices.rs` | fog support module | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/fog/src/sun.rs` | fog support module | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/fog/src/temporal.rs` | fog support module | Eleven diagnostic modes. Analytical transcriptions must be checked against live transport; not real neural inference. |
| `agent/rev-lighting` | `audit/rev-lighting/cnt.py` | analysis / conversion helper | Image, table or asset transformation; not an independent test. No assertion of replaying historical external inputs. |
| `agent/rev-lighting` | `audit/rev-lighting/garden_no_settle.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/rev-lighting/n1_fix_trial.diff` | historical trial, not applied | Alternative patch or instrumentation, not a standalone runnable result. See the domain assessment of the underlying claim. |
| `agent/rev-lighting` | `audit/shading/brdf_energy.py` | bounded analytical model | Imported by the companion Monte Carlo control; quadrature results in the combined log. Python 3.12, NumPy 2.4.6. Historical expression, not necessarily the current shader. No product change on this evidence alone. |
| `agent/rev-lighting` | `audit/shading/brdf_energy_mc.py` | bounded analytical model | Python 3.12, NumPy 2.4.6. Historical expression, not necessarily the current shader. No product change on this evidence alone. |
| `agent/rev-lighting` | `audit/shading/env_spec_horizon.py` | bounded analytical model | Python 3.12, NumPy 2.4.6. Historical expression, not necessarily the current shader. No product change on this evidence alone. |
| `agent/rev-lighting` | `audit/shading/gtao_plane.py` | bounded analytical model | Python 3.12, NumPy 2.4.6. Historical expression, not necessarily the current shader. No product change on this evidence alone. |
| `agent/rev-lighting` | `audit/shading/light_digest_bench.rs` | scaled workload | Reduced light dirty-digest cost. Not a full-scene benchmark. |
| `agent/rev-lighting` | `audit/shading/naga_gl/Cargo.lock` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-lighting` | `audit/shading/naga_gl/Cargo.toml` | manifest / support | Historical build or tracking metadata. Buildable controls have independent evidence records. |
| `agent/rev-lighting` | `audit/shading/naga_gl/src/main.rs` | baseline diagnostic | Configuration differs from production: direct ES 3.10 walker encounters unspecialized overrides. Not a hardware WebGPU test. |
| `agent/rev-lighting` | `audit/shading/out/garden_base1.json` | non-executable input / record | Saved input or metrics, not a test result on the candidate. |
| `agent/rev-lighting` | `audit/shading/out/garden_l4096.json` | non-executable input / record | Saved input or metrics, not a test result on the candidate. |
| `agent/rev-lighting` | `audit/shading/out/naga_gl.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shading/vis_resolve_flip.py` | bounded analytical model | Python 3.12, NumPy 2.4.6. Historical expression, not necessarily the current shader. No product change on this evidence alone. |
| `agent/rev-lighting` | `audit/shadows/README.md` | audit prose | A source of claims, not independent runtime evidence or a candidate file. |
| `agent/rev-lighting` | `audit/shadows/out/cpu_probes.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/garden_move_1.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/garden_move_2.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/garden_move_3.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/garden_single_1.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/gpu_flat_rpdb0.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/gpu_flat_rpdb1.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/gpu_ground_rpdb0.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/gpu_ground_rpdb1.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/slots_move.err` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `audit/shadows/out/slots_move.txt` | saved output / record | Archived output, not fresh execution. See current diagnostic and individual-claim evidence instead of inferring a pass from the filename. |
| `agent/rev-lighting` | `crates/vela-bake/tests/audit_normal_y.rs` | individual named tests | 1 cases: 1 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-lighting` | `examples/audit_fog_gpu.rs` | selected modes | Updated imports; shrink and grow exercised. Different prior histories are not an identical-image oracle. No blanket application of VF patches. |
| `agent/rev-lighting` | `examples/audit_shadows.rs` | mixed / historical oracle | Eight modes complete. The classify command requires 4/4 hits at simulated frame zero and fails; see report. |
| `agent/rev-lighting` | `tests/audit_brdf_energy.rs` | individual named tests | 2 cases: 2 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-lighting` | `tests/audit_light_falloff.rs` | individual named tests | 2 cases: 2 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-lighting` | `tests/audit_rev_lighting.rs` | individual named tests | 13 cases: 13 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |
| `agent/rev-lighting` | `tests/audit_rev_lighting2.rs` | individual named tests | 10 cases: 10 ran to completion. Results and exclusions by test name; diagnostic completion alone is not a finding. |

</details>

<details>
<summary>Temporal — 13 catalog entries</summary>

| Frozen head | Original path | Status | Qualification |
| --- | --- | --- | --- |
| `agent/poc-T-11` | `audit/post/half.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/main.rs` | mode dispatcher | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/meter.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/resolve.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/rig.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/spirv.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/poc-T-11` | `audit/post/stage.rs` | post support module | Extended harness shared between T-11 and CO-4; 35 modes plus SPIR-V. Duplicated sources are not counted as separate executions. |
| `agent/rev-post` | `audit/post/main.rs` | mode dispatcher | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |
| `agent/rev-post` | `audit/post/meter.rs` | post support module | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |
| `agent/rev-post` | `audit/post/resolve.rs` | post support module | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |
| `agent/rev-post` | `audit/post/rig.rs` | post support module | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |
| `agent/rev-post` | `audit/post/spirv.rs` | post support module | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |
| `agent/rev-post` | `audit/post/stage.rs` | post support module | 28 modes + specialized SPIR-V command in this earlier source. Controls use the later compatible dispatcher where applicable, not an independent run of this exact revision. |

</details>

[Back to the decision](#decision)

## Feedback and post controls

The 34 native cases below were evaluated on `19119b69`, where the probes were authored. A distinct web assertion was checked in two configurations on that snapshot, then repeated on the candidate source for each code line. It only contributes one additional **logical** assertion. The post-processing modes are a separate diagnostic population.

<details>
<summary>Native review snapshot — 9 passed and 25 failed</summary>

| Historical suite | Assertion | Snapshot outcome |
| --- | --- | --- |
| `vela-bake-suite` | `review_015b::new_curved_shell_keeps_its_volume` | failed historical assertion |
| `vela-bake-suite` | `review_015b::new_small_solids_bake` | failed historical assertion |
| `vela-bake-suite` | `review_015b::old02_nonplanar_side_diagonal` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::clip::new_cap_color_per_face` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::clip::new_random_cuts_stay_closed` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::clip::old08_cap_repeated_plane` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::clip::old08_cap_scale` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::clip::old08_cap_uvs_without_surface_uvs` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::commands::old11_pending_counter_after_race` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::commands::old11_pending_counter_lifetime` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::minor_dag_saturated_storage_prefix` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::minor_dag_subtracts_before_clamping` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::new_instanced_raycast_parity` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::new_layer_zero_mesh_casts` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::new_strict_lod_error_leaves_scene_clean` | failed historical assertion |
| `vela-engine-cpu` | `review_015b::old10_renderer_paths` | passed historical assertion |
| `vela-engine-cpu` | `review_015b::old13_triangle_filter_grazing` | passed historical assertion |
| `vela-engine-gpu` | `review_015b::hooks::new_wrapping_table_keeps_the_hooks` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::hooks::old05_phase_with_hooks` | passed historical assertion |
| `vela-engine-gpu` | `review_015b::hooks::old07_surface_hook_on_glass` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::new_ao_leaves_a_flat_floor` | passed historical assertion |
| `vela-engine-gpu` | `review_015b::new_failed_frame_keeps_cache_invalid` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::new_manual_shadow_pass_between_renders` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::new_receiver_moves_with_cache_off` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::new_translucent_polyline_joint` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::old01_equal_hook_shares_the_frame_group` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::old03_public_textured_module` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::old04_shadow_cache_edits` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::old06_ao_with_hooks_and_two_encodes` | failed historical assertion |
| `vela-engine-gpu` | `review_015b::oldp2_render_into_a_mip` | failed historical assertion |
| `vela-ui-suite` | `review_015b::clipped_inner_scrollbar_is_inert` | failed historical assertion |
| `vela-ui-suite` | `review_015b::disabled_scrollbar_is_inert` | failed historical assertion |
| `vela-ui-suite` | `review_015b::small_scroll_click_does_not_panic` | failed historical assertion |
| `vela-ui-suite` | `review_015b::small_scroll_paint_does_not_panic` | failed historical assertion |

</details>

<details>
<summary>Web face-mask assertion — historical failures and both corrections</summary>

| Snapshot | WebAssembly | Assertion | Outcome |
| --- | --- | --- | --- |
| 19119b69 | default | `parallel_box_faces_match_scalar` | failed historical assertion, 0 != 15 |
| feature | default | `parallel_box_faces_match_scalar` | passed, 72 directions/starts/faces |
| master | default | `parallel_box_faces_match_scalar` | passed, 72 directions/starts/faces |
| 19119b69 | simd128 | `parallel_box_faces_match_scalar` | failed historical assertion, 0 != 15 |
| feature | simd128 | `parallel_box_faces_match_scalar` | passed, 72 directions/starts/faces |
| master | simd128 | `parallel_box_faces_match_scalar` | passed, 72 directions/starts/faces |

</details>

<details>
<summary>Post-processing — 36 modes, including failed initial attempts</summary>

| Mode | Initial exit | Initial observation | Later control | Interpretation |
| --- | --- | --- | --- | --- |
| `silhouette` | 1 | historical variant anchor absent | additional control completed | Removed the unavailable historic variant. Current sky and wall controls agree (23.71 dB last; 24.19 dB averaged; 0.0155 flicker). No old patch comparison. |
| `upscale` | 1 | historical variant anchor absent | additional control completed | Current engine only. At 0.5 scale, 32 phases gave 22.28 dB vs 21.66 for 8. Does not isolate the original rejected shader substitution. |
| `pan` | 0 | commands completed; inspect values | no separate invocation | Multiple filter variants. Lower edge contrast is not by itself a correctness failure; no default changed. |
| `poison` | 0 | commands completed; inspect values | no separate invocation | Path-specific finite recovery. Read all time points, not just the last row. Not proof that all malformed HDR inputs are safe. |
| `exposure-scale` | 1 | historical variant anchor absent | additional control completed | Current branch shader without old variants. Sampled high radiance cases show 23.71 dB and a mean level ratio 0.912. No historic A/B claim. |
| `far-depth` | 0 | commands completed; inspect values | no separate invocation | At near 0.01 and distance 1,000,000 the stored half-depth is zero. Not a complete camera-history acceptance oracle. |
| `jitter-mean` | 0 | commands completed; inspect values | no separate invocation | Cycle mean zero in both axes. Old unconditional drift claim is not supported. |
| `cloud-motion` | 0 | commands completed; inspect values | no separate invocation | Moving part 3.20 px and still part 0.00 px in both orderings. Does not exercise changing equal-depth ownership. |
| `sparse-upload` | 0 | commands completed; inspect values | no separate invocation | Two movers separated by a million rows use 192 bytes, vs 144 for adjacent rows. Not a full-range copy. |
| `shutter` | 0 | commands completed; inspect values | no separate invocation | 32 px/frame: energy .993, width 16.11 vs 16 predicted. Other speeds in the log. |
| `disocclusion` | 1 | historical variant anchor absent | additional control completed | Current-only readout after stale shader anchor. Uncovered masks, not all-screen PSNR, answer this question; empty/identical masks can reach 120 dB. |
| `real-motion` | 1 | historical variant anchor absent | additional control completed | On the current shader, 1.3 px/frame edge PSNR was 11.45 vs 11.59 without AA. The historical alternative was not tested as written. |
| `mip-bias` | 0 | commands completed; inspect values | no separate invocation | One texel per display pixel maps to level zero at 0.5 scale in the probe. |
| `cadence` | 0 | commands completed; inspect values | no separate invocation | 192 samples over 300 simulated frames. The actual new timer backlog and view reset have separate GPU controls. |
| `rebase-exposure` | 0 | commands completed; inspect values | no separate invocation | Compare none, rebase and TAA toggle traces; do not conflate meter retention with neural volume validity. |
| `gtao-phase` | 0 | commands completed; inspect values | no separate invocation | Jitter off/on 46.25/46.38 dB on this fixture. Insufficient to change a default. |
| `adaptation` | 0 | commands completed; inspect values | no separate invocation | Direction and rate sweep. This is a step-response measurement, not an assertion of absolute accuracy on all targets. |
| `sampling` | 0 | commands completed; inspect values | no separate invocation | At p05–p95, exact +3.170 vs mean +3.169 EV on this sampled scene; no universal sampling conclusion. |
| `invariants` | 0 | commands completed; inspect values | no separate invocation | 208 solar-disc cells. Sampled filmic curves monotone at the tested settings. |
| `controller` | 0 | commands completed; inspect values | no separate invocation | Synthetic costs and sample cadence, not actual GPU throughput. Compare dynamic-resolution proof in the final gate. |
| `fog-history` | 124 | deadline | additional control completed | Original timed out; reduced 192×108 completed all 4 camera/post pairs. 63/63 accepted each; 46.92–49.27 dB. Not the origin-generation regression. |
| `real-silhouette` | 0 | commands completed; inspect values | no separate invocation | Full renderer fixture, distinct from shader substitutions. See sky/wall by mode. |
| `resolution-reset` | 0 | commands completed; inspect values | no separate invocation | Initial settling is distinct from rebase (1 frame back to 0.5, 0 reallocations on the latter). |
| `reallocation` | 0 | commands completed; inspect values | no separate invocation | Observed medians of 22.917 vs 19.612 ms in historical harness. No isolated paired optimization proof. |
| `far-origin` | 0 | commands completed; inspect values | no separate invocation | 64 km origin: reported max .0001 px in this motion/projection fixture. |
| `round-trip` | 0 | commands completed; inspect values | no separate invocation | Image store to RGBA16F matches truncation on all 4096 inputs and nearest on 1994 on this adapter. Not a cross-vendor guarantee. |
| `meter-variants` | 124 | deadline | additional control completed | First run timed out. Reduced comparison: 240 Hz appearance .9902 baseline vs 1.0 RGBA32F. Variants and precision assumptions are not a blanket replacement. |
| `taa-bias` | 1 | historical variant anchor absent | additional control completed | Adjusted the historical substitution to current clamped output. At feedback .98, level .71, noise .3: mean −.9945% vs −.0029% rounded. Not a production acceptance comparison. |
| `bloom-format` | 0 | commands completed; inspect values | no separate invocation | Format-dependent quantization over repeated passes. Not sufficient evidence to change format or memory budget globally. |
| `far-velocity` | 0 | commands completed; inspect values | no separate invocation | Compare native, half, zero and float depth in motion history; the extreme case printed .185 for all four. |
| `ssr` | 0 | commands completed; inspect values | no separate invocation | At 64 steps, 1.7 m / −10 degrees, 1.95% of expected floor pixels missed. Screen-space limitations need a matched reference. |
| `motion-cost` | 0 | commands completed; inspect values | no separate invocation | 2048 static rows, camera-only, zero transforms; historical labels and wall times are not a live scene gate. |
| `meter-cost` | 0 | commands completed; inspect values | no separate invocation | Reduced 8×8 interleaved timing control for the meter variants. Not a frame time. |
| `taa-cost` | 0 | commands completed; inspect values | no separate invocation | At 256×144, median 154.4 vs 155.8 microseconds. No significant product ranking established. |
| `resolve-cost` | 1 | historical variant anchor absent | additional control completed | Historical anchor gone. Only the unmodified current resolve was measured (256×144, 10 samples, 2 dispatches): median .778 ms. Not an A/B test. |
| `spirv` | 0 | process completed with per-entry errors | additional control completed | Zero process exit, but unspecialized walker reported unresolved overrides. Independently setting the override to both values compiled all 6 entries. Do not count a bare walker pass or a Vulkan failure. |

</details>

[Back to the decision](#decision)

## Verification ledger

These 68 records include overlapping test runs, hardware limits, deliberately failing pre-fix controls and historical assertions. “After C154” and “after C071” identify when the check ran, not a claim that every earlier check was rerun after every later correction. The source commits in the decision are the final integration points.

<details>
<summary>Feature — 37 records</summary>

| Stage | Check | Outcome | Counts or observation | Coverage and limits |
| --- | --- | --- | --- | --- |
| initial | cargo test --workspace --all-features --tests --no-fail-fast | pass | 743 passed; 0 failed; 1 ignored | Full integration snapshot, before C154 and C071; one export-only test run by web gate. |
| initial | audio and UI doctests | pass | 2 passed; 0 failed; 0 ignored | Documentation tests for packages with executable examples. |
| initial | llvmpipe pixel tests | pass | 3 passed; 0 failed; 0 ignored | Occlusion, cutouts, spawn/despawn; Vulkan software driver. |
| after C154 | HDR mip packet and leakage | pass | 2 passed; 0 failed; 0 ignored | Two equal-size targets, levels 0/2/4, alternating colors, near vs far mip control. |
| after C154 | GPU render callers | pass | 32 passed; 0 failed; 0 ignored | Affected GPU callers; includes SSR, fog, post, surfaces, prewarm. Overlaps other rows. |
| after C154 | llvmpipe target swap | pass | 1 passed; 0 failed; 0 ignored | Same normal swap regression on Mesa LLVM Vulkan driver. |
| after C071 | all-feature engine CPU test binary | pass | 247 passed; 0 failed; 0 ignored | Packet clients and scalar/packet mask, including signed zero, near, horizon and mixed lanes. |
| after C071 | Node wasm32 default | pass | 12 passed; 0 failed; 0 ignored | Web target cpu.rs with face oracle. |
| after C071 | Node wasm32 +simd128 | pass | 12 passed; 0 failed; 0 ignored | Explicit -Ctarget-feature=+simd128. Same test target; not 12 additional distinct tests. |
| initial | cargo quick | pass | 174 + 5 passed | CPU quick configuration plus NPU CLI tests. |
| initial | Chrome host, first run | failure retained | 0.06443 m > 0.05 m | Reproduced camera displacement from step + gravity on frozen physics without horizontal input; possible timing-sensitive ledge settling, not proof that scheduling is faultless. |
| initial | Chrome host isolated | pass | 378 pipelines at 60 fps | Unchanged host assertion; full simultaneous gate rerun after C154 below. |
| after C154 | cargo run -p vela-web-tests | pass with nonfatal wasm lint warnings | 11 Node; 1 export test; 318 Chrome shaders; 379 pipelines | Live GPU page, scene readback and example host, device and GPU process restoration. Later C071 adds a Node-only regression and exercises CPU picking separately. |
| after C154 | cargo run -p vela-lint; cargo check --lib --no-default-features | pass | fmt, default, all, reduced, no-default | No policy thresholds or skips added. |
| after C071 | cargo run -p vela-lint; cargo check --lib --no-default-features | pass | fmt, default, all, reduced, no-default | No policy thresholds or skips added. |
| after C154 | optimized all-feature examples | pass | 4 programs | Garden, Terrain, Volumetrics, render_methods. |
| after C071 | optimized all-feature examples | pass | 4 programs | Garden, Terrain, Volumetrics, render_methods. |
| before C154 | equal-sized targets regression, pre-fix library | expected failure | wrong red 15360 vs 0 for blue at mip 2 | Same Rust regression now passing on RADV and llvmpipe. Frozen 11cb40e8 rlib. |
| after C154 | headless application runs | pass | 10 captures; one expected strict refusal | Final renderer releases prior to independent public slab correction; no PPM for intentional refusal. |
| independent | nearest rank reported P95 | pass | 60/60 | Twenty lengths per implementation including zero and small samples. Old implementation misses 11 each. |
| independent | BC7 decode against bcdec_rs | pass | 65,536 exact solids, 0/256 opacity losses, 4,099 nonuniform identical | Does not alter the explicit Mode 6 entry point. |
| independent | capsule inertia vs f64 | pass | 0/135 beyond 1 ppm; frozen 66/135 | No general solver repair. |
| independent | atomic and non-atomic GLSL diagnostics | pass | both glsl:5:12 | Intentional input errors; only span restoration, not shader language semantics. |
| independent | abandoned encoders, command buffers, successful submissions | pass | 8/8 cleared, final stamp 8 length 64 | Explicit GPU fence before each tick, not an assumed 20 ms latency. |
| after C071 | mixed ray packets native and AArch64 | pass | 0/576 each; additional finite 0/8192, parallel 0/8192 native | No misses in these controls. QEMU instruction emulation, not physical performance. |
| after C071 | vela-compare garden | exit 0, background load; NOT decisive | == garden: 8 pairs in 45 s gpu: no difference above 1.9 %, -1.0 % (33.150 -> 32.815 ms), noise 1.9 % cpu: too noisy to tell, -9.3 % (2.155 -> 1.955 ms), noise 28.3 % unreliable: something else kept the GPU 19 % busy before the runs | Last reported frame, default scene; GPU already active. Original pre-C154 pair also retained. |
| after C071 | vela-compare volumetrics | exit 0, background load; NOT decisive | == volumetrics: 10 pairs in 30 s gpu: too noisy to tell, -2.1 % (13.690 -> 13.400 ms), noise 6.2 % unreliable: something else kept the GPU 17 % busy before the runs | Last reported frame, default scene; GPU already active. Original pre-C154 pair also retained. |
| frozen and candidate | ORT device discovery | hardware limit | AMD CPUExecutionProvider id 0 only | Strict endpoints refuse unsupported devices. This is not evidence of accelerator throughput. |
| frozen and candidate | CLI launch and rejection matrix | pass | 13/13 matched on each | The launcher and the nested examples were built from the feature source, not the archive cache. Preserve earlier toolchain failure. |
| frozen and candidate | actual model replies on ORT CPU | pass | 37/37 normalized; 6/6 partial slices exact | Hash, length, byte agreement and rejection rows; only elapsed time stripped. |
| independent | worker graphs, three scenes by three graph kinds | measured, CPU only | 9 x 20 measured, 2 warm-up per graph | ORT processing durations, not client end-to-end. |
| after C154 | Vulkan and CPU ORT transport replay | pass | 1 native LDR; 8 HDR on CPU ORT; five rebases | Same world image after vertical origins. Real GPU callbacks, timer retirement, no implicit submission after hook failure. |
| after C154 | Garden automatic, strict and explicit modes | pass | strict refusal; automatic 16 native; CPU 12/24 ONNX | Explicit CPU mode: 3 submissions, 2 uploads, no rejections. |
| after C154 | moving weather jobs, CPU volumetrics and Hybrid | pass | Garden 23, Terrain 10 updates; volumetrics 20/24 ONNX | 112 frames per moving scene. No physical NPU. Async images are not byte-equality oracles. |
| after C071 | warmed release garden | no significant slowdown in these samples | gpu_ms -0.319% vs 0.704% noise; cpu_ms +1.100% vs 2.533% noise; wall_ms -0.189% vs 0.851% noise | Single configuration, 16 alternating pairs after one discarded warm-up pair. |
| after C071 | warmed release volumetrics | high noise; not decisive | gpu_ms -0.554% vs 4.870% noise; wall_ms -0.099% vs 5.926% noise; froxel_ms -0.723% vs 2.800% noise | Single configuration, 16 alternating pairs after one discarded warm-up pair. |
| after C071 | resident release volumetrics | no significant slowdown in these samples | gpu_ms +0.434% vs 0.906% noise; froxel_ms -0.106% vs 1.737% noise; wall_ms +0.830% vs 1.513% noise | Two resident processes; 24 matched blocks after four warm-up blocks, seven frames per block, one process at a time. 1280x720 native fog only. |

</details>

<details>
<summary>Historical — 3 records</summary>

| Stage | Check | Outcome | Counts or observation | Coverage and limits |
| --- | --- | --- | --- | --- |
| 19119b69 | native feedback snapshot | historical failures retained | 9 passed; 25 failed | A different branch and API, not the integration gate. |
| 19119b69 | additional wasm assertion | historical failures retained | 0/1 in default and simd128 | The 35th logical feedback test. Fixed and re-executed in both candidates. |
| agent probes | named historical tests | mixed evidence | 158 completed incl. 11 identical-source reuses; 5 old assertions false; 10 excluded | Exit zero is not equivalent to defect-free. Fixture and method recorded per case. |

</details>

<details>
<summary>Master — 28 records</summary>

| Stage | Check | Outcome | Counts or observation | Coverage and limits |
| --- | --- | --- | --- | --- |
| initial | cargo test --workspace --all-features --tests --no-fail-fast | pass | 714 passed; 0 failed; 1 ignored | Full integration snapshot, before C154 and C071; one export-only test run by web gate. |
| initial | audio and UI doctests | pass | 2 passed; 0 failed; 0 ignored | Documentation tests for packages with executable examples. |
| initial | llvmpipe pixel tests | pass | 3 passed; 0 failed; 0 ignored | Occlusion, cutouts, spawn/despawn; Vulkan software driver. |
| after C154 | HDR mip packet and leakage | pass | 2 passed; 0 failed; 0 ignored | Two equal-size targets, levels 0/2/4, alternating colors, near vs far mip control. |
| after C154 | GPU render callers | pass | 27 passed; 0 failed; 0 ignored | Affected GPU callers; includes SSR, fog, post, surfaces, prewarm. Overlaps other rows. |
| after C154 | llvmpipe target swap | pass | 1 passed; 0 failed; 0 ignored | Same normal swap regression on Mesa LLVM Vulkan driver. |
| after C071 | all-feature engine CPU test binary | pass | 229 passed; 0 failed; 0 ignored | Packet clients and scalar/packet mask, including signed zero, near, horizon and mixed lanes. |
| after C071 | Node wasm32 default | pass | 12 passed; 0 failed; 0 ignored | Web target cpu.rs with face oracle. |
| after C071 | Node wasm32 +simd128 | pass | 12 passed; 0 failed; 0 ignored | Explicit -Ctarget-feature=+simd128. Same test target; not 12 additional distinct tests. |
| after C154 | cargo run -p vela-web-tests | pass with nonfatal wasm lint warnings | 11 Node; 1 export test; 221 Chrome shaders; 381 pipelines | Live GPU page, scene readback and example host, device and GPU process restoration. Later C071 adds a Node-only regression and exercises CPU picking separately. |
| after C154 | cargo run -p vela-lint; cargo check --lib --no-default-features | pass | fmt, default, all, reduced, no-default | No policy thresholds or skips added. |
| after C071 | cargo run -p vela-lint; cargo check --lib --no-default-features | pass | fmt, default, all, reduced, no-default | No policy thresholds or skips added. |
| after C154 | optimized all-feature examples | pass | 3 programs | Garden, Terrain, Volumetrics. |
| after C071 | optimized all-feature examples | pass | 3 programs | Garden, Terrain, Volumetrics. |
| before C154 | equal-sized targets regression, pre-fix library | expected failure | wrong red 15360 vs 0 for blue at mip 2 | Same Rust regression now passing on RADV and llvmpipe. Candidate library before the mip fix. |
| after C154 | headless application runs | pass | 4 captures | Final renderer releases prior to independent public slab correction; no PPM for intentional refusal. |
| independent | nearest rank reported P95 | pass | 40/40 | Twenty lengths per implementation including zero and small samples. Old implementation misses 11 each. |
| independent | BC7 decode against bcdec_rs | pass | 65,536 exact solids, 0/256 opacity losses, 4,099 nonuniform identical | Does not alter the explicit Mode 6 entry point. |
| independent | capsule inertia vs f64 | pass | 0/135 beyond 1 ppm; frozen 66/135 | No general solver repair. |
| independent | atomic and non-atomic GLSL diagnostics | pass | both glsl:5:12 | Intentional input errors; only span restoration, not shader language semantics. |
| independent | abandoned encoders, command buffers, successful submissions | pass | 8/8 cleared, final stamp 8 length 64 | Explicit GPU fence before each tick, not an assumed 20 ms latency. |
| after C071 | mixed ray packets native and AArch64 | pass | 0/576 each; additional finite 0/8192, parallel 0/8192 native | No misses in these controls. QEMU instruction emulation, not physical performance. |
| after C071 | vela-compare garden | exit 0, background load; NOT decisive | == garden: 8 pairs in 45 s gpu: no difference above 2.1 %, +0.2 % (33.000 -> 33.070 ms), noise 2.1 % cpu: too noisy to tell, -4.6 % (1.940 -> 1.850 ms), noise 25.4 % unreliable: something else kept the GPU 16 % busy before the runs | Last reported frame, default scene; GPU already active. Original pre-C154 pair also retained. |
| after C071 | vela-compare volumetrics | exit 0, background load; NOT decisive | == volumetrics: 10 pairs in 30 s gpu: too noisy to tell, -2.3 % (13.995 -> 13.670 ms), noise 8.8 % unreliable: something else kept the GPU 14 % busy before the runs | Last reported frame, default scene; GPU already active. Original pre-C154 pair also retained. |
| frozen and candidate | voxel world/filter synchronization | pass after expected failure | false vs true before; five filter combinations restored | Feature already includes the corresponding behavior. |
| after C071 | warmed release garden | no significant slowdown in these samples | gpu_ms -0.087% vs 0.790% noise; cpu_ms -1.119% vs 4.613% noise; wall_ms -0.046% vs 0.413% noise | Single configuration, 16 alternating pairs after one discarded warm-up pair. |
| after C071 | warmed release volumetrics | high noise; not decisive | gpu_ms -0.023% vs 10.254% noise; wall_ms -0.036% vs 9.156% noise; froxel_ms +0.563% vs 3.869% noise | Single configuration, 16 alternating pairs after one discarded warm-up pair. |
| after C071 | resident release volumetrics | no significant slowdown in these samples | gpu_ms -0.033% vs 0.756% noise; froxel_ms +0.362% vs 2.106% noise; wall_ms +0.077% vs 1.607% noise | Two resident processes; 24 matched blocks after four warm-up blocks, seven frames per block, one process at a time. 1280x720 native fog only. |

</details>

[Back to the decision](#decision)
