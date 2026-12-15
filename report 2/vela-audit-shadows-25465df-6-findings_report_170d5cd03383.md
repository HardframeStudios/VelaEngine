---
id: report_170d5cd03383
title: "Vela audit shadows @25465df: 6 findings"
project: velaengine
report_type: audit
status: active
tags: [audit, poc, shadows, csm, shadow-cache, pcf]
card_id: card_bde2a3b72437
card_links: [{card_id: card_bde2a3b72437, kind: evidence_for}]
commit_sha: 25465df
created_at: "2026-12-15T20:43:04.141Z"
updated_at: "2026-12-15T20:43:13.269Z"
content_hash: "sha256:d266d5d3bb2a60164e5918414b1e655921c38685fff0cafdb31b7e97eb60eec0"
---

# Vela audit — shadows (SD) @25465df: 6 findings

Branch `agent/audit-shadows` @ `00d4dfb` (PoCs: `29fc169`). Audit-only shader/engine taps are listed in `audit/shadows/README.md`; master untouched.
GPU: RTX 4060 Ti, shared (other GPU clients active; utilisation 2–21 % between runs). GPU numbers are from 3 alternating runs; CPU timings vary ±2× with host load, ranges given.

| ID | severity | class | where | measured impact |
|---|---|---|---|---|
| SD-1 | high | constant receiver depth across a wide PCF kernel | `forward_lit.glsl:478-543` | unoccluded sunlit ground reads 0.89 (row mean, pixels to 0.80) at every cascade start, 100 % of sunlit ground pixels < 0.98; RPDB fix → 1.000, same shadows, leak −30 %, cost below timer resolution |
| SD-2 | medium | penumbra set by texel size, not by geometry | `forward_lit.glsl:509-543`, `lib.rs:191` | 10–90 % width 27/82/206/420 mm in c0..c3, ×3.02/×2.51/×2.05 jump at each split; 5–15× too sharp for garden canopy shadows in c0/c1 |
| SD-3 | medium | tolerance in angle space instead of projected world error | `cache.rs:36,191,218` | sun may turn 0.181° before rebuild; at the garden sun a 20 m caster's shadow tip is 2.56 m off (41 c0 ground texels), then all 4 layers pop at once |
| SD-4 | low | cache padding applied to per-frame layers | `cache.rs:205-268`, `lighting_shadows.rs:123-160` | every layer (incl. movables redrawn each frame) uses 1.18× larger texels (1.39× area) than the live fit |
| SD-5 | low | worst-case reservation + per-event realloc (prior G-8 residue) | `lighting_shadows.rs:288-299`, `gpu_cull_buffers.rs:545` | static slots s0/s1 grow to 32.56 MB per rebuild and shrink next frame: 54 realloc events, 849.5 MB created in 330 frames; no measurable GPU time |
| SD-6 | low | f32 light-space grid far from origin | `csm.rs:228-279` | raster-grid drift 0.016–0.031 texel/frame at 1 km, 0.19 at 8 km (> 1/256 raster snap) unless `Scene::rebase_origin` is used |

## Prior findings at HEAD

| ID | status | proof |
|---|---|---|
| L-1 | fixed | `gpu_upload.rs:226` `cascade_end = split_far`; blend band reachable (`tests/lighting.rs` asserts `fade_plane < split_far`); GPU flat probe shows continuous visibility across splits (image below) |
| L-2 | fixed | offsets are now texel units. Per-texel weights of the 9-tap path: `[1-f, 2-f, 3-f, 2+f, 1+f, f]` (sum 9) = exact tent R = 3; 4-tap: `[1-f, 2-f, 1+f, f]` (sum 4) = tent R = 2. Both continuous and monotone in f |
| L-3 | fixed | `audit_shadows revision`: geometry, cast_shadows, take+insert, hide, show, parent move, remove, static→movable each bump `static_revision` and miss 4/4 once; movable move and material edit do not |
| L-4 | fixed | `cache.rs:211-217`: cached radius ≤ 1.475·live + 0.25, `caster_back_distance` stored, `live_back` in the z test |
| L-5 | fixed | `gpu_upload.rs:234`: bias = 1.5·texel/depth_span → c0 14.3 mm (1.75 texel incl. the 0.25-texel sun shift) vs 131 mm before |
| L-6 | fixed | `refresh_static_revision` median 0.4–1.6 µs at 56 518 / 113 776 statics (4 runs) vs 225.6 / 650.5 µs before |
| L-17 | fixed | `lighting_extract.rs:120` and `lighting_casters.rs:105` divide the world error by `stretch(world.matrix3)` |
| C-6 | fixed (GPU) | `gpu_renderer.rs:474` → `extract_casters_from_table` skips `!cast_shadows` (`view_extract.rs:354`); software `ShadowMap::update` takes the caller's list, `RenderList::capture_casters` (`view.rs:471`) provides the filtered one |
| F1 / G-7 | fixed | garden HEAD: Shd 0.73–0.74 ms standing; camera traversal shadow mean 1.07–1.22 ms, p95 2.5–2.9 ms (3 runs) vs 22–31 ms before; trees are virtual geometry with LODs (`flora.rs:483-527`). `card_bde2a3b72437` acceptance (≤ 10 ms) met |
| G-8 (VG-8) | partly fixed | shadow-slot scratch 330 MB → 6.2 MB median steady state (`AUDIT_SLOTS`); residue in SD-5 |

## Findings

### SD-1. PCF compares one receiver depth against taps up to 3.3 texels away: lit planar receivers self-shadow, 11 % darker at every cascade start · high · class: constant receiver depth across a wide PCF kernel
Where: `crates/vela-lighting/src/shaders/forward_lit.glsl:478-543` (`sample_cascade_tent4`, 9-tap path taken for `pcf_radius_texels·max(source_radius,0.25) > 1.15`, i.e. default and garden).
Math/mechanism: light-space plane depth z(u) = −u·cot e on flat ground at sun elevation e. The normal offset moves the lookup by Δ = offset_len·cos e perpendicular to the ray, so the receiver sits 1.75·t + Δ·cot e above the stored plane at the lookup. A tap k texels toward the sun sees the plane k·t·cot e higher. It shadows the receiver when k > 1.75·tan e + Δ/t. Near the start of each cascade offset_len = 1.35·t (texel term dominates), so k > 1.6 texels. The R = 3 tent puts (3 − 1.6)²/18 = 11 % of its weight beyond that. Further into the cascade the distance term `normal_bias·cam_dist·inv_fx` grows, so the darkening fades, then returns at the next split. The result is a sawtooth along view depth, plus texel-periodic stripes.
PoC:
- `cargo run --release -j 6 --example audit_shadows -- bias`: exact 1-D port of `sample_cascade_tent4` (bilinear GreaterEqual taps, normal offset, bias).
- `AUDIT_NO_WALLS=1 [AUDIT_RPDB=1] cargo run --release -j 6 --example audit_shadows_gpu -- -0.05 0`: real `LightingPipeline`, 900 m flat static plane, garden sun (az −1.277, el 0.156) and garden CSM settings, 1280×720. Audit tap: `DebugView::CacheStatus` + LDR returns raw `csm.x`.
Result (GPU, no occluders in the scene, expected 1.0 everywhere):
```
HEAD : cascade 0 2.67 m vis 0.893 | 1 6.98 m 0.892 | 2 21.19 m 0.893 | 3 54.51 m 0.907 ; row means rise to 0.955/0.962 mid-cascade; pixel min 0.800
       ground pixels with vis < 0.98: 442 404 (all sunlit ground)
RPDB : 1.000 in every row of every cascade; pixels < 0.98: 0
```
![GPU flat ground](/api/reports/report_170d5cd03383/assets/gpu-flat-vis-1eea45d6.svg)
CPU port, same mechanism: flat ground min/mean 0.852/0.875 at each cascade start, 0.97–1.0 at the far ends.
Fix sketch (measured): receiver-plane depth bias. Each tap compares against the receiver plane extrapolated to that tap: `ref_tap = ref_z + dot(dz/duv, tap_uv − uv)`. The gradient comes from the normal in shadow NDC, `n_ndc = (r0·n/|r0|², r1·n/|r1|², r2·n/|r2|²)` with r_i the rows of `cascade_vp`, `dz/duv = (2, −2)·(−n_ndc.xy/n_ndc.z)`. Implemented as `audit_tent9_rpdb` on the branch.
- Real shadows unchanged: 4 walls in the scene, pixels with vis < 0.5 go 110 507 → 110 413 (−0.09 %); falsely darkened pixels (< 0.98) go 362 787 → 111 959.
- Wall contact light leak (CPU port, 4 m wall) drops 30 % with the shipped biases: c0 13 → 9 mm, c1 37 → 26, c2 95 → 66, c3 194 → 136 mm.
- Cost in garden (`AUDIT_RPDB=1`, 3 alternating runs): Lit 0.20 ms both ways, GPU p50 2.49–2.51 vs 2.50–2.51 ms, so below timer resolution.
- Caveat (measured): in the garden default view (backlit), 4.7 % of pixels change by ≥ 6/255, almost all in two-sided foliage (image below; net mean −0.03/255). Use the geometric normal and skip `FOLIAGE`/two-sided thin casters.
- Rejected variant: cutting `texel_normal_bias` to 0.5 and the depth bias to 0.5 on top of RPDB brings acne back in c0/c1 (0.889–0.906).
![garden diff](/api/reports/report_170d5cd03383/assets/garden-diff-cad047ee.png)
Siblings:
- 4-tap path (`tent4_*`, R = 2): same mechanism, (2 − 1.6)²/8 = 2 % by the same algebra (analytical, not run).
- Software `ShadowMap::visibility_oriented` (`software.rs:173-210`): 3×3 PCF with one reference, same class (by code, not measured).
- `volume_shadow.glsl:12-15`: single-tap lookup, class not applicable.

### SD-2. Penumbra width is a fixed number of cascade texels: it jumps ×2–3 at every split and ignores blocker distance and sun size · medium · class: penumbra set by texel size, not by geometry
Where: `forward_lit.glsl:509` (`spread = pcf_radius_texels·max(sun.w, 0.25)` only picks the 4- or 9-tap kernel), `crates/vela-lighting/src/lib.rs:191` and `src/lights.rs:19` (`source_radius` documented as "angular source radius" but used as a unitless switch), `examples/garden.rs:289` (fog `sun_angular_radius = 0.021` rad, unrelated to the shadow path).
Math/mechanism: the 10–90 % width of a step under a tent of half-width R is 2R(1 − √0.2) = 3.32 texels at R = 3. A disc sun of angular radius a at blocker distance d gives width 1.6·a·d in light space (chord CDF, solved numerically). The PCF width equals the physical one only at d = 3.32·t/(1.6·a).
PoC: `cargo run --release -j 6 --example audit_shadows -- penumbra` (garden cascade set).
Result:
```
c | texel mm | PCF 10-90% mm (jump) | d where a real sun (a = 4.65 mrad) matches | d for fog sun 0.021 rad
0 |   8.18   |  27.1               |  4.25 m | 0.94 m
1 |  24.72   |  82.0 (x3.02)       | 12.83 m | 2.84 m
2 |  61.97   | 205.5 (x2.51)       | 32.17 m | 7.12 m
3 | 126.72   | 420.3 (x2.05)       | 65.78 m | 14.57 m
```
At the garden sun (8.9°), a 10 m canopy is 10/sin e = 64.6 m from the ground along the ray, so its physical penumbra is 413 mm. c0 draws 27 mm (15× too sharp), c1 82 mm (5×). Contact shadows at trunk bases (d → 0) are too soft by the same table. `source_radius` values ≤ 0.82 select the R = 2 kernel; all other values give R = 3, so the parameter has two effective values.
Fix sketch: PCSS-style blocker search on the same footprint (4 `textureGather` over the 6×6 texels), with kernel radius R = clamp(d_blocker·tan a/t, 1, R_max). Use a physical angular radius (rad) in `SunLight`, shared with fog. Bound: +4 gathers next to 9 compare taps; the whole Lit pass is 0.20 ms at 720p, so the added cost is ≤ 0.20·4/9 = 0.09 ms.
Siblings: contact shadows (`contact_shadows.glsl`, ray length fixed in world units: `settings.contact.ray_length = 0.25`), not tied to sun size. Checked by code only.

### SD-3. The cache reuses the old light basis until the sun has turned 0.181°; at low sun that moves shadow tips by metres, then every layer pops at once · medium · class: tolerance in angle space instead of projected world error
Where: `crates/vela-lighting/src/cache.rs:36` (`sun_cos_epsilon: 0.999995`), `:191-203` (cached basis forced on all slices, including movable layers), `:218`.
Math/mechanism: the ground shadow tip of height h lies at h·cot e. Its error for Δe is h·Δe/sin² e, which is 41.7·h·Δe at e = 8.94°.
PoC: `cargo run --release -j 6 --example audit_shadows -- sun` raises the sun in 5·10⁻⁵ rad steps until `evaluate_view` stops hitting 4/4.
Result:
```
elevation  8.94: last 4/4 hit at +0.0031 rad; tip error 0.64 m (h = 5 m), 2.56 m (h = 20 m); c0 ground texel 62.2 mm
elevation 20.00: 0.13 m / 0.53 m
elevation 45.00: 0.03 m / 0.13 m
```
Then all 4 static layers rebuild in one frame: the uncached CSM frame costs 3.23 ms of shadow time (benchmarks/…ad9cba9 stage sweep) against 0.72 ms cached.
Fix sketch: invalidate on projected error, not on angle. Allowed Δe = k·t_c·sin² e / h_ref per cascade (k ≈ 0.5 texel, h_ref = scene caster height bound), and stagger rebuilds c0 → c3 over frames. Movable layers can always use the live sun.
Siblings: `max_cached_radius = 1.475·live + 0.25` (`cache.rs:211`) is the same kind of loose tolerance for radius; on the walk path it never triggers (SD-4 shows a constant 1.18). Volumetric shadow lookups use the same cached VP (consistent).

### SD-4. Cached pages are 18 % padded, and movable layers redrawn every frame inherit the padded, coarser grid · low · class: cache padding applied to per-frame layers
Where: `cache.rs:205-268` (`padding_scale 1.18`), `lighting_shadows.rs:123-160` (movable layer uses `set.slices[i]`, i.e. the cached slice).
PoC: `cargo run --release -j 6 --example audit_shadows -- cache`, 1800-frame walk with ±40° look-around.
Result: used/live texel size p10 = median = p90 = 1.18 in all 4 cascades (area ×1.39). Static rebuilds 16/13/11/13 of 1800 frames.
Fix sketch / improvement: give the movable array its own live-fit VP (one more `mat4` in the frame uniform, one more projection in `sample_cascade_tent4`). Bound: movable shadow texel density ×1.39 at the same raster cost. Alternatively, the same density with 1736² movable layers (−28 % texels).
Siblings: none; the static layer needs the padding.

### SD-5. Static rebuild slots are still sized for the full leaf set and are now created and released on every rebuild · low · class: worst-case reservation + per-event GPU allocation (prior G-8 residue)
Where: `src/lighting_shadows.rs:288-299` (`idle == 1 && scratch > 8 MB → shrink_to_idle`), `crates/vela-lighting/src/gpu_cull_buffers.rs:545` (`shrink_to_idle`), sizing from `max_dag_cut_tris` with `reserve_dag_leaves = true` (`examples/garden.rs:329`).
PoC: `AUDIT_SLOTS=1 target/release/examples/garden --headless --benchmark --single --frames 300 --no-hud --camera-move 2> slots.err`, then the parser from the README.
Result: median total slot scratch 71.9 MB, of which the main view is 65.4 MB (not in scope); shadow slots 6.5 MB. s0 changes size 33×, s1 20×, s2 1×: each rebuild grows them to 32.56 MB, and the next frame frees them. That is 54 events and 849.5 MB of buffers created in 329 frames. A/B `AUDIT_NO_SHRINK=1` (3 alternating runs): shadow mean 1.076/1.083/1.089 ms with the shrink vs 1.093/1.083/1.089 ms without, so no measurable GPU cost. The CPU cost of `create_buffer` could not be resolved under the host load.
Fix sketch: as VG-8, size from the GPU-reported counts and grow on overflow. Keep one pooled transient buffer for the four static slots (they rebuild ≤ 1 layer per frame here).
Siblings: movable slots m0–m3 0.02 MB, no change events; combined slots idle.

### SD-6. Shadow raster grid drifts sub-texel between frames far from the origin (f32 view-projection) · low · class: f32 light-space grid far from origin
Where: `csm.rs:228-279` (snap in f32 light space, `Affine3A::inverse` of an f32 eye far from 0).
PoC: `cargo run --release -j 6 --example audit_shadows -- stability`: 600 frames of walking. For 3 fixed world points per cascade, compare projected texel coordinates frame to frame; anything not an integer shift is drift.
Result: near origin ≤ 0.001 texel (live) / 0.0005 (cached). At 1 km: 0.031 / 0.016. At 8 km: 0.19 / 0.016. Hardware raster snap is 1/256 = 0.0039, so above ~250 m edge texels flip (shimmer).
Fix sketch: build the cascade VP relative to `scene.origin`/camera cell (camera-relative light space), or document that `Scene::rebase_origin` (opt-in, `large_world.rs`) is required for shadows beyond ~250 m.
Siblings: main view uses `inv_clip_rel` (camera-relative) for reconstruction (`gpu_upload.rs:152`): cleared.

## SOTA directions with bounds (no PoC beyond the numbers cited)
- **Receiver-plane depth bias** (SD-1): measured above, cost below resolution.
- **PCSS-lite** (SD-2): ≤ +0.09 ms at 720p, physical penumbra 5–15× wider in c0/c1 for garden canopy.
- **Virtual / page shadow maps**: every layer covers its view slice with 41.8 % of its area (`cascades` probe: footprint/box 0.417–0.418), and texel/pixel at cascade starts is 2.91/3.26/2.70/2.20. A page-based map at 1 texel/pixel would sharpen 2.2–3.3× linearly. The existing page cache already rebuilds only 0.6–0.9 % of frames.
- **Depth clamp (pancaking, `unclipped_depth`)**: drops the need for `caster_back_distance`. Garden's 112 m covers casters up to 17.6 m at 8.94°; the tallest tree kind is 18 m (`flora.rs:265`).

## Checked, no issue
- **63eee4e parallel cascade classification**: `audit_shadows classify` (6000 movables, 4 cascades, 200 animated frames). Parallel vs forced-inline (`IS_POOL_WORKER`) lists 0/200 mismatches; second parallel call identical; fast path = full path 10/10; hidden movables in lists 0 (NaN centres culled). Extract 262–388 µs parallel vs 428–432 µs inline (2 runs).
- **63eee4e per-helper condvar wakeups** (`workers.rs`): generation read under the state mutex, unselected helpers stay asleep, caller runs `active_helpers+1..workers`. `tests/contracts.rs::changing_worker_counts_run_each_partition_once` passed 6/6 runs.
- **Tent normalisation and continuity** (L-2 algebra above); `tests/lighting.rs` 9/9 pass on the branch.
- **Texel snapping** near origin: ≤ 0.001 texel/frame drift (SD-6 probe).
- **Split distribution**: worst texel/pixel over [2.58, 108] m is 3.26 (shipped 2.25/0.26) vs 3.18 for the best of a 61×7 grid (2.00/0.05). 2.5 %, not worth a change.
- **Depth range**: `far = 2r + back + near + step_z`, eye offset `+0.5·step_z` covers centre ± (r + 0.5·step_z) (prior L-11 fixed).
- **Receiver culling margin** (`receivers.rs:72-76`) covers the shader's normal offset + 5 texels (tap reach 3.34 texels + bilinear).
- **Shadow pass cost** at HEAD: standing 0.73–0.74 ms; traversal mean 1.07–1.22 ms, p95 2.50–2.88 ms; static rebuilds [16, 9, 10, 12] / 300; movable updates [300, 300, 161, 180] (3 runs).

## Rejected hypotheses
- Parallel classification is order-nondeterministic → 0/200 mismatches.
- The immediate release of static-slot scratch costs GPU time → 1.076–1.093 vs 1.083–1.093 ms.
- `caster_back_distance = 112` truncates garden tree shadows → covers h ≤ 17.6 m at 8.94°; at most the top 0.4 m of the 18 m kind, only at the sunward edge of c0.
- With RPDB the biases can drop to cut peter-panning further → acne returns in c0/c1 (0.889–0.906).
- An inline/parallel mismatch of 200/200 in the first probe run was a probe artefact: the second `extract` on one frame changes the reuse margin `guard` (`lighting_extract.rs:479`).

## Open
- No per-cascade GPU timers; only the total shadow pass is measured.
- In the garden default view, a diagonal cross-hatch pattern is visible in the sun-shaft region over the canopy (`garden_base.png`). Not analysed (volumetrics/LOD owners).
