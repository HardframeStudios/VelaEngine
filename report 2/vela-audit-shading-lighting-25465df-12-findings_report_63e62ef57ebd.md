---
id: report_63e62ef57ebd
title: "Vela audit shading/lighting @25465df: 12 findings"
project: velaengine
report_type: audit
status: active
tags: [audit, poc, shading, lighting, brdf, gtao, clustered-lights]
commit_sha: 25465df
created_at: "2026-12-15T20:40:26.708Z"
updated_at: "2026-12-15T20:40:49.985Z"
content_hash: "sha256:322aa8d7be038e0c1d49016030d24fb75c45e999e6adefb6088929a4830c03a9"
---

# Vela audit — shading / lighting @25465df

Scope (narrowed by the coordinator mid-audit): `forward_lit.glsl`, `common.glsl`, `surface_detail.glsl`, `tonemap.glsl`, `prepass.glsl`, GTAO (`gtao.rs`, `gtao.glsl`), contact shadows (`contact.rs`, `contact_shadows.glsl`), clustered lights (`cluster.rs`, `light_grid.glsl`, `src/lights.rs`, light extraction in `src/lighting_extract.rs`), frame plumbing (`gpu.rs`, `gpu_passes.rs`, `gpu_targets.rs`, `gpu_timers.rs`, `gpu_upload.rs`, `gpu_vis.rs`). CSM / cache / PCF → shadow agent; fog files → fog agent. `cluster_cull.glsl` / `cluster_compact.glsl` are virtual-geometry triangle/cluster culling, not light clusters → left to the VG agent.

PoC branch `agent/audit-lighting` @ `1945bf6`. GPU: RTX 4060 Ti (Vulkan), shared with other jobs; garden benchmark run twice (1024 and 4096 lights), all non-grid stage timings matched to 0.01 ms between runs.

| ID | severity | class | where | measured impact |
|---|---|---|---|---|
| S-1 | medium | numeric guard clamps physical peak | `common.glsl:136`, `software.rs:40` | white metal E_spec 0.4065 @rough 0.08, 0.807 @0.10 (expected ≈1.0) |
| S-2 | medium | normal orientation (prior X-1) | `forward_lit.glsl:654-658, 899` | 7.8 % of a 6-seg sphere re-flipped, mean ΔN·L 0.73 |
| S-3 | medium | energy conservation (diffuse/spec coupling) | `common.glsl:144`, `forward_lit.glsl:750` | furnace albedo up to 1.585 (direct), 1.668 (ambient) |
| S-4 | medium | light attenuation semantics | `src/lighting_extract.rs:848-874`, `cluster.rs:217-224`, `forward_lit.glsl:709-716`, `src/lights.rs:83,129` | decay 2.001 vs 2.0: 12.6× at 4 m; decay 3: 40× at 4 m; decay 2: 5× dark at 0.5 m |
| S-5 | medium | quadratic GPU culling (cells × lights) | `light_grid.glsl:142-170`, `gpu_passes.rs:615-636` | 0.12 ms (278 vis. lights) → 0.41 ms (≈1100) @720p; shading +0.01–0.02 ms |
| S-6 | low | environment approximation | `forward_lit.glsl:745-746` | floor at n·v=0.1: sky weight 0.55 vs exact 1.000 |
| S-7 | low | split-sum fit error | `common.glsl:97-103` | 0.28×–1.47× of the engine BRDF's own spec albedo |
| S-8 | low | energy loss (no multiscatter) | `common.glsl:145`, `forward_lit.glsl:751` | white metal rough 1.0: E 0.307 (69 % lost) |
| S-9 | low | dead GPU allocation | `gpu_targets.rs:132-140` | 3.69 MB @720p, 33.2 MB @4K never bound |
| S-10 | low | redundant per-frame hash | `gpu_upload.rs:264-279`, `cluster.rs:99` | 6.07 µs/frame @1024 lights, never hits with a moving camera |
| S-11 | low | radiometric consistency | `forward_lit.glsl:621-643` | sun disk 13.35·E vs E/(πθ²)=722·E (garden θ=0.021) |
| S-12 | low | z-slice anchoring (prior L-12 residual) | `cluster.rs:177-184` | N=64,S=0.5: 52 of 64 slices lie in front of the near plane |

---

## Findings

### S-1. GGX NDF guard `max(π·denom², 1e-7)` clips the lobe for roughness < 0.1155: up to 59 % of specular energy lost · medium · class: numeric guard clamps physical peak
Where: `crates/vela-lighting/src/shaders/common.glsl:134-136` (all sun and local-light specular in forward and vis-resolve), CPU mirror `crates/vela-lighting/src/software.rs:38-40`.

Math: `denom = nh²(a²−1)+1 ≥ a²` (a² = rough⁴ > 0), so the division never needs a guard. At nh = 1, π·denom² = π·a⁴ < 1e-7 ⇔ a² < 1.78e-4 ⇔ rough < 0.1155. The engine clamps rough to [0.08, 1] (`src/view.rs:225`), so the whole band [0.08, 0.1155) is affected. At rough 0.08 the peak D is a²/1e-7 = 409.6 instead of 1/(π a²) = 7771 (19× lower), giving a flat-topped, dimmer highlight.

PoC: `cargo test --release -j 6 --test audit_brdf_energy -- --nocapture` (`tests/audit_brdf_energy.rs`: stratified GGX importance sampling, 1024², over the engine's own `eval_brdf_split`); `python3 audit/shading/brdf_energy_mc.py` (the GLSL formulas, 4·10⁶ samples).

Result (white metal f0 = 1, n·v = 1, directional albedo):
```
rough 0.0800: 0.4065   rough 0.1000: 0.8070   rough 0.1100: 0.9682
rough 0.1155: 1.0003   rough 0.1200: 1.0003   rough 0.2000: 0.9980
```
Path inconsistency at rough 0.08, f0 0.04, n·v 1: direct spec albedo 0.0163, ambient `env_brdf_approx` 0.0432 (2.66×).

Fix sketch: `float d = a2 / (3.14159265 * denom * denom);` (or epsilon 1e-20; π·a²_min² = 5.3e-9 in f32 is normal). Same in `software.rs:40`.

Siblings: `src/shaders/scene.glsl:134`, `src/software.rs:268`, `crates/vela-shader/src/material.rs:336`, `examples/shader_lab/materials.rs:215`, `examples/garden_sim/shader_bench.rs:77` → no clamp, cleared (roughness ≥ 0.08 is guaranteed by `view.rs:225`). Shipped examples use roughness ≥ 0.22 → no current example shows it; any user material with roughness < 0.1155 does.

### S-2. Prior X-1 still present in the default HDR path: the vis-buffer resolve flips the already-oriented normal a second time · medium · class: normal orientation (prior: X-1)
Where: `forward_lit.glsl:899` calls `shade(Surface(object_p, world_p, n, n, …))` (ng = n); `shade()` at `forward_lit.glsl:654-658` then sets `ng = (n·v<0) ? −n : n` and `flip_n = dot(n, ng) < 0`, i.e. flips whenever n·v < 0. `prepass.glsl:125-130` already oriented `n` by the rasterised face; front-facing silhouette pixels legitimately keep n·v < 0 there, and the resolve inverts them. The comment at `forward_lit.glsl:892-893` ("without double-flipping") is false.

PoC: `python3 audit/shading/vis_resolve_flip.py` — ray-cast UV sphere r = 1, smooth normals, camera (0,0,4), 512², sun +X; prepass and `shade()` logic copied line by line.
```
seg  6: re-flipped 6268 px (7.81%) | sun-side rendered black 3134 | dark side lit 3134 | mean |ΔN·L| 0.732
seg  8: 3672 (4.11%)   seg 12: 300 (0.31%)   seg 24: 204 (0.20%)   seg 64: 12 (0.01%)
```
Same magnitude as prior X-1 (8.6 % at seg 6). Default garden/terrain/volumetrics run the HDR vis-resolve path, so the fix of X-1 in the forward/LDR path does not reach them.

Fix sketch: add `bool oriented` to `Surface` (or a separate `shade_oriented`) and skip lines 655-658 for the vis-resolve caller: `vec3 n = i.oriented ? normalize(i.n) : (flip_n ? -front : front);`.

Siblings: forward LDR fragment (`forward_lit.glsl:816,824`, true derivative ng) → cleared; `prepass.glsl:125-130` → cleared; core `src/shaders/scene.glsl:113-126`, `src/software.rs:107-114` → cleared.

### S-3. Diffuse is not reduced by specular reflectance: a white dielectric reflects up to 1.585× the incident energy (direct) and 1.668× (ambient) · medium · class: energy conservation
Where: direct `common.glsl:144` (`albedo·(1−F(v·h))·nl/π`), ambient `forward_lit.glsl:750` (`hemi·albedo·(1−f0)`), CPU mirror `software.rs:49`.

Math: for a passive surface the directional albedo ρ(ω_o) = ∫ f(ω_i, ω_o) cos θ_i dω_i ≤ 1. `(1 − F(v·h))` removes Fresnel only at the half vector, which for most diffuse directions is far from grazing, while the specular albedo at grazing view reaches 0.3–0.65.

PoC: `tests/audit_brdf_energy.rs::dielectric_furnace_total` (engine code), `audit/shading/brdf_energy_mc.py` (ambient path with `env_brdf_approx`).
```
white dielectric (f0 0.04)  diffuse + spec = total
rough 0.15 n.v 0.05: 0.9366 + 0.6484 = 1.5850     n.v 0.20: 1.2890
rough 0.30 n.v 0.05: 0.9366 + 0.3898 = 1.3264     n.v 0.20: 1.1983
rough 0.50 n.v 0.05: 0.9366 + 0.1951 = 1.1317
rough 0.90 n.v 0.05: 0.9366 + 0.0747 = 1.0113
ambient in shade(), rough 0.08 n.v 0.05: 0.9600 + 0.7077 = 1.6677; rough 0.30 n.v 0.05: 1.3380
```
Visible effect: ground and foliage seen at grazing angles (most of a terrain view; garden camera 1.7 m above ground gives n·v ≈ 0.085 at 20 m) are brightened.

Fix sketch (zero extra ALU: `env_brdf` is already evaluated in `shade()`): `vec3 E = f0*env_brdf.x + env_brdf.y;` then `direct_diff *= (1 − E)/(1 − f0)` with plain Lambert `albedo·nl/π`, and `indirect_diff = hemi·albedo·(1 − E)·diff_ao`. Total = albedo(1−E)+E ≤ 1 for albedo ≤ 1. Reciprocal variant: Kelemen–Szirmay-Kalos `(1−E(μ_o))(1−E(μ_i))/(1−E_avg)`.

Siblings: `src/shaders/scene.glsl`, `src/software.rs` (core) use the same `(1 − F)` diffuse → same class, not measured (out of scope); `examples/garden_sim/shader_bench.rs:77` same.

### S-4. `PointLight`/`SpotLight.decay` does not set a distance falloff: decay ≠ 2 removes the 1/dⁿ term, decay = 0 becomes inverse-square, decay = 2 is 1/(d²+1) · medium · class: light attenuation semantics
Where: `src/lighting_extract.rs:848-854, 865-874` (`decay ≠ 2` → `with_falloff_exponent(decay)`); attenuation `cluster.rs:217-224` = `forward_lit.glsl:709-716`: exponent > 0 → `(1 − d²/r²)^decay` (window only), exponent 0 → `win²/(d²+1)`. Docs `src/lights.rs:83,129` claim "2.0 = physically based inverse-square" and three.js semantics.

Physics: a point source of intensity I gives E = I·cosθ/d²; three.js `getDistanceAttenuation` = `1/max(d^decay, 0.01)·(1−(d/r)⁴)²`.

PoC: `cargo test --release -j 6 --test audit_light_falloff -- --nocapture` (conversion copied from `lighting_extract.rs:848-854`, attenuation through the public `evaluate_local_attenuation`), r = 10 m:
```
decay 0.000: d=2: 0.1994 vs 0.9968 (0.20x)   d=8: 0.0054 vs 0.3486 (0.02x)
decay 1.000: d=0.1: 0.9999 vs 10.0 (0.10x)   d=8: 0.3600 vs 0.0436 (8.26x)
decay 2.000: d=0.1: 0.9901 vs 100  (0.01x)   d=0.5: 0.8000 vs 3.9999 (0.20x)   d=1: 0.50x
decay 2.001: d=4: 0.7055 vs 0.0593 (11.9x)   d=8: 23.8x
decay 3.000: d=4: 0.5927 vs 0.0148 (40x)     d=8: 68.5x
decay 2.000 vs 2.001 at d=4: 0.0559 vs 0.7055 (discontinuity 12.6x)
```
Garden fireflies (`LocalLight::point(…, 1.25)`, `world.rs:580`) live entirely in the "+1" regime: d²+1 ∈ [1, 2.56] over the whole radius, i.e. nearly flat falloff instead of 1/d².

Fix sketch: `atten = win² / max(d^decay, r_src²)` with `win = saturate(1 − (d/r)⁴)` for all decays (r_src = emitter radius; for a Lambertian sphere E = I/d² is exact for d ≥ r_src). Keep the custom window exponent as a separate field.

Siblings: froxel fog / god-rays local-light terms (`god_rays.glsl:212`) use the same light records → fog agent; core `src/software.rs` point lights not present.

### S-5. Light grid tests every froxel cell against every visible light: O(cells × lights), 5–15 % of the GPU frame at 720p while shading needs ≤ 0.02 ms of it · medium · class: quadratic GPU culling
Where: `light_grid.glsl:142-170` (each 64-lane workgroup = one cell, loops over all `num_lights`), dispatch `gpu_passes.rs:615-636` (gx·gy·gz = 40·23·32 = 29 440 workgroups at 1280×720).

Mechanism: tests = cells × visible lights: 29 440 × 278 = 8.2 M (1024 scene lights) and 29 440 × ≈1 100 = 32 M (4096). Fireflies have r = 1.25 m, so almost every test is a miss.

PoC: `target/release/examples/garden --benchmark --frames 120 [--lights 4096] --json audit/shading/out/garden_*.json` (2 runs).
```
                      Grd     Lit    GPU p50
1-5 (no lights)        --    0.14    2.14 ms
1-6 1024 lights      0.12    0.15    2.26 ms
1-6 4096 lights      0.41    0.16    2.56 ms
```
Grid time ∝ tests (≈0.0125 ms per 1 M tests). Cell count ∝ pixels → ×9 at 3840×2160: ≈1.1 ms (1024) / ≈3.7 ms (4096) by the same linear model (not measured; the benchmark is fixed at 720p).

Fix sketch: two-level culling — one workgroup per tile column tests lights once against the column frustum and keeps ≤ 256 candidates in shared memory, then each of the 32 slices tests only the candidates (tests ≈ 920·L + 920·32·c, c ≈ candidates per column); or Drobot's z-bins + 2D tile bitmasks. Overflow beyond `cap` (`light_grid.glsl:140,164`) drops lights by atomic order, not by contribution — fold a priority into the same rewrite.

Siblings: froxel fog light injection → fog agent; `gpu_cull*` → VG agent.

### S-6. Ambient specular blends sky/ground by `R.y·0.5+0.5`: a floor at grazing view reflects 45 % ground although every reflected direction is above the horizon · low · class: environment approximation
Where: `forward_lit.glsl:745-746`.

Math: for an environment of radiance L_sky above and L_ground below the horizon, the specular radiance is L_ground + (L_sky − L_ground)·w, w = BRDF-weighted fraction of reflected directions with l.y > 0. For n = +Y every l with n·l > 0 has l.y > 0 ⇒ w = 1. The linear blend is the cosine-lobe (diffuse) weight, independent of roughness.

PoC: `python3 audit/shading/env_spec_horizon.py` (GGX importance sampling, same D/G/F).
```
floor n=+Y  n.v=0.1: code 0.550 | exact 1.000 for rough 0.08 / 0.3 / 0.6 / 1.0
wall  R.y=+0.174:    code 0.587 | exact 0.999 / 0.884 / 0.632 / 0.504
wall  R.y=-0.174:    code 0.413 | exact 0.001 / 0.116 / 0.370 / 0.494
```
Garden colours (`world.rs:122-123`, luminance sky 0.259, ground 0.0756): floor at n·v 0.1 gets 0.176 instead of 0.259 (−32 % ambient specular radiance).

Fix sketch: `w = saturate(0.5 + 0.5·R.y / max(rough, 0.05))`, then `w = n.y ≥ 0 ? mix(w, 1, n.y) : mix(w, 0, −n.y)`; validate against the PoC table.

Siblings: hemisphere diffuse `mix(ground, sky, n.y·0.5+0.5)` (`:744`) is exact for this environment ((1+n.y)/2 cosine-weighted sky fraction) → cleared.

### S-7. `env_brdf_approx` deviates 0.28×–1.47× from the directional albedo of the engine's own BRDF · low · class: split-sum fit error
Where: `common.glsl:97-103`, `software.rs:31-37`.

PoC: `audit/shading/brdf_energy_mc.py` (f0 = 0.04, MC ± < 2·10⁻⁴).
```
rough 1.00: n.v 1.0 approx 0.0181 vs 0.0123 (1.47x); n.v 0.2 0.46x; n.v 0.05 0.28x
rough 0.75: n.v 0.2 0.60x; n.v 0.05 0.39x
rough 0.50: n.v 0.2 1.21x; n.v 0.05 0.79x
rough 0.15: n.v 0.2 0.80x
```
Fix sketch: 32×32 RG16F DFG LUT (4 KiB) generated from `eval_pbr_split` itself, one L1-resident fetch.

Siblings: core `src/shaders/scene.glsl:144`, `src/software.rs:233` same fit → same class.

### S-8. Single-scatter GGX without multiscatter compensation: rough metals lose up to 69 % of energy · low · class: energy loss
Where: `common.glsl:145`, `forward_lit.glsl:751`.

PoC: `audit/shading/brdf_energy_mc.py`, white metal f0 = 1: E_ss = 0.9907 (rough 0.3), 0.9158 (0.5), 0.6269 (0.75), 0.3069 (1.0) at n·v = 1. Fix sketch: Turquin/Fdez-Agüera `spec *= 1 + f0·(1/E_ss − 1)` with E_ss = env_brdf.x + env_brdf.y (≈3 ALU, values already in registers). Recovers 1.009×–3.26×.

### S-9. Prepass normal target (Rgb10a2, full resolution) is allocated and never bound · low · class: dead GPU allocation
Where: `gpu_targets.rs:132-140` (`normal_texture`, `normal_view`). `grep normal_view|normal_texture|NORMAL_FORMAT` over `crates src examples tests`: no use outside `gpu_targets.rs` (normals live in the Rg32Uint vis buffer since L-14 was fixed).
Result: 4 B/px → 3.69 MB @1280×720, 8.29 MB @1080p, 33.2 MB @4K of VRAM. Fix: delete it. Siblings: `hdr_texture` is used only when edge AA is on (`gpu_vis.rs:188-201`) but allocated always → 7.4 MB @720p when AA is off (same class).

### S-10. Light buffer FNV digest runs every frame but cannot hit when the camera moves · low · class: redundant per-frame hash
Where: `gpu_upload.rs:264-279`; the hashed record contains the view-space position (`cluster.rs:99`), so any camera motion changes it; garden fireflies also move every frame.
PoC: `rustc -C opt-level=3 -C target-cpu=native audit/shading/light_digest_bench.rs -o target/light_digest_bench && target/light_digest_bench` (loop copied verbatim, 101 samples × 20):
```
lights   256: 1.47 us (p10 1.46, p90 1.52)
lights  1024: 6.07 us (p10 5.97, p90 6.28)
lights  4096: 25.47 us (p10 24.70, p90 27.86)
```
Fix sketch: drop `view_pos` from the record and compute it in `light_grid.glsl` (it already has `view_rot_*`; add the translation) — then static lights hit the digest and skip the 64 B/light upload when only the camera moves.

### S-11. Sun disk radiance is not tied to the irradiance it delivers · low · class: radiometric consistency
Where: `forward_lit.glsl:621-643`: disk centre = E·(12 + 1.35) with E = `frame.radiance` (used as irradiance in `eval_pbr_split`).
Math: a disk of angular radius θ and radiance L delivers E = π L θ² ⇒ L = E/(π θ²). Garden θ = 0.021 (`garden.rs:289`): L = 722·E, code 13.35·E (54× low); real sun θ = 0.00465: 14 700·E (1 100× low). Today the disk saturates after ACES, so it is invisible without bloom or sky reflections; it becomes wrong as soon as either exists. Fix: `sky += E·disk/(π θ²)`.

### S-12. Prior L-12 residual: Z slices are not anchored at the near plane · low · class: z-slice anchoring (prior: L-12)
Where: `cluster.rs:177-184`. PoC `tests/audit_light_falloff.rs::z_slices_prior_l12`:
```
N 64 S 0.5: params (1.511e21, 1, 0.8) finite true | slice(near 0.055 m) 52 | 1 m -> 56 | 10 m -> 58 | 100 m -> 61 | 799 m -> 63
N 32 S 4  : slice(near) 0 | 1 m -> 1 | 10 m -> 8 | 100 m -> 20 | 799 m -> 31
```
The inf is gone, but with S = 0.8, slices 0–51 (52 of 64) end in front of the near plane. Fix: map `log2(d/near)/log2(far/near)·N` (Olsson), or set B so that slice 1 starts at the near plane.

---

## Prior findings re-verified (report_dba3bcae0765)

| ID | status @25465df | proof |
|---|---|---|
| X-1 | **still present** in the HDR vis-resolve path (S-2); fixed in forward LDR, prepass, core | `audit/shading/vis_resolve_flip.py` |
| X-2 | fixed: `forward_lit.glsl:745-751` uses `env_brdf_approx(nv, rough)` and `reflect(−v, n)`; residuals S-6, S-7 | code + `brdf_energy_mc.py` |
| L-2 | moved to the shadow agent | — |
| L-8 | fixed | `cargo check --release --no-default-features --features lighting --test lighting` → Finished (`tests/lighting.rs:5-6` gates the software import) |
| L-10 | fixed: `common.glsl:110` `max(vec3(ao), …)` → albedo 0, ao 0.1 gives 0.100 | code |
| L-12 | fixed (finite params), residual S-12 | `z_slices_prior_l12` |
| L-13 | obsolete: HDR path resolves full-screen from the vis buffer; LDR forward clears its own depth (`gpu_passes.rs:736, 741`), no cross-program depth equality left | code |
| L-14 | fixed (oct normal in Rg32Uint vis buffer); the old normal target is still allocated (S-9) | code |
| L-15 | fixed in scope: `HdrConfig` removed; `composite_clean` now used by the cache (shadow agent) | grep |
| L-16 | `acos_fast` comment fixed (9.0e-3); GTAO upsample is now depth+normal bilateral (`gtao.glsl:179-239`); "inverse-square" now documented as damped in `cluster.rs:12` but still claimed in `src/lights.rs:83,129` (S-4); "64-byte aligned": element stride 64 B in the storage buffer → true, cleared | code |
| L-18 | translation fixed: all 42 entry points of the 13 WGSL modules in vela-lighting's build output translate to GLSL ES 3.10 with naga 30 (`cargo run --release --manifest-path audit/shading/naga_gl/Cargo.toml -- target/release/build/vela-lighting/*/out/*.wgsl` → 42 OK, 0 FAIL; `audit/shading/out/naga_gl.txt`). Not run on a GL device: examples use `Instance::default()` (Vulkan here) | `audit/shading/naga_gl` |
| L-1, L-3…L-6, L-11, L-17 | shadow agent | — |

---

## Improvements towards SOTA realism/efficiency

| # | change | cost | measured / bounded gain |
|---|---|---|---|
| I-1 | Energy-coupled diffuse `(1 − E)` + multiscatter `1 + f0(1/E − 1)` from the already computed `env_brdf` (S-3, S-8) | ≈4 FMA/pixel | furnace max 1.585 → ≤ 1.000; rough-metal energy ×1.009–×3.26 |
| I-2 | DFG LUT 32×32 RG16F built from `eval_pbr_split` instead of the Karis fit (S-7); remove D clamp (S-1) | 1 fetch, 4 KiB | spec-albedo error 0.28×–2.66× → LUT interpolation error (<1 % at 32²) |
| I-3 | Two-level light grid / z-bins (S-5) | rewrite of one 200-line shader | ≥ 0.10 ms @1024 and ≈0.36 ms @4096 lights at 720p (grid − ≈0.02 ms floor); ×9 at 4K by cell count |
| I-4 | Roughness- and normal-aware sky/ground split for ambient spec (S-6) | ≈3 ALU | removes up to 45 % ground leakage on horizontal glossy surfaces |
| I-5 | Edge-AA intermediate `Rgba16Float` → `Rgba8UnormSrgb` (it stores display-referred ACES output, `gpu_vis.rs:188-199`) | format change | 8 → 4 B/px: −3.7 MB write/frame @720p, −33 MB @4K; bounded by the AA pass (0.03 ms) + resolve write |
| I-6 | Delete the unused normal target; allocate `hdr_texture` only with edge AA (S-9) | none | −3.7 MB (+7.4 MB without AA) VRAM @720p, −33 MB (+66 MB) @4K |
| I-7 | Camera-independent light records (S-10) | +1 vec3 FMA per light-cell test | −6.07 µs CPU/frame @1024 lights; −64 KiB upload when only the camera moves |
| I-8 | Physically scaled light falloff `win²/max(d^decay, r_src²)` (S-4) | same ALU | correct 1/d² from 0.1 m to r (today 0.01×–0.5× below 1 m) |

---

## Checked, no issue
- **GGX D, height-correlated Smith, Schlick** formulas in `eval_pbr_split` match their definitions (apart from S-1); MC furnace for rough ≥ 0.1155 metal gives 0.998–1.000 at n·v = 1.
- **Hemisphere irradiance** `mix(ground, sky, n.y·0.5+0.5)` = exact cosine-weighted sky fraction (1+n_y)/2.
- **Object-space reconstruction in vis resolve** (`forward_lit.glsl:894-898`): rows a,b,c ⇒ M⁻¹ = [b×c, c×a, a×b]/det as columns; normal matrix cof(M)·sign(det) = |det|·M⁻ᵀ.
- **GTAO**: unoccluded slice integral = cos n + n·sin n = normaliser ⇒ visibility 1 analytically; plane emulation (`audit/shading/gtao_plane.py`, every ground pixel of the 640×360 half-res grid, garden camera height 1.7 m, pitch −12°) mean 0.9928, p10 0.983.
- **Temporal noise**: `temporal_jitter` defaults to false (`gpu.rs:702`), GTAO/contact dither is static without a history buffer.
- **Tonemap applied once**: edge-AA path tonemaps in the vis resolve and `tonemap.glsl:152-155` skips it; non-AA path writes the swapchain directly (`gpu_vis.rs:188-201`). All example targets are `*Srgb` → OETF once.
- **Contact shadows**: linear march in NDC is exact for a projected 3D segment (x/w, y/w, z/w affine along it); early-outs (`n·l ≤ 0.005`, subpixel weight) cannot darken lit pixels.
- **Per-frame wgpu objects**: lighting `create_bind_group` sites are in constructors (`gpu.rs:232, 296`) or explicit rebuilds; prior frame-path audit measured 0 per frame in steady state.
- **GPU timers**: multi-span slots are summed (`gpu_timers.rs` poll), so GTAO search + filter are both counted.
- **Light grid geometry**: sphere–AABB test conservative; slice bounds `depth_for_slice` match the shading-side slice index; default slices near→0, 1 m→1, 10 m→8, 100 m→20, 799 m→31.

## Rejected hypotheses
- *GTAO samples are not snapped to texel centres → flat ground self-occludes*: plane mean visibility 0.9928 unsnapped vs 0.9939 snapped (`gtao_plane.py`).
- *Double ACES in the edge-AA path*: the AA branch returns before `tonemap()` (`tonemap.glsl:152-155`).
- *Frame-varying dither (`frame & 7`) makes GTAO/contact shimmer*: phase is constant unless `temporal_jitter` is enabled.
- *GTAO still cannot be built for GL (L-18)*: naga emits GLSL ES 3.10 for `gtao_cs` and `gtao_filter_cs`.

## Commands
All on branch `agent/audit-lighting` @ `1945bf6`:
- `cargo test --release -j 6 --test audit_brdf_energy -- --nocapture`
- `cargo test --release -j 6 --test audit_light_falloff -- --nocapture`
- `python3 audit/shading/{brdf_energy.py,brdf_energy_mc.py,vis_resolve_flip.py,env_spec_horizon.py,gtao_plane.py}`
- `rustc -C opt-level=3 -C target-cpu=native audit/shading/light_digest_bench.rs -o target/light_digest_bench && target/light_digest_bench`
- `cargo run --release --manifest-path audit/shading/naga_gl/Cargo.toml -- target/release/build/vela-lighting/*/out/*.wgsl`
- `target/release/examples/garden --benchmark --frames 120 [--lights 4096] --json audit/shading/out/garden_*.json`
