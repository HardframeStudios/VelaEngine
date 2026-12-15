---
id: report_bf96f431d436
title: "Vela audit volumetric fog @25465df: 13 findings"
project: velaengine
report_type: audit
status: active
tags: [audit, poc, volumetric-fog, participating-media, froxel, god-rays]
card_id: card_ece26da2ec7c
card_links: [{card_id: card_ece26da2ec7c, kind: evidence_for}]
commit_sha: 25465df
created_at: "2026-12-15T20:41:51.520Z"
updated_at: "2026-12-15T20:41:51.520Z"
content_hash: "sha256:12fbef15d79e0a5d5862c76337471596902bc3c700b2d2bb9bb2e6cfc1bceb77"
---

# Vela audit — volumetric fog / participating media @25465df

Branch `agent/audit-fog` @ `159dfdb` (PoC only, master untouched). Hardware: RTX 4060 Ti (shared, Vulkan), 32-core x86_64 AVX2+FMA.
"Correct" is derived from the RTE: L = ∫ T(0,t) σs(t) J(t) dt, T = exp(−∫σt), J_sun = T_sun(x)·V(x)·p(μ)·E, per-step (1−e^{−σtΔ})/σt, ∫p dω = 1.

**PoC commands** (all from the worktree root):
- CPU (f64 reference vs engine code and shader transcriptions): `cd audit/fog && CARGO_TARGET_DIR=../../target cargo run --release -j 6 -- all`. Full output: `audit/fog/cpu_all.txt`. Probe names: `leak suntrans msnorm handoff lfv halfslice convergence temporal dynres godrays nan`.
- GPU: `cargo build --release -j 6 --example audit_fog_gpu`, then `xvfb-run -a env -u WAYLAND_DISPLAY target/release/examples/audit_fog_gpu render <preset_idx> <debug 0|10|11> 32 1280 720 out.ppm` and `... resize 5 1280 720 1280 480 16 shrunk.ppm fresh.ppm`. The preset index is 0-based: 4 = "5: Froxel", 5 = "6: All".
- Shader before/after: `git apply audit/fog/patches/vfN_*.diff`, rebuild, render, compare with `python3 -I audit/fog/ppmdiff.py a.ppm b.ppm 6`, `regions.py` or `shaftstat.py`.

| ID | sev | class | where | measured impact |
|---|---|---|---|---|
| VF-1 | high | shadow leak through opaque occluder | `froxel_scatter.glsl:210-214` | shadowed froxel keeps 0.88–0.96 of the lit sun term (expected 0) |
| VF-2 | high | missing sun-path transmittance (energy gain) | `froxel_scatter.glsl:220`, `forward_lit.glsl:337`, `god_rays.glsl:162`, `simd_fog_cull.rs:686-710` | sun in-scatter 2.3–4.5× too bright at y ≤ 2 m; eye ray 8° down: 2.5–4.3× |
| VF-3 | high | axial vs radial hand-off overlap | `forward_lit.glsl:302` vs `:383` | overlap τ up to 1.85; T ×0.158–0.365 at corners (preset 5), ×0.898 in 2 km haze |
| VF-4 | high | LFV analytic τ ≠ the medium it voxelises | `fog_common.glsl:110,138-141`, `volumetric.rs:788,819-826`, `media.rs:337,433`, `simd_fog_cull.rs:34` | quadratic sphere radial+height: τ 28× too low; anisotropic scale: τ ×1.16–2.02 |
| VF-5 | low | voxelised LFV counted twice | `forward_lit.glsl:360` | 0.4 % of pixels, ΔT +14.5/255; per ray up to 2× τ |
| VF-6 | medium | integrated-froxel lookup half a slice deep | `forward_lit.glsl:270-275`, `simd_fog_cull.rs:837` | depth bias +0.18…2.3 m; in-scatter +5.8 % at 5 m (nz 64); fix → 0.04 %, nz 16 fixed beats nz 128 now |
| VF-7 | medium | temporal clamp from history, not current | `froxel_scatter.glsl:285-289` | light-off residual < 1 % after 44 frames; ghost 0.62 shaft-widths vs 0.11 |
| VF-8 | low | octave phase not renormalised | `froxel_scatter.glsl:212` | ∫p of octave 1: CS 0.50, JD-Mie 12 µm 0.90, 30 µm 0.88 |
| VF-9 | medium | lookups use allocated extent, not active grid | `forward_lit.glsl:271-272`, `froxel_scatter.glsl` history `uvw`, `gpu_volumetric.rs:420-424` | after 720→480 shrink: MAD 10.2/255 (max 48) vs fresh; control (grow) 0.012 |
| VF-10 | medium | god rays: second medium, extinction dropped | `forward_lit.glsl:376-379`, `god_rays.glsl:162` | preset 6: +47 % sun source over froxel range; preset 4: shadowed/lit ≥ 0.48 |
| VF-11 | medium | GPU vs software path divergence (card_ece26da2ec7c part 2) | `simd_fog_cull.rs:604-718`, `simd_volumetric.rs:334,368` | per-preset MAD 14.9–20.7/255; software white% 7–22 vs GPU 1.4–6 |
| VF-12 | low | f32::clamp with NaN bounds panics | `volumetric.rs:799,837` | zero-scale volume → panic (public API; only tests call it) |
| VF-13 | low | Wasm128 label without wasm SIMD (prior: card_ece26da2ec7c part 1) | `simd_fog.rs:44-47` | still present: 0 `arch::wasm32` uses in `simd_fog*` |

GPU cost, measured and repeated (2 runs × 120 frames, 30 warm-up, 1280×720; the GPU is shared): god rays 0.12–0.14 ms, froxel scatter+integrate 0.05 ms, all volumetrics ≤ 0.21 ms per frame. Cost is not the problem; correctness is.

---

### VF-1. Opaque shadows leak through the multi-scatter octaves: a fully shadowed froxel keeps ~90 % of the sun in-scatter · high · class: shadow leak through opaque occluder
Where: `crates/vela-lighting/src/shaders/froxel_scatter.glsl:210-214`.
Math/mechanism: `shadow_oct = mix(exp(-approx_tau*oct_atten), 1, vis)` with `approx_tau = 6·σt`. At V = 0 octave 0 gets exp(−6σt) ≈ 0.9 instead of 0. In Wrenninge (Oz, 2015), octave i sees (V·T_sun)^{a^i}, which is 0 for V = 0 at every octave.
PoC: `audit-fog leak` (transcription of lines 200-219 calling `PrecomputedPhase::evaluate_scalar`). GPU: `patches/vf1_octave_shadow.diff` (`shadow_oct = pow(vis, a^i)·…`; lit froxels unchanged), preset idx 4.
Result: shadowed/lit 0.898 (y 0.5 m, μ −0.5) … 0.956 (y 10 m, μ 0) for preset 5 (σt 0.013–0.026). GPU before → after: lit frame MAD 5.76/255 (max 27); rows 30–95 % mean in-scatter (debug 11) 0.613 → 0.557 (−9 %), mean |∂x| +6 %. Shafts are still faint after this fix alone: VF-2 and VF-10 and the unshadowed far field also hold the contrast down.
![VF-1 in-scatter before / after](/api/reports/report_bf96f431d436/assets/vf1-inscatter-before-after-fce86301.png)
Fix sketch: `float shadow_oct = pow(max(vis,0.0), oct_atten) * pow(T_sun, oct_atten);` with T_sun from VF-2.
Siblings: `god_rays.glsl:161-170` (vis multiplies the step: correct), `forward_lit` analytic height fog (no shadow at all: VF-10), software froxel grid (no shadow at all: VF-11) → the class is confirmed only in froxel_scatter.

### VF-2. No medium transmittance toward the sun: low fog is lit as if the air above it were empty · high · class: missing sun-path transmittance (energy gain)
Where: `froxel_scatter.glsl:220` (sun_lit), `forward_lit.glsl:334-337` (sun_add), `god_rays.glsl:162`, `simd_fog_cull.rs:686-710`, `simd_fog/media.rs` (height fog sun term).
Math: J_sun(x) = E·p(μ)·V(x)·T_sun(x), with T_sun = exp(−∫₀^∞ σ(x + s ω_sun) ds) = exp(−Σ_i σ_i(y)/(f_i μ_s)) for exponential layers. The engine uses T_sun ≡ 1. The only stand-in, exp(−6σ), is applied in shadow only (VF-1).
PoC: `audit-fog suntrans` (f64 single scatter, scene sun μ_s 0.339).
Result: engine/RTE sun in-scatter on a horizontal 60 m ray: preset 2: 4.49× (y 0.5) … 1.77× (y 20); preset 5: 3.92× … 1.75×; preset 6: 3.32× … 1.64×; preset 4: 2.34× … 1.41×. Eye ray at 5.2 m, 8° down, 100 m: 4.33 / 3.96 / 3.45 / 2.53×. The vertical gradient is also wrong by 2.2×, so retuning intensity cannot fix it.
Fix sketch: the shader already computes σ_i(y) per layer: `tau_sun = d0/(f0*mu_s) + d1/(f1*mu_s)` (guard f = 0 or μ_s ≤ 0), `T_sun = exp(-tau_sun)`, one exp per froxel. Use it in sun_lit, in the octaves (VF-1) and per god-ray step. Bounded gain: removes the 1.4–4.5× error at ~0 extra cost.
Siblings: froxel, analytic height fog, god rays, software grid, software height fog, LFV analytic `lit` (`forward_lit.glsl:368`) → all confirmed (none applies T_sun).

### VF-3. Froxels cover axial depth [0, D], the analytic far field starts at radial distance D: the segment [D, D/cosθ] is counted twice · high · class: axial vs radial hand-off overlap
Where: `forward_lit.glsl:302` (`exclude_d = froxel max_distance`, radial) vs `:383` (`sample_froxel_volume(uv, min(view_depth, D))`, axial). Same in software: `simd_volumetric.rs:165-177` vs `:353-357`.
Math: froxel τ = τ(0, kD) with k = 1/cosθ; analytic τ = τ(D, L); excess = τ(D, kD) > 0 for k > 1. In-scatter over the overlap is double-counted as well.
PoC: `audit-fog handoff`. GPU: `patches/vf3_handoff_radial.diff` (`exclude_d = D·ray_dist/view_depth`).
Result: 55° vfov, 16:9: k = 1.3625 at the edge, 1.4586 at the corner. Preset 5, horizontal: overlap τ 0.797 / 1.008 → T ×0.451 / ×0.365. 3° down: corner τ +1.85 → ×0.158. 2 km haze (σ 0.00196): corner ×0.898, edge ×0.918 (a vignette on distant terrain). GPU debug-10 transmittance with the patch: top corners 179.7 → 185.3 (8-bit); this scene's far field is nearly opaque, so the lit-frame MAD is 0.034.
Fix sketch: patch above (one line), mirrored in `SimdHeightFogCtx` (per-ray `exclude = D·k`).
Siblings: LFV skip test `forward_lit.glsl:360` compares radial `ray_dist` with axial D (same class, confirmed: VF-5); god-ray `limit_z` conversion `forward_lit.glsl:232` (correct, converts radial to axial).

### VF-4. Local fog volume closed form does not integrate the density it voxelises · high · class: analytic τ ≠ point-density medium
Where: `fog_common.glsl:110, 138-143`; `volumetric.rs:788, 819-827`; `simd_fog/media.rs:337, 433`; `simd_fog_cull.rs:34` (`uniform_scale = max(sx,sy,sz)`).
Mechanism: (a) The radial and height parts are combined as T = 1−(1−Tr)(1−Th), a coverage union, in **unit space** before `× unit_scale`. Co-located media add: τ = τr + τh (the froxel path `eval_lfv_point_density` does add). (b) World length per unit-space length along d is 1/|M⁻¹d|, but the engine multiplies by max scale, so non-uniformly scaled volumes are too dense on the short axes.
PoC: `audit-fog lfv` (engine `eval_local_fog_optical_depth_scalar` vs 65 536-step f64 Riemann of the shader's point density). Scene volumes `scene.rs:305-324`.
Result: SphereQuadratic radial 0.11 + height 0.04, uniform scale 6.5: τ 0.0387 vs 1.0953 (T 2.88× too high); radial 0.3 + height 0.2: 0.443 vs 3.857 (T 30×). Each part alone matches exactly (0.7127/0.7127, 0.3826/0.3826). Scene ellipsoid (6.5, 4, 6.5): Gaussian vertical ×1.556, box vertical ×2.023, diagonal ×1.156–1.356 (ratio = max_scale·|M⁻¹d| to 3 digits). The existing test `closed_form_local_fog_volumes_match_riemann_raymarch` only covers uniform scale 4 and radial-only.
Fix sketch: `tau_unit = tau_r + tau_h`; replace `unit_scale` with `1.0/d_len` (already computed) in GLSL, scalar and SIMD.
Siblings: GLSL, scalar, SIMD → all three confirmed. Froxel point density → correct.

### VF-5. A voxelised LFV is composited twice when the pixel's ray ends beyond the froxel range · low · class: double count at hand-off
Where: `forward_lit.glsl:360` skips the analytic LFV only if `ray_dist ≤ D`; for sky or far pixels it runs over [0, ray_dist] while the froxel column already contains the voxelised density.
PoC: `audit-fog lfv` (last block) and `patches/vf5_lfv_once.diff`.
Result: per ray through the volume centre, analytic + froxel τ: Gaussian 1.155 vs 0.576 (T ×0.56); box 0.864 vs 0.357 (×0.60). GPU, preset idx 4: 3 720 px (0.4 %) change, mean debug-10 T +14.5/255; lit MAD 0.001.
Fix sketch: drop the `ray_dist ≤ D` test, or clip the analytic interval to [kD, ray_dist].
Siblings: software path (no LFV voxelisation, so no double count; it diverges instead: VF-11).

### VF-6. The integrated froxel volume is read half a slice too deep · medium · class: texel-centre convention
Where: integrate writes texel z = ∫ up to edge(z+1) (`froxel_integrate.glsl:76`). Lookup texel coordinate = slice(d) − 0.5 (`forward_lit.glsl:271` with a linear sampler, `simd_fog_cull.rs:837`), which returns ∫ up to slice(d) + 0.5. For slice < 0.5 it clamps to the full first slice.
PoC: `audit-fog halfslice` and `audit-fog convergence` (engine `SoftwareFroxelGrid`, same mapping as the GPU) and `patches/vf6_froxel_lookup.diff`.
Result: homogeneous σ 0.02: effective depth excess +0.25 m at 0.1 m, +0.40 m at 10 m, +1.49 m at 60 m, +2.33 m at 100 m. Fixed lookup (coordinate slice − 1, blend from (0, T = 1) below edge 1): ≤ 0.009 m except −0.027 m at 119 m. Convergence vs f64 RTE (preset 5 fog, column looking down):

| nz | S | relL@5 m engine | fixed | relL@20 m engine | fixed | dT@20 m engine | fixed |
|---|---|---|---|---|---|---|---|
| 16 | 16 | +55.2 % | +0.08 % | +14.5 % | −0.05 % | −0.0546 | +0.0002 |
| 32 | 16 | +19.9 % | +0.16 % | +6.3 % | +0.03 % | −0.0237 | −0.0001 |
| 64 (default) | 16 | +5.75 % | +0.04 % | +2.97 % | +0.01 % | −0.0112 | −0.00002 |
| 128 | 16 | +2.41 % | +0.02 % | +2.18 % | +0.01 % | −0.0082 | −0.00002 |

With the fix, 16 slices are more accurate than 128 slices are now, for smooth media. Slices still matter for shadow and LFV detail. GPU patch: debug-10 centre 79.9 → 81.9, mid-left 149.5 → 152.5; lit MAD 0.56.
Fix sketch: `w = (slice − 0.5)·inv_nz; result = mix(vec4(0,0,0,1), tex, clamp(slice,0,1))` (patch above); software `fz = slice − 1` with a virtual texel −1 = (0, 1).
Siblings: GPU lookup and software `sample_trilinear` → both confirmed. History reprojection `froxel_scatter.glsl` uses the slice centre z + 0.5 → correct.

### VF-7. The temporal clamp box is 5/6 history: ghosts and lag are hardly rejected · medium · class: temporal rejection from the wrong neighbourhood
Where: `froxel_scatter.glsl:285-289`: m1/σ come from curr + 5 history taps; history is clamped to m1 ± 1.35σ; w = 0.9 (`FroxelFogConfig::history_weight`, clamped ≤ 0.96).
PoC: `audit-fog temporal` (transcription).
Result: uniform 1 → 0 step (light off): h stays inside the box (bounds [0.33h, 1.34h]), so h_n = 0.9ⁿ: < 5 % after 29 frames, < 1 % after 44 frames (0.73 s at 60 Hz). A current-frame box removes it in 1 frame. Shaft 8 froxels wide moving 1 froxel/frame: ghost behind the shaft 0.62 shaft-widths (current-box clamp 0.11), shaft energy missing 0.64.
Fix sketch: a separate resolve pass that clamps history to the min/max of the current 3×3×3 scatter neighbourhood (one more read pass over 230 k froxels; not measured).
Siblings: `hist_valid` is never reset on camera cut or settings change (`gpu_volumetric.rs:881`), same lag; god rays have no history → n/a.

### VF-8. Multi-scatter octaves scale g but keep the normalisation of octave 0 · low · class: phase normalisation
Where: `froxel_scatter.glsl:212` (`pa.yz *= oct_ecc`, `phase_b` kept): Cornette–Shanks `norm` and Draine `norm_draine` depend on g.
PoC: `audit-fog msnorm` (f64, μ = ±(1 − s⁴) mapped quadrature).
Result: ∫p dω for octaves 0/1/2/3 (c = 0.65): CS g 0.75: 1.0000 / 0.5011 / 0.3986 / 0.3642; JD-Mie 2 µm 1/0.954/0.935/0.927; 12 µm (default) 1/0.898/0.855/0.837; 30 µm 1/0.883/0.833/0.812. Isotropic, Rayleigh, Schlick, HG and dual-lobe: 1.0000 at every octave.
Fix sketch: recompute `norm` per octave (CS: 3(1−g²)/(8π(2+g²)); Draine: 1/(1+α(1+2g²)/3)).
Siblings: `PrecomputedPhase` octave 0 for all 9 models = 1.0000 (sol_142c427dc687 holds: its mapped quadrature is in the test, which passes).

### VF-9. After the window or z-slice count shrinks, every froxel lookup uses the allocated texture extent · medium · class: active vs allocated extent
Where: `gpu_volumetric.rs:420-424` (textures only grow); `forward_lit.glsl:272` scales u by `view_x/alloc_x` but **v by 1.0**; `:271` w = slice·(1/nz_active) over an alloc-z texture; `froxel_scatter.glsl` history `uvw` in [0,1] of the allocated texture on all 3 axes.
PoC: `audit-fog dynres` (engine `GpuFogUniform::build`), GPU `audit_fog_gpu resize 5 1280 720 1280 480 16 …`.
Result: 80×45 alloc, 80×30 active: v = 0.5 reads row 22.0 (correct 14.5); v ≥ 0.66 all read row 29. z_slices 64 → 32: depth 40 m reads slice 31.5 (correct 15.5). GPU: shrunk vs fresh MAD 10.16/255 (max 48; row bands 3.7 / 6.7 / 11.3 / 19.2 / 15.8 / 4.2); control grow 480→720 vs fresh 0.012; determinism repeat 0.000.
![VF-9 shrunk (left) vs fresh (right)](/api/reports/report_bf96f431d436/assets/vf9-resize-6d91c0ec.png)
Fix sketch: pass `(active/alloc)` for x, y, z and scale `uv` and `w` (render) and `uvw` (history) by it; or reallocate on any dimension change.
Siblings: god-ray texture (`ensure_resources` reallocates on any change → correct), vol_pyramid (reallocated on extent change → correct).

### VF-10. God rays add a second, extinction-free medium on top of height or froxel fog · medium · class: double-counted sun in-scatter / energy gain
Where: `forward_lit.glsl:376-379` (`acc_inscatter += gr.rgb`; `gr.a` = god-ray transmittance unused), `god_rays.glsl:162` (homogeneous `ext`, independent of the fog layers); the height-fog `sun_add` (`:337`) is unshadowed over the whole ray.
PoC: `audit-fog godrays`; GPU debug-11 preset idx 5 with stage masks (`render 5 11 … 512` / `1024`).
Result: preset 6: per metre at y 5.2, froxel sun source σs·1.35 = 0.0217 + god rays ext·0.85 = 0.0102, so +47 % over [0, 120 m]. Preset 4: unshadowed height-fog sun 0.653 + shadowed god rays 0.710 (×R·p over 60 m), so a fully shadowed pixel keeps ≥ 0.48 of the lit value. Garden (key 7): 0.008 vs 0.532 → 0.02 (negligible there). The god-ray medium's T over 60 m (0.43–0.49) is never applied to the background. GPU preset 6 in-scatter, mean linear lum 0.616 with vs 0.602 without god rays (tonemapped).
Fix sketch: march god rays through the same σ(y) and composite them as a medium (multiply the background by `gr.a`), skip [0, D] when froxels are on, and shadow-gate the analytic `sun_add` (or drop it when god rays are on).
Siblings: froxel local lights + god-ray local shafts (`god_rays.glsl:184-231`) are also additive over the same range (same class, not measured).

### VF-11. GPU and software paths are different models (card_ece26da2ec7c part 2) · medium · class: parity
Where: software froxel grid `simd_fog_cull.rs:604-718`: no shadows, no octaves, ambient = `inscatter_color` (GPU: mix(ground, sky) + 0.5·inscatter), no LFV voxelisation, no local lights. Composite adds HDR fog to 8-bit sRGB-decoded pixels with no tonemap (`simd_volumetric.rs:368-371`; GPU: HDR then tonemap). God-ray steps clamped to 24 (`:334`; GPU 64).
PoC: `volumetrics --headless --preset p` vs `--headless --software --preset p` (16 / 4 frames), `ppmdiff.py`, `ppmstat.py`.
Result (1280×720): MAD GPU vs software per preset 1–6: 14.9, 14.9, 19.7, 17.2, 20.7, 20.3 (/255); mean linear lum GPU 0.626/0.626/0.492/0.607/0.693/0.688 vs software 0.622/0.603/0.445/0.590/0.595/0.604; saturated-white % GPU 4.7/3.2/1.4/4.6/5.8/6.0 vs software 21.9/17.1/7.3/20.0/16.4/19.0. Not isolated: the base raster (software vs GPU lit) also differs; no fog-off software baseline was run.
![preset 6 GPU (left) vs software (right)](/api/reports/report_bf96f431d436/assets/parity-p6-f21d9b05.png)
Fix sketch: share one source-term function (shadowed sun + T_sun + same ambient) between `SoftwareFroxelGrid` and the shader, and composite the software path in linear HDR before its tonemap.

### VF-12. `eval_local_fog_optical_depth_scalar` panics on a zero-scale volume · low · class: f32::clamp with NaN bounds
Where: `volumetric.rs:799-800, 837-838`: `d_len` NaN passes the `<= 1e-7` guard, `t_start_u` = NaN, and `clamp(NaN, NaN)` panics.
PoC: `audit-fog nan`: 1 panic in 107 evaluations (SphereQuadratic, scale 0). The SIMD kernel (`media.rs`, used by the software renderer) returns finite values for the same inputs. NaN `g` / droplet inputs give NaN phase (garbage in, not counted as a finding).
Fix sketch: `if !(d_len > 1e-7) { return 0.0 }`.
Siblings: `media.rs:359-360, 401-402` (same clamp form, not triggered here); GPU GLSL clamp does not trap → cleared.

### VF-13. `VolumetricSimdIsa::Wasm128` labels a path that does not exist (prior: card_ece26da2ec7c part 1) · low · class: ISA dispatch label
Still present at 25465df: `simd_fog.rs:44-47` returns Wasm128 on wasm32+simd128, but every `fast_*_x4` / `phi1_neg_x4` has only aarch64/x86_64 branches. `grep arch::wasm32` over `crates/vela-lighting/src` finds 1 use, in `csm.rs:502`, none in `simd_fog*`. New evidence: none beyond the grep; the status is confirmed.

---

## Improvements toward SOTA (bounded)
- **Fix VF-6 first, then cut slices**: with the corrected lookup, nz 16–32 is ≤ 0.2 % from the f64 RTE for smooth height fog, while nz 64 now is +5.75 %. Memory 3 × 80×45×64×8 B = 5.5 MB → 2.8 MB at nz 32. GPU time gain is small in absolute terms (the froxel pass total is 0.05 ms). Keep 64 where shadow-shaft detail along depth matters.
- **Analytic T_sun** (VF-2): one exp per froxel or step; removes the 1.4–4.5× error. It is the prerequisite for correct Wrenninge octaves (VF-1).
- **One medium**: drive god rays, froxels and the far field from the same σ(y) and composite all three as media (T multiplies the background). This removes VF-3, VF-5 and VF-10 together.
- **Temporal resolve pass with a current-neighbourhood clamp** (VF-7): ghosting 0.62 → 0.11 shaft-widths in the transcription; cost unmeasured, estimated as one read pass over the froxel grid.

## Checked, no issue
- Per-slice integration (Hillaire): `froxel_integrate.glsl` and `integrate_scalar/simd` use S·(1−e^{−σΔ})/σ with Δ = dz/cosθ. Homogeneous σ 0.02: the fixed lookup matches exp(−σdk) to ≤ 0.009 m effective depth (`halfslice`).
- Phase normalisation, octave 0: 9 models → 1.0000 (`msnorm`); `tests/volumetrics.rs` 5/5 pass (`cargo test --release --test volumetrics`, 4.1 s), including the JD-Mie test with mapped quadrature.
- Analytic height fog τ (`forward_lit.glsl:309-322`): same closed form as `refmodel::tau`; the overlap rows with k = 1 give τ_engine = τ_ref to 4 decimals.
- LFV Gaussian erf and box slab τ at uniform scale: ratio 1.000 (`lfv`, horizontal rows).
- `phi1_neg_scalar` over u ∈ [−1e30, +∞]: finite (`nan`).
- GPU cost: god rays 0.12–0.14 ms, froxel 0.05 ms (scatter + integrate; spans are summed per slot in `gpu_timers.rs:114-128`), 2 runs.
- Resize growth path: grow 480→720 vs fresh MAD 0.012 (reallocation resets history).

## Rejected hypotheses
- "Froxel timing hides the scatter pass (timer slot overwritten)": `alloc_span` gives every pass its own span and `poll` sums per slot → 0.05 ms is scatter + integrate + pyramid.
- "Shadow-leak fix alone restores visible shafts": GPU mean |∂x| changes only +6 %; the remaining contrast loss comes from VF-2, VF-10 and the unshadowed far field.
- "GPU vs software brightness gap = the froxel shadow leak alone": preset 1 (height fog only, no froxels) already shows MAD 14.9.
- "Integration is energy-non-conserving vs step count": with the fixed lookup, the error at 5/20/60 m is ≤ 0.6 % for nz 16 and ≤ 0.02 % for nz 128. The engine error is entirely the lookup bias.
