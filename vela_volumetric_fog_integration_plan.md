# Vela Volumetric & Fog Integration Plan & Reference Study

Saved in `/tmp/vela_volumetric_fog_integration_plan.md` (with standalone reference & mathematical study also at `/tmp/volumetric_fog_study.md`).

---

## 1. Comparative Reference Engine Audit

### 1.1 Unreal Engine (`/Users/hicaru/projects/gamedev/UnrealEngine`)
- **Dual-Layer Exponential Height Fog** (`HeightFogCommon.ush`, `FogRendering.{cpp,h}`):
  - Two independent exponential height layers precomputed on CPU (`CollapsedFogParameter[i] = rho_i * 2^{clamp(-alpha_i * (z_obs - h_i), -125, +126)}`).
  - Horizontal-ray removable-singularity stability (`|F_i| <= 0.01` Taylor expansion).
  - **Seamless Handoff with Volumetric Fog**: Sets `ExcludeDistance = max(StartDistance, VolumetricFogMaxDistance / CosAngle)` and analytically shifts ray start to `ExclusionIntersectionZ` so froxels own `[0, D_froxel]` while analytic height fog extends `[D_froxel, inf)` with zero seam and zero double extinction.
- **Froxel Volumetric Fog** (`VolumetricFog.{cpp,usf}`, `FroxelGrid.ush`):
  - `16x16` px tiles × `64` exponential Z-slices (`Rgba16Float`), dynamic resolution decoupling (`ResourceGridSize` vs `ViewGridSize`, half-texel `UVMax` clamp).
  - Furthest-HZB conservative depth early-exit (`DepthPyramid`) skips occluded froxels.
  - Wall anti-leaking depth constraint (`ApplyFroxelGridDepthConstraintsToOffset`) pulls jittered Z-samples in front of nearby opaque surfaces.
  - Temporal reprojection + disocclusion fixup + `MakePositiveFinite` sanitization.
  - Frostbite energy-conserving integration (`FinalIntegrationCS`) into `IntegratedLightScattering` 3D LUT.
- **Zero-Raymarch Analytical Local Fog Volumes** (`LocalFogVolumeCommon.ush`, `LocalFogVolumeRendering.{cpp,h}`):
  - Compact GPU payload, 64-bit back-to-front CPU sort key `[Priority:16 | Distance:32 | Index:16]`.
  - Evaluates Inigo Quilez's quadratic unit-sphere radial integral `(3/4) * sigma_r * (1 - ||p_U||^2)` via exact cubic `I(t) = -(c*t + b*t^2 + t^3/3)` combined with closed-form axial exponential height in transmittance coverage space: `T_unit = 1 - (1 - T_r) * (1 - T_h)`.

### 1.2 Google Filament (`/Users/hicaru/projects/gamedev/filament`)
- **CPU-Precomputed Carsten Wenzel Analytic Height Fog** (`surface_fog.fs`, `ColorPassDescriptorSet.cpp`):
  - Precomputes `fogDensity = { sigma_0, -f*(y_cam - h), sigma_0*exp(-f*(y_cam - h)) }` once on CPU.
  - Reuses 1-meter optical path across both ambient height fog and directional sun inscattering via single-segment start-distance scaling.
  - Skybox infinite-distance `|position.w| >= 2^-63` guard and FP16/FP32 overflow isolation.
- **SIMD / Vectorized CPU Froxelizer** (`Froxelizer.{h,cpp}`, `Intersections.h`):
  - Precomputes tile frustum X/Y planes directly via `transpose(projection)` (zero matrix inversion).
  - **3-Stage Analytical Sphere-Plane Slicing (`Z -> Y -> X-span`)**: reduces 3D sphere culling into exact convex X-tile spans `[bx, ex]` via `r'^2 = r^2 - d^2, c' = c - d*n`.
  - **2D RLE + Y-Neighbor Record Deduplication**: checks horizontal run equality and vertical neighbor equality (`records[i] == records[i - tiles_x]`) to compact index tables.

### 1.3 iX-Ray 1.6 STCoP (`/Users/hicaru/projects/gamedev/ixray-1.6-stcop`)
- **Aerial Haze Quadratic Sky-Dissolve & Spatial Weather Modifiers** (`combine_1.ps.hlsl`, `Environment_misc.cpp`):
  - Linearly shifts lit radiance toward `fog_color` by `Fog`, then quadratically dissolves (`Fog^2`) into sky/horizon radiance so distant silhouettes melt naturally into the horizon.
  - `CEnvModifier` sphere/OBB spatial weather zones smoothly morph local fog density, color, droplet size, and god-ray intensity by camera proximity.
- **Pre-Projected Shadow-Space Sun Shafts** (`accum_volumetric_sun.ps.hlsl`):
  - Pre-transforms ray start and delta into cascade shadow space once outside the raymarch loop (`current += delta`), executing 1 `vec3` add + 1 hardware PCF comparison tap per step with spatio-temporal noise.
- **Bounded Volumetric Local Light Cones** (`pfx_volumetric_light.ps.hlsl`):
  - Backface cone clamping against scene depth + Bayer dithering + Beer-Lambert saturation; upgraded in Vela with exact `[t_min, min(t_max, scene_depth)]` entry intersection so 100% of raymarch steps sample inside the light volume.
- **Edge-Aware Multi-Resolution Volumetric Upsampling** (`dx103DFluidRenderer`).

### 1.4 VibeEngine (`VFGFX`) (`/Users/hicaru/projects/gamedev/vibeengine`)
- Inline homogeneous Beer-Lambert forward exponential distance fog (`mix(fog_color, col, exp(-dist * sigma_t))`) with asymptotic clear-color coupling and Apple Silicon TBDR single-pass bandwidth discipline.

---

## 2. Newly Introduced Mathematical Constructions (SIGGRAPH 2013–2024 + SIMD)

1. **Koschmieder Meteorological Optical Range (1924)**: `sigma_t = -ln(0.02) / V = 3.912023 / V`.
2. **Removable-Singularity Entire Function `phi1(-u) = (1 - exp(-u)) / u`**:
   - Branchless threshold switch at `|u| < 1e-2` to degree-3 Maclaurin Horner polynomial `1 + u * (-0.5 + u * (1/6 - u/24))` (error `< 8.4e-11`, zero `0/0` NaNs and zero cancellation).
   - Unifies **Dual-Layer Exponential Height Fog** (`tau_k = sigma_k(t_a) * dt * phi1(-b_k * d_y * dt)`) and **Hillaire's Frostbite Energy-Conserving Froxel Step** (`L_step = S * ds * phi1(-sigma_t * ds)`).
3. **Jendersie & d'Eon (SIGGRAPH 2023) Approximate Mie Scattering (`HG + Draine`)**:
   - Exact sphere-normalized Draine phase `Phi_D(mu; g, alpha) = (1 / 4pi) * (1 - g^2)/(1 + g^2 - 2g*mu)^(3/2) * (1 + alpha*mu^2)/(1 + alpha*(1 + 2g^2)/3)`.
   - Parameterized directly by water droplet diameter `d in [1.5, 50] um` (haze/mist `1.5..5 um`, radiation fog `5..15 um`, advection fog `15..30 um`, cloud `10..50 um`) precomputed on CPU once per frame; evaluated per pixel via `r = rsqrt(1 + g^2 - 2g*mu)`, `r^3 = r * r * r` (zero `pow`/`sqrt`/`div`).
   - Full phase suite: Isotropic, Rayleigh, Blasi-Le Saec-Schlick (`k = 1.55g - 0.55g^3`), HG, Cornette-Shanks, Dual-Lobe HG, and Jendersie-d'Eon Mie.
4. **Three Closed-Form Analytical Local Fog Volume Integrals (Zero Raymarching)**:
   - `SphereQuadratic` (Quilez cubic + axial height coverage `1 - (1 - T_r)(1 - T_h)`).
   - `SphereGaussian` (`sqrt(pi)/2 * sigma_g * exp(-d_perp^2/sigma_g^2) * [erf((t1 - t0)/sigma_g) - erf((t0' - t0)/sigma_g)]` via Abramowitz-Stegun 7.1.26).
   - `OrientedBox` (exact local slab clip `[t_min, t_max]` + `phi1(-u)` exponential height).
5. **Wrenninge (*Oz* SIGGRAPH 2013) Multi-Scattering Octaves**: `sum_{n=0}^{N-1} b^n * Phi(mu, c^n * g) * exp(-a^n * tau)`.
6. **Outside-the-Loop CSM Cascade Pre-Splitting (Toth 2009 / Killzone 2014)** + **$2\times 2$ Scale-Invariant Joint Bilateral Upsampling (JBU)**.
7. **Explicit `unsafe` Vectorized IEEE-754 SIMD Transcendentals (`aarch64` NEON / `x86_64` AVX2+FMA / SSE2 / `wasm128`)**:
   - `fast_exp2` (`roundeven` + degree-4 minimax FMA + `(n + 127) << 23` + `x > -126` underflow mask), `fast_exp` (Cody-Waite `C1=0.693359375, C2=-2.12194440e-4` + Cephes FMA), `fast_log2`, `fast_rsqrt` (NEON `vrsqrteq_f32` + 2x `vrsqrtsq_f32` / AVX2 `_mm256_rsqrt_ps` + FMA NR), `fast_erf`, `phi1_neg`.

---

## 3. Integration Architecture & File Map in Vela

### Phase A — Shader Pipeline & Feature Gates
- `crates/vela-shader/src/{contract.rs, tsl.rs, tsl_ctrl.rs}`: `texture_3d`, `storage_texture_3d`, `sample_3d_lod`, `load_3d`, `store_texel_3d`, `dimensions_3d`.
- `Cargo.toml`, `crates/vela-lighting/Cargo.toml`: additive `volumetric-fog = ["hdr"]` feature gate (preserving `--no-default-features`).
- `crates/vela-lighting/src/volumetric.rs`: domain structs, phase precomputation, `phi1_neg_scalar`, `erf_scalar`, `FogSettings`, `LocalFogVolume`, `WeatherZone`, `GodRayConfig`, `FroxelFogConfig`, `lfv_sort_key`.
- `crates/vela-lighting/src/{lib.rs, gpu_timers.rs}`: `STAGE_HEIGHT_FOG` (`1<<7`), `STAGE_LOCAL_FOG` (`1<<8`), `STAGE_GOD_RAYS` (`1<<9`), `STAGE_FROXEL_FOG` (`1<<10`), `STAGE_VOLUMETRICS`, `STAGE_ALL_WITH_VOLUMETRICS` (keeping `STAGE_ALL = 0x7F` untouched!), `DebugView::{FogTransmittance, VolumetricInscatter, LocalFogTiles}`, `PassTimings::{god_rays_ms, froxel_fog_ms}`, `STAGE_SLOTS = 13`.

### Phase B — Explicit `unsafe` Hardware SIMD Kernels
- `crates/vela-lighting/src/simd_fog.rs`:
  - `fast_exp2_x4/slice`, `fast_exp_x4`, `fast_log2_x4`, `fast_rsqrt_x4`, `fast_erf_x4`, `phi1_neg_x4`.
  - `eval_phase_simd_x4`, `eval_height_fog_batch_simd` (+ scalar ref), `eval_local_fog_batch_simd`.
  - `FogVolumeTileCuller`: Filament 3-stage `Z -> Y -> X-span` SIMD plane-slicing culler + 64-bit sort key + packed `(offset << 16) | count` headers & `u16` indices with 2D RLE + Y-neighbor deduplication.
  - `SoftwareFroxelGrid`: SIMD 3D froxel scatter, Hillaire `phi1(-u)` front-to-back integration, and 4-ray SIMD trilinear sampling.
- `src/simd_volumetric.rs`: multithreaded `16x16` tile compositing via `workers::parallel_workers` for `Canvas::render_volumetric` and SIMD micro-benchmarks.

### Phase C — GPU Uniforms, Contracts, Shaders & Pipeline
- `crates/vela-lighting/src/volumetric_layouts.rs`: `GpuFogUniform` (256B), `GpuLocalFogVolume` (96B), `GpuGodRayUniform` (448B), `GpuFroxelUniform` (512B).
- `crates/vela-lighting/src/{contracts.rs, build.rs}`: extend `forward_lit_contract()` (`@group(0)` bindings `10..=15`) + 3 separate contracts (`god_rays_contract`, `froxel_scatter_contract`, `froxel_integrate_contract` — 16 total, zero `TEXTURE_BINDING`/`STORAGE_BINDING` aliasing).
- `crates/vela-lighting/src/shaders/{fog_common.glsl, god_rays.glsl, froxel_scatter.glsl, froxel_integrate.glsl, forward_lit.glsl}`: fused single-pass `vis_resolve_fs` (sky + surface linear HDR volumetric compositing before ACES `tonemap()`, preserving zero-cost `discard` when volumetrics are disabled).
- `crates/vela-lighting/src/gpu_volumetric.rs`: `VolumetricGpuState` (dynamic-resolution ping-pong 3D `Rgba16Float` history textures, 3D integrated LUT, half-res god-ray target, lazy `DepthPyramid` fallback, `LitRenderer::encode_volumetrics`).

### Phase D — Scene Extraction, Software Parity, Example, Tests & Benchmarks
- `src/lighting_volumetrics.rs`, `src/lighting_extract.rs`, `src/lighting.rs`, `src/lib.rs`, `src/software.rs`, `crates/vela-lighting/src/software.rs`.
- `examples/volumetrics.rs` + `examples/volumetrics_sim/{scene.rs, devtools.rs, bench.rs}` (`required-features = ["lighting", "desktop", "hud", "diagnostics", "devtools"]`).
- `examples/garden_sim/{bench.rs, report.rs}`: non-destructive volumetric & SIMD micro-benchmarks.
- `tests/volumetrics.rs` & `tests/shaders.rs`: math, quadrature, Riemann raymarch parity, SIMD vs scalar parity, handoff conservation, and GPU/software render smoke checks.
- Verification matrix: `wc -l <= 1000`, `cargo fmt`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `--no-default-features` combinations, `cargo test --release --all-features`, commit code before `--benchmark --save`, then commit saved benchmarks.
