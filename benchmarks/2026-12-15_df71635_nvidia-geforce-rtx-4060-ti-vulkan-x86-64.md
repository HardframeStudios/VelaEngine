# Vela Benchmark Results (2026-12-15 · `df71635`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `df71635` (`df716359d955f19d6f1b7a6ef5fffee2c22033168d4522347a7dd143f05c3d04`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 5.448 | 22.438 | 38.833 | 5.46 | 3.71 | 0.16 | 0.23 | 11.24 | 40.3 | 15350/37291 |
