# Vela Benchmark Results (2026-12-15 · `303fbe3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `303fbe3` (`303fbe3115986d102dd8dc1a6c98a63bd191480012bffab6ffc92e2f2425fdb1`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 4.022 | 12.585 | 18.642 | 3.15 | 1.62 | 0.16 | 0.23 | 5.67 | 71.9 | 15350/37291 |
