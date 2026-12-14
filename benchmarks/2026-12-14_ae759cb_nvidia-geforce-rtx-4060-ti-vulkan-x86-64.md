# Vela Benchmark Results (2026-12-14 · `ae759cb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-14` |
| Commit | `ae759cb` (`ae759cb38c6508c11a92d4dc14ebab77d5faee41ff085975941c8326f4393dc3`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 286720 | 4.626 | 7.897 | 9.384 | 0.09 | 0.24 | -- | 0.09 | 0.81 | 120.3 | -- |
