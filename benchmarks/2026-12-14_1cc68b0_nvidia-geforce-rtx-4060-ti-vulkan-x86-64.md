# Vela Benchmark Results (2026-12-14 · `1cc68b0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-14` |
| Commit | `1cc68b0` (`1cc68b05e4a5bbf9b8575a8208a518a22201ba819c3c57253ccb299aba98ed68`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 508048 | 1.471 | 39.835 | 44.262 | 28.28 | 5.92 | -- | 0.18 | 34.98 | 25.2 | -- |
