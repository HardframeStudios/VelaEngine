# Vela Benchmark Results (2026-12-15 · `d41524d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `d41524d` (`d41524de567a015b05d9e351cf4ce2abe5f29a0e4e9edfcbbbcc4f313c162da1`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 3.621 | 10.651 | 18.431 | 3.01 | 1.53 | 0.15 | 0.23 | 5.30 | 82.6 | 15350/37291 |
