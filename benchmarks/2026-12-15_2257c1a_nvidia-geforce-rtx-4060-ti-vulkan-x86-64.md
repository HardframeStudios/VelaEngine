# Vela Benchmark Results (2026-12-15 · `2257c1a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `2257c1a` (`2257c1a3abc06958e550aceab5f1dbca08090de0621c7c9eb8c81d9b522078ea`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 2.699 | 6.168 | 8.658 | -- | 1.52 | 0.35 | 0.10 | 2.39 | 145.4 | 18046/53456 |
