# Vela Benchmark Results (2026-12-15 · `c81b175`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `c81b175` (`c81b175c8bb16ea8adcd675c391651eb961e85e735f14f34aedf19fb2ad0a2bb`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 222624 | 1.612 | 9.459 | 11.036 | 4.56 | 1.00 | 0.13 | 0.28 | 0.19 | 6.58 | 103.6 | 9904/33951 |
