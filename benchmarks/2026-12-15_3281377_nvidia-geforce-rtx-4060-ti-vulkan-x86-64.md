# Vela Benchmark Results (2026-12-15 · `3281377`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `3281377` (`32813772c9fbcd878a726aef93fd79bebd78293c939d46de2e0a16dd5ef1cccf`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 222624 | 1.679 | 6.372 | 7.841 | 1.54 | 1.00 | 0.13 | 0.12 | 0.18 | 3.50 | 149.5 | 9904/33951 |
