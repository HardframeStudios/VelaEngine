# Vela Benchmark Results (2026-12-15 · `61b9a4c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `61b9a4c` (`61b9a4c60db6bf3ccceba63a85fef5489333e21ec57ab5ae3775144ec2be069f`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 0.946 | 4.073 | 4.459 | 0.79 | 0.92 | 0.13 | 0.13 | 0.18 | 2.56 | 239.3 | 18358/33914 |
