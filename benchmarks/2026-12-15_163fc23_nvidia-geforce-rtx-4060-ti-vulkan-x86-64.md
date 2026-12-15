# Vela Benchmark Results (2026-12-15 · `163fc23`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `163fc23` (`163fc23a312237dfc7bbb5f5cb84009383737ffa171eab744a545d42e0a9377e`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 2.623 | 20.398 | 35.143 | 6.33 | 3.65 | 0.16 | 0.19 | 11.43 | 45.0 | 21830/38591 |
