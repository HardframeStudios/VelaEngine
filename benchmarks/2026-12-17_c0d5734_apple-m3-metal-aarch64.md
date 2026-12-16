# Vela Benchmark Results (2026-12-17 · `c0d5734`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `c0d5734` (`c0d5734d1890e360cab0a9dabf6b3d63ebe3c8581d5f8b2d84433699df570fee`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.2285 | 2.3648 |
| Base map array | 0.7427 | 0.9159 |
| Runtime GLSL #version 450 | 0.6662 | 0.7439 |
| Runtime TSL NodeMaterial | 0.6673 | 0.7550 |
