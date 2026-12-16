# Vela Benchmark Results (2026-12-17 · `60ba056`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `60ba056` (`60ba0562dd1887e9a99d2f1bb80552e4183916ebb10395abf9930fe385b31067`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.0610 | 1.3907 |
| Textured atmosphere | 0.6955 | 1.2693 |
| Runtime GLSL #version 450 | 0.7105 | 0.8225 |
| Runtime TSL NodeMaterial | 0.7015 | 1.0220 |
