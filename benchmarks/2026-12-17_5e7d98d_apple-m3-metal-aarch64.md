# Vela Benchmark Results (2026-12-17 · `5e7d98d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `5e7d98d` (`5e7d98d9fa934bbc20e5e29e0cd71eaac1f8fb9d15404747c8eb08d793a1c26c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.9600 | 2.0060 |
| Textured atmosphere | 0.6902 | 0.9494 |
| Runtime GLSL #version 450 | 0.7177 | 0.7815 |
| Runtime TSL NodeMaterial | 0.7047 | 0.7547 |
