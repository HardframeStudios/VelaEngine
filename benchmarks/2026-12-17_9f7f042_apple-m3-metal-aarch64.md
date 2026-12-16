# Vela Benchmark Results (2026-12-17 · `9f7f042`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `9f7f042` (`9f7f042d8665e7725d107511d6d4e3e7f79dedab64bb78dcf3298f73cbe034bd`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.0536 | 1.3741 |
| Textured atmosphere | 0.6782 | 0.7286 |
| Standard PBR maps | 0.8875 | 0.9410 |
| Runtime GLSL #version 450 | 0.7149 | 0.7657 |
| Runtime TSL NodeMaterial | 0.7030 | 0.7729 |
