# Vela Benchmark Results (2026-12-17 · `bef2735`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `bef2735` (`bef27350bf94475ae00547c733e95f88dcc0ea62e27c7af90146f7402f4c7d21`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.8659 | 1.9014 |
| Textured atmosphere | 1.0275 | 1.1113 |
| Standard PBR maps | 1.0455 | 1.4260 |
| Runtime GLSL #version 450 | 0.7095 | 0.7497 |
| Runtime TSL NodeMaterial | 0.6951 | 0.7121 |
