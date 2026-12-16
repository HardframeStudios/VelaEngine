# Vela Benchmark Results (2026-12-17 · `583fa3b`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `583fa3b` (`583fa3bc9a42fdff08f1be9e691f97663ef025fc72e90939c2ded7cec7eacab5`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.7215 | 1.8658 |
| Textured atmosphere | 0.6857 | 0.7106 |
| Standard PBR maps | 0.9030 | 0.9908 |
| Runtime GLSL #version 450 | 0.7136 | 0.7468 |
| Runtime TSL NodeMaterial | 0.7047 | 0.9147 |
