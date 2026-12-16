# Vela Benchmark Results (2026-12-17 · `2f9ceb6`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `2f9ceb6` (`2f9ceb6a6218a50fdece46ef2b436e80b910977474f2bef2257913ee6ce8e22e`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.9761 | 1.0828 |
| Textured atmosphere | 0.9050 | 0.9599 |
| Standard PBR maps | 1.3045 | 1.4299 |
| Runtime GLSL #version 450 | 0.7090 | 0.8432 |
| Runtime TSL NodeMaterial | 0.6952 | 0.7656 |
