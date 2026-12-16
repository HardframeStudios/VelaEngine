# Vela Benchmark Results (2026-12-17 · `e45ab17`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `e45ab17` (`e45ab173bfacc6e38ea933c853367006ff80dd13b43912113c6496cee06ee5ec`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.6398 | 2.0629 |
| Textured atmosphere | 0.8229 | 1.0956 |
| Standard PBR maps | 0.8877 | 1.2384 |
| Runtime GLSL #version 450 | 0.7120 | 0.8062 |
| Runtime TSL NodeMaterial | 0.6975 | 0.7788 |
