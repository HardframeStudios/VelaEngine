# Vela Benchmark Results (2026-12-19 · `df15ff9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-19` |
| Commit | `df15ff9` (`df15ff9e21638e64951611d86ebf71997b8a7da3469c3671eb8ea9adacf727cb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.8305 | 2.7248 |
| Textured atmosphere | 1.1140 | 5.4186 |
| Runtime GLSL #version 450 | 0.7301 | 3.5445 |
| Runtime TSL NodeMaterial | 0.7736 | 1.6427 |

CPU packing (262144 vertices, p50): interleaved 0.9504 ms, streams 0.9924 ms.

NEON packing (p50): interleaved 0.2186 ms, streams 0.2092 ms.
