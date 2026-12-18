# Vela Benchmark Results (2026-12-19 · `47dfab1`)

| Field | Value |
| --- | --- |
| Date | `2026-12-19` |
| Commit | `47dfab1` (`47dfab19530c426fe417c6a1dbcb588b0537acb3ce5c245657ede762828779db`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.1807 | 2.2945 |
| Textured atmosphere | 0.9335 | 1.0836 |
| Runtime GLSL #version 450 | 0.9026 | 1.0647 |
| Runtime TSL NodeMaterial | 0.7804 | 0.8694 |

CPU packing (262144 vertices, p50): scalar interleaved 0.9157 ms, packed streams 0.1906 ms.
