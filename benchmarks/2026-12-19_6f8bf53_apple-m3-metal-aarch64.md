# Vela Benchmark Results (2026-12-19 · `6f8bf53`)

| Field | Value |
| --- | --- |
| Date | `2026-12-19` |
| Commit | `6f8bf53` (`6f8bf538daaaa7c086bcc5fd74f9b4f63348855fcbe87de06bf76a76a3d7b3f9`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.3938 | 2.7063 |
| Textured atmosphere | 0.8146 | 0.9734 |
| Runtime GLSL #version 450 | 0.7203 | 0.7434 |
| Runtime TSL NodeMaterial | 0.7773 | 0.8460 |

CPU packing (262144 vertices, p50): interleaved 0.9295 ms, streams 0.9848 ms.
