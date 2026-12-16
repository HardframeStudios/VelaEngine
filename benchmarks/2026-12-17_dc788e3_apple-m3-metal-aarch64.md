# Vela Benchmark Results (2026-12-17 · `dc788e3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `dc788e3` (`dc788e38b97b2e96e75bbe359e74e8a2f32851aa83a2d361628f5828bbc6ee55`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `960x540` headless offscreen |

## Animation (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 374.18 |
| Quarter rate + palette | 103.42 |
| Culled clock | 7.84 |

GPU skinning + render (wall, 120 frames): 0.327 ms/frame
