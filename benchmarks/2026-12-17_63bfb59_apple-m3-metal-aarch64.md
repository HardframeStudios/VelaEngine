# Vela Benchmark Results (2026-12-17 · `63bfb59`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `63bfb59` (`63bfb59a715ab687b9e3d960c6f6b276d7b8a598161b3958723409dba17d039e`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `960x540` headless offscreen |

## Animation (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 380.05 |
| Quarter rate + palette | 103.33 |
| Culled clock | 7.83 |

GPU skinning + render (wall, 120 frames): 0.345 ms/frame

## Animation + lit TAA (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 374.91 |
| Quarter rate + palette | 103.15 |
| Culled clock | 7.83 |

GPU skinning + render (wall, 120 frames): 1.452 ms/frame
