# Vela Benchmark Results (2026-12-18 · `a160d67`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `a160d67` (`a160d67a4e7c085f74e111cbe046c6f3fd09c3b361eb107400c6ecfa6e0180f6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `960x540` headless offscreen |

## Animation + lit TAA (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 301.74 |
| Quarter rate + palette | 85.21 |
| Culled clock | 6.99 |

GPU skinning + render (wall, 120 frames): 0.684 ms/frame
