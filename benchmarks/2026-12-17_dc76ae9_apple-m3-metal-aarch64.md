# Vela Benchmark Results (2026-12-17 · `dc76ae9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `dc76ae9` (`dc76ae9cea550b5afd7a02a695a27f9c51c57c0e36d5e0dfead2359b8eb51667`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1603 ms** (8154 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 608/2544 (e1708 l35) | 0.061 | 3.298 | 3.682 | 0.11 | 0.49 | 0.18 | 1.28 | 2.36 |
