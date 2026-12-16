# Vela Benchmark Results (2026-12-17 · `0cfc1be`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `0cfc1be` (`0cfc1be637d8cea90f34e4e3d5f700b3eb9038012219d8d55108e72aa75a04a2`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1494 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 613/2547 (e1717 l34) | 0.055 | 2.944 | 3.424 | 0.10 | 0.21 | 0.17 | 1.73 | 2.07 |
