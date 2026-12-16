# Vela Benchmark Results (2026-12-17 · `a4425bf`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `a4425bf` (`a4425bf4bb9307dfe59f09ba6ff90cbc2cb79fbb93aafd6bf5e118d93d16f90d`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1432 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 613/2547 (e1717 l34) | 0.056 | 2.956 | 3.376 | 0.10 | 0.21 | 0.17 | 1.62 | 2.07 |
