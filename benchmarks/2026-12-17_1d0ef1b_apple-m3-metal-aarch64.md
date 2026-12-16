# Vela Benchmark Results (2026-12-17 · `1d0ef1b`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `1d0ef1b` (`1d0ef1be75aac328ba863534ef05ffc430d12f38d135d90f48d2ed9bbc2bfd44`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1469 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 440/2146 (e1659 l42) | 0.055 | 3.089 | 3.922 | 0.11 | 0.22 | 0.18 | 1.84 | 2.21 |
