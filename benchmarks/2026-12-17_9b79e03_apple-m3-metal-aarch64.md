# Vela Benchmark Results (2026-12-17 · `9b79e03`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `9b79e03` (`9b79e0356dabc75590a1012238bb1173ff3c3a6d723e21a457954facfa3fc67a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1521 ms** (8154 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 608/2544 (e1708 l35) | 0.056 | 3.524 | 4.453 | 0.11 | 0.65 | 0.18 | 2.04 | 2.71 |
