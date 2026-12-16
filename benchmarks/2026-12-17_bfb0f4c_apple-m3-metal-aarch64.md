# Vela Benchmark Results (2026-12-17 · `bfb0f4c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `bfb0f4c` (`bfb0f4cbd1c17b9b5cfbc2e7c9e86d55e85fc6b2aeefd353abaf88c1911dd4c7`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1535 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 440/2146 (e1659 l42) | 0.065 | 3.358 | 6.274 | 0.11 | 0.22 | 0.18 | 1.77 | 2.14 |

## Native asset read (128×128 grid, 32,768 triangles, 256 meshlets)

31 in-memory runs, excluding disk I/O, destruction and GPU upload. OBJ decode generates missing normals but does not build meshlets. Native read validates the baked streams and reconstructs indexed draws.

| Input | Bytes | p50 (µs) | p95 (µs) |
| --- | ---: | ---: | ---: |
| OBJ | 1635123 | 8075.541 | 11431.459 |
| VELA v1 | 890098 | 163.125 | 167.541 |
