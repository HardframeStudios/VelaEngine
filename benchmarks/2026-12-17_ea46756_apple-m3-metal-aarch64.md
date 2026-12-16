# Vela Benchmark Results (2026-12-17 · `ea46756`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `ea46756` (`ea467565ca0e7448cfec2c019330a314e3c166e6ae04cc76871be013bb66dfe6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1463 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 440/2146 (e1659 l42) | 0.058 | 2.887 | 3.452 | 0.10 | 0.21 | 0.17 | 1.64 | 1.98 |

## Native asset read (128×128 grid, 32,768 triangles, 256 meshlets)

31 in-memory runs, excluding disk I/O, destruction and GPU upload. OBJ decode generates missing normals but does not build meshlets. Native read validates the baked streams and reconstructs indexed draws.

| Input | Bytes | p50 (µs) | p95 (µs) |
| --- | ---: | ---: | ---: |
| OBJ | 1635123 | 8099.125 | 9792.291 |
| VELA v1 | 890098 | 147.458 | 160.500 |
