# Vela Benchmark Results (2026-12-17 · `1553cad`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `1553cad` (`1553cadf454e6de2b85638ae45492cb4627adf7313861e393c0c1ce38bdb69a0`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1470 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 440/2146 (e1659 l42) | 0.060 | 2.962 | 3.395 | 0.10 | 0.20 | 0.17 | 1.64 | 1.98 |

## Native asset read (128×128 grid, 32,768 triangles, 256 meshlets)

31 in-memory runs, excluding disk I/O, destruction and GPU upload. OBJ decode generates missing normals but does not build meshlets. Native read validates the baked streams and reconstructs indexed draws.

| Input | Bytes | p50 (µs) | p95 (µs) |
| --- | ---: | ---: | ---: |
| OBJ | 1635123 | 8536.292 | 9624.792 |
| VELA v1 | 890098 | 91.833 | 94.959 |

## Resource streaming

One quad, eight solid-color BC7 sRGB base maps, one 256x256 and seven 16x16. Complete mip chains. The v1 file was baked at `bfb0f4c`; the v2 file used `vela-bake --features texture-buckets,async-asset` at `1553cad`. Both were rendered at `1553cad` with DevTools. The v1 control used the default budget, the v2 run a 16,384 B upload cap and a 100,000 B texture cap. The final PNGs matched byte for byte.

| Layout | Arrays | File bytes | Resident BC bytes | Peak managed BC bytes | Bake (ms, one run) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1, uniform | 1 | 700260 | 699264 | 699264 | 14.442 |
| v2, two buckets | 2 | 90996 | 89984 | 90032 | 3.229 |

87.1% less texture payload on this deliberately mixed fixture. Counts include pending mip replacements, not driver padding, retired frames or externally retained handles. Native mesh + texture bytes uploaded per frame: 2920, 16384, 16384, 16384, 16384, 16384, 5488. The first frame contained both arrays at preview or better resolution.

31 in-memory runs, warm absolute-path requests with a live handle (no disk or GPU work) and separate full-file NEON fingerprint measurements:

| Input | Cache hit p50/p95 (ns) | Fingerprint p50/p95 (ns) |
| --- | ---: | ---: |
| Grid | 42 / 125 | 81292 / 81500 |
| Mixed v2 | 42 / 84 | 7791 / 7875 |
