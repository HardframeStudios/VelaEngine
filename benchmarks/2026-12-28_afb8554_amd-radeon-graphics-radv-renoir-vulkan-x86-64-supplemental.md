# Vela supplemental benchmarks (2026-12-28 · `afb8554`)

AMD Radeon Graphics (RADV RENOIR) · AMD Ryzen 7 5800U with Radeon Graphics

Launch to exit, including setup and teardown. Not steady-state frame times.

| Example | Requested frames | Wall ms |
|---|---:|---:|
| baked | 1 | 283.362 |
| large_world | 60 | 1394.509 |
| atom | 60 | 484.676 |
| afterlight | 60 | 782.883 |
| embedded | 60 | 285.135 |

## vela-bake · `crates/vela-bake/tests/fixtures/plain.glb`

| Operation | p50 ns | p95 ns |
|---|---:|---:|
| fingerprint | 2876.0 | 2886.0 |
| native_read | 7895.0 | 10881.0 |
| warm_request | 130.0 | 150.0 |
