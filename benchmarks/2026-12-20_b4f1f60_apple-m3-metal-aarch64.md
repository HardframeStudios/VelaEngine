# Vela Benchmark Results (2026-12-20 · `b4f1f60`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `b4f1f60` (`b4f1f6081eb90b7368eecdbe02c8fb4619dabaf5e8bc81952377a557c7dac691`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — OCEAN (1600x900)

180 frames, 18010 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Wave stencil | 0.0464 | 0.0560 |
| Coupled simulation | 1.2060 | 1.3523 |
| Full frame | 3.2701 | 4.5749 |
