# Vela Benchmark Results (2026-12-17 · `b3ae800`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `b3ae800` (`b3ae8008313ef21b2047d2bebdf6576c8ffb9c0aacb9aab22bc89bff091068e8`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |
## Optics — spectral orrery

149 lenses, 32410 photons. Mean frame time (ms): 2.638 without optics, 3.323 with optics. Photon generation (µs): 1325.73 scalar, 937.49 SIMD.
