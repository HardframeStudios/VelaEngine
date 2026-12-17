# Vela Benchmark Results (2026-12-18 · `8f69c19`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `8f69c19` (`8f69c19f08ed0c2ba51de1dfe7d57e76e5e2129bd41bfa6b74e4a819921855d6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |
## Optics — spectral orrery

149 lenses, 32259 photons. Mean frame time (ms): 3.513 without optics, 2.643 with optics. Photon generation (µs): 2172.16 scalar, 1363.17 SIMD.
