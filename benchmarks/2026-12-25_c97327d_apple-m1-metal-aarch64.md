# Vela Benchmark Results (2026-12-25 · `c97327d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-25` |
| Commit | `c97327d` (`c97327d9b716815a60d10d519c488d5ce564a4cf1a77e323c8cd2a50bbe3ce8b`) |
| GPU / Backend | Apple M1 (Metal) |
| CPU / OS | Apple M1 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Surface shader (1280x720)

480 frames each. Shader compilation: 51.1 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Plain material | 0.566 | 12.307 | 7.345 |
| Surface function | 0.565 | 13.148 | 7.760 |
