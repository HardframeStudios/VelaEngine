# Audio / Apple M3

2026-12-24 · 8425ddfb5525ff9da04b7187c4e6e13c378ecf72f750495ad513c6c81e7d94d7 · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 28958 | 30375 |
| spatial | 256 | 25375 | 25583 |
| spatial, 240 muted | 256 | 9291 | 9625 |
| spatial, 16 winners | 256 | 10333 | 10459 |
| resident | 64 | 3583 | 3750 |
| doppler | 16 | 72417 | 75459 |
| hrtf | 8 | 38792 | 41916 |
| 24:1 decimation | 1 | 37208 | 39666 |
| 5:2 decimation | 1 | 5292 | 5625 |
| fractional unity | 1 | 4041 | 4125 |
| 96 to 44.1 kHz | 1 | 32333 | 32625 |
| moving speakers | 8 | 1750 | 1750 |
| moving hrtf | 8 | 76333 | 81583 |
| stereo room return | 1 | 4875 | 5000 |
| room step | 41472 | 12541 | 13042 |
| mixed wall step | 41472 | 14750 | 15000 |
| draw | 1209600 | 667625 | 741250 |
