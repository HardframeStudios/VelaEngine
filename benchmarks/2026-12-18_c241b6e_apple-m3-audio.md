# Audio / Apple M3

2026-12-18 · c241b6ef07ceee8d162a398a7ea074b150fbe11e3583fea3f03502e768ff0fad · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 25333 | 26875 |
| spatial | 256 | 22250 | 24250 |
| spatial, 240 muted | 256 | 8375 | 8416 |
| spatial, 16 winners | 256 | 9416 | 9542 |
| resident | 64 | 3458 | 3583 |
| doppler | 16 | 69334 | 74458 |
| hrtf | 8 | 38667 | 42500 |
| 24:1 decimation | 1 | 37459 | 37750 |
| 5:2 decimation | 1 | 5208 | 5500 |
| fractional unity | 1 | 3750 | 4042 |
| 96 to 44.1 kHz | 1 | 32417 | 34625 |
| moving speakers | 8 | 1917 | 1917 |
| moving hrtf | 8 | 79167 | 82708 |
| obstructed speakers | 8 | 11000 | 11083 |
| stereo room return | 1 | 5166 | 5292 |
| room step | 41472 | 12750 | 13208 |
| mixed wall step | 41472 | 15250 | 16958 |
| draw | 1209600 | 853458 | 1830750 |
