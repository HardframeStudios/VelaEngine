# Audio / Apple M3

2026-12-18 · 2b914eb8a50f8745572d1ee07e4340ae3141140a31e6b439525e03fc2e0db0cf · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 25083 | 25250 |
| spatial | 256 | 22583 | 23000 |
| spatial, 240 muted | 256 | 8084 | 8209 |
| spatial, 16 winners | 256 | 9000 | 9042 |
| resident | 64 | 3375 | 3458 |
| doppler | 16 | 72459 | 73584 |
| hrtf | 8 | 40250 | 41959 |
| 24:1 decimation | 1 | 37125 | 37875 |
| 5:2 decimation | 1 | 5417 | 5666 |
| fractional unity | 1 | 4083 | 4167 |
| 96 to 44.1 kHz | 1 | 32334 | 32625 |
| moving speakers | 8 | 1917 | 1917 |
| moving hrtf | 8 | 78625 | 82542 |
| stereo room return | 1 | 5250 | 5333 |
| room step | 41472 | 13292 | 13541 |
| mixed wall step | 41472 | 15250 | 15917 |
| draw | 1209600 | 728125 | 774875 |
