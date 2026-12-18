# Audio / Apple M3

2026-12-18 · 3a41b4acb5c38d78dc221b6b783b3af3fc3ee441db2fe9472036ed9d4b79b06a · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 30292 | 70083 |
| spatial | 256 | 28500 | 45250 |
| spatial, 240 muted | 256 | 10292 | 14125 |
| spatial, 16 winners | 256 | 14000 | 14125 |
| resident | 64 | 5250 | 5417 |
| doppler | 16 | 86000 | 98667 |
| hrtf | 8 | 38708 | 40625 |
| 24:1 decimation | 1 | 37125 | 41791 |
| 5:2 decimation | 1 | 5333 | 5584 |
| fractional unity | 1 | 4041 | 4166 |
| 96 to 44.1 kHz | 1 | 32625 | 35958 |
| moving speakers | 8 | 1917 | 1958 |
| moving hrtf | 8 | 78625 | 86041 |
| stereo room return | 1 | 5209 | 5459 |
| room step | 41472 | 13084 | 14667 |
| mixed wall step | 41472 | 15000 | 16084 |
| draw | 1209600 | 687459 | 740958 |
