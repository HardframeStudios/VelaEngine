# Audio / Apple M3

2026-12-18 · 504e4dc083a0eea5c7003e4388263f787f9425a984bcd02e6335bba16aa5ed85 · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 25250 | 26292 |
| spatial | 256 | 22750 | 22958 |
| spatial, 240 muted | 256 | 8167 | 8500 |
| spatial, 16 winners | 256 | 9208 | 9333 |
| resident | 64 | 3334 | 3458 |
| doppler | 16 | 72333 | 77209 |
| hrtf | 8 | 38959 | 41291 |
| 24:1 decimation | 1 | 38958 | 39083 |
| 5:2 decimation | 1 | 5209 | 5541 |
| fractional unity | 1 | 4084 | 4208 |
| 96 to 44.1 kHz | 1 | 32250 | 33584 |
| moving speakers | 8 | 1917 | 2000 |
| moving hrtf | 8 | 79042 | 84083 |
| stereo room return | 1 | 4875 | 5042 |
| room step | 41472 | 13250 | 13458 |
| mixed wall step | 41472 | 15333 | 15583 |
| draw | 1209600 | 889875 | 1860792 |
