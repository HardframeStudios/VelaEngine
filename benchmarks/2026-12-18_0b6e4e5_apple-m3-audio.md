# Audio / Apple M3

2026-12-18 · 0b6e4e519416b87cfccdf9bbaaabf571585c20f9920368a260423cecc7822fb7 · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 43333 | 43583 |
| spatial | 256 | 39459 | 45292 |
| spatial, 240 muted | 256 | 10625 | 11334 |
| spatial, 16 winners | 256 | 11459 | 12084 |
| resident | 64 | 3959 | 4084 |
| doppler | 16 | 75000 | 83500 |
| hrtf | 8 | 51167 | 53250 |
| 24:1 decimation | 1 | 37750 | 38417 |
| 5:2 decimation | 1 | 58375 | 68083 |
| fractional unity | 1 | 7709 | 7833 |
| 96 to 44.1 kHz | 1 | 52833 | 66542 |
| moving speakers | 8 | 9083 | 9125 |
| moving hrtf | 8 | 83875 | 88042 |
| room step | 41472 | 13333 | 13625 |
| mixed wall step | 41472 | 15542 | 15917 |
| draw | 1209600 | 775167 | 1315792 |
