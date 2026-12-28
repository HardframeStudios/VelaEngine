# Audio / AMD Ryzen 7 5800U with Radeon Graphics

2026-12-28 · afb855487c9b62fd1a412851a878009aca72d91690ea65f7c2b0a04b25fcfe4d · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 43372 | 51286 |
| spatial | 256 | 47400 | 51466 |
| spatial, 240 muted | 256 | 20409 | 20588 |
| spatial, 16 winners | 256 | 21330 | 21570 |
| resident | 64 | 5831 | 6112 |
| doppler | 16 | 157667 | 162737 |
| hrtf | 8 | 102753 | 107442 |
| 24:1 decimation | 1 | 72086 | 77897 |
| 5:2 decimation | 1 | 12664 | 12845 |
| fractional unity | 1 | 8426 | 8516 |
| 96 to 44.1 kHz | 1 | 149231 | 161274 |
| moving speakers | 8 | 3396 | 3466 |
| moving hrtf | 8 | 172044 | 177284 |
| obstructed speakers | 8 | 10600 | 10691 |
| stereo room return | 1 | 8466 | 8546 |
| room step | 41472 | 10360 | 11812 |
| mixed wall step | 41472 | 14167 | 27281 |
| draw | 1209600 | 795899 | 1211281 |
