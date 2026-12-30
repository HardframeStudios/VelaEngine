# Audio / Intel(R) Core(TM) i9-14900K

2026-12-24 · f3fcaf6fc0bea43846f3e53a179ea841029faa24ba0c36d45dc16306b16ede43 · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 18780 | 41868 |
| spatial | 256 | 30374 | 31379 |
| spatial, 240 muted | 256 | 8711 | 8918 |
| spatial, 16 winners | 256 | 9432 | 9868 |
| sends, 16 winners | 256 | 11776 | 12118 |
| resident | 64 | 3472 | 3796 |
| doppler | 16 | 80367 | 88182 |
| hrtf | 8 | 43755 | 45192 |
| 24:1 decimation | 1 | 35303 | 37514 |
| 5:2 decimation | 1 | 8403 | 11747 |
| fractional unity | 1 | 4752 | 5884 |
| 96 to 44.1 kHz | 1 | 77729 | 80536 |
| moving speakers | 8 | 2808 | 3601 |
| moving hrtf | 8 | 85592 | 144634 |
| stereo room return | 1 | 8985 | 9093 |
| room step | 41472 | 23595 | 159433 |
| mixed wall step | 41472 | 14969 | 26463 |
| draw | 1209600 | 721876 | 814144 |
