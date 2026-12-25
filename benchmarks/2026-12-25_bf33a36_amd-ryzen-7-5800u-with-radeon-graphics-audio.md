# Audio / AMD Ryzen 7 5800U with Radeon Graphics

2026-12-25 · bf33a3696804167ecc6de690e18cb173572f191d834542b8550c8b6bb1d2595a · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 59852 | 89138 |
| spatial | 256 | 45886 | 66746 |
| spatial, 240 muted | 256 | 16572 | 30938 |
| spatial, 16 winners | 256 | 18134 | 35597 |
| resident | 64 | 5060 | 5160 |
| doppler | 16 | 133151 | 222168 |
| hrtf | 8 | 91793 | 139733 |
| 24:1 decimation | 1 | 65674 | 131598 |
| 5:2 decimation | 1 | 11512 | 11632 |
| fractional unity | 1 | 7715 | 7784 |
| 96 to 44.1 kHz | 1 | 136748 | 159381 |
| moving speakers | 8 | 3326 | 3386 |
| moving hrtf | 8 | 169489 | 179829 |
| stereo room return | 1 | 8967 | 9197 |
| room step | 41472 | 10089 | 11031 |
| mixed wall step | 41472 | 12413 | 17994 |
| draw | 1209600 | 829302 | 1257619 |
