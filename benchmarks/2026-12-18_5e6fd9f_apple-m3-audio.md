# Audio / Apple M3

2026-12-18 · 5e6fd9f1cd4dcd90bfe92c42f1e14f67d5e7f85fd3e4745b9b2c88f0775b371d · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 43666 | 59708 |
| spatial | 256 | 39375 | 47291 |
| spatial, 240 muted | 256 | 12167 | 13125 |
| spatial, 16 winners | 256 | 13583 | 13750 |
| resident | 64 | 4750 | 5166 |
| doppler | 16 | 78750 | 91833 |
| hrtf | 8 | 39000 | 46792 |
| 24:1 decimation | 1 | 38084 | 43042 |
| 5:2 decimation | 1 | 4958 | 5708 |
| fractional unity | 1 | 3833 | 4166 |
| 96 to 44.1 kHz | 1 | 32375 | 35458 |
| moving speakers | 8 | 1917 | 1959 |
| moving hrtf | 8 | 79209 | 90750 |
| obstructed speakers | 8 | 16500 | 17125 |
| stereo room return | 1 | 4875 | 5375 |
| room step | 41472 | 13083 | 35500 |
| mixed wall step | 41472 | 15541 | 16375 |
| draw | 1209600 | 817666 | 2025833 |
