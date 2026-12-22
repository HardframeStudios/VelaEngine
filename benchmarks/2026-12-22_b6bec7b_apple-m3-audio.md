# Audio / Apple M3

2026-12-22 · b6bec7b778def4a2e442f425c17fb08969a32658c5e0020768f23c9524af5a34 · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 26041 | 28334 |
| spatial | 256 | 24000 | 25500 |
| spatial, 240 muted | 256 | 8333 | 8542 |
| spatial, 16 winners | 256 | 9667 | 9958 |
| resident | 64 | 3542 | 3666 |
| doppler | 16 | 75083 | 80250 |
| hrtf | 8 | 44375 | 46583 |
| 24:1 decimation | 1 | 42667 | 43000 |
| 5:2 decimation | 1 | 5750 | 6042 |
| fractional unity | 1 | 4250 | 4500 |
| 96 to 44.1 kHz | 1 | 35750 | 37250 |
| moving speakers | 8 | 1917 | 1959 |
| moving hrtf | 8 | 87416 | 88416 |
| stereo room return | 1 | 5625 | 5792 |
| room step | 41472 | 14666 | 15167 |
| mixed wall step | 41472 | 17417 | 17875 |
| draw | 1209600 | 1112792 | 1683792 |
