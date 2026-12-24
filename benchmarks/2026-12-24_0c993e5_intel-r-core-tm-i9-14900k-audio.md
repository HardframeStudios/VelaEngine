# Audio / Intel(R) Core(TM) i9-14900K

2026-12-24 · 0c993e558af5328cdbdd24394b94115719cd0832990e91fde614e5b104998a4f · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.

| Work | Voices, cells or pixels | p50 ns | p95 ns |
|---|---:|---:|---:|
| runtime steps | 1024 | 21389 | 36323 |
| spatial | 256 | 46307 | 57103 |
| spatial, 240 muted | 256 | 9115 | 12434 |
| spatial, 16 winners | 256 | 9974 | 18561 |
| sends, 16 winners | 256 | 11781 | 12687 |
| resident | 64 | 3689 | 4700 |
| doppler | 16 | 100172 | 149115 |
| hrtf | 8 | 62445 | 78641 |
| 24:1 decimation | 1 | 36154 | 57350 |
| 5:2 decimation | 1 | 11561 | 13344 |
| fractional unity | 1 | 7438 | 9791 |
| 96 to 44.1 kHz | 1 | 134228 | 168666 |
| moving speakers | 8 | 4140 | 6085 |
| moving hrtf | 8 | 148647 | 186346 |
| stereo room return | 1 | 11271 | 14819 |
| room step | 41472 | 15779 | 45926 |
| mixed wall step | 41472 | 17309 | 35793 |
| draw | 1209600 | 1444810 | 4357950 |
