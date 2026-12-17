#!/usr/bin/env python3
"""stats.py run.jsonl WxH: pipeline statistics per label (run with VL_PASSES=1 VL_STATS=1)."""
import statistics as st, sys
from analyze import load
frames = load(sys.argv[1])[0]
w, h = map(int, sys.argv[2].split("x"))
got = {}
for f in frames[60:-1]:
    row = {}
    for cb in f.get("cbs", []):
        for p in cb["p"]:
            if len(p) > 3: row[p[0]] = [a + b for a, b in zip(row.get(p[0], [0] * 5), p[3:8])]
    for k, v in row.items(): got.setdefault(k, []).append(v)
print(f"{'label':38}{'IA prims':>12}{'VS inv':>12}{'clip prims':>12}{'FS inv':>12}{'FS/pixel':>9}{'CS inv':>12}")
for k, v in got.items():
    m = [st.median(x[i] for x in v) for i in range(5)]
    if any(m): print(f"{k[:38]:38}{m[0]:12.0f}{m[1]:12.0f}{m[2]:12.0f}{m[3]:12.0f}{m[3] / (w * h):9.2f}{m[4]:12.0f}")
