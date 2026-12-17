#!/usr/bin/env python3
"""table.py <matrix dir> [still|move]: per demo, min ms of every pass at each size."""
import glob, os, sys
from analyze import summary
d, mode = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "still"
sizes = ["1280x720", "1920x1080", "2560x1440", "3840x2160"]
demos = ["garden", "showcase", "terrain", "vol-off", "vol-taa", "vol-dyn", "large_world", "afterlight"]
for demo in demos:
    got = {}
    for s in sizes:
        p = f"{d}/{demo}-{s}-{mode}.jsonl"
        if os.path.exists(p) and os.path.getsize(p):
            try: got[s] = summary(p, 240 if demo == "large_world" else 60)
            except Exception as e: print("bad", p, e)
    if not got: continue
    print(f"== {demo} {mode}: min ms" + "".join(f"{s:>12}" for s in got) + "   4K/1080p")
    def line(name, f):
        v = [f(g) for g in got.values()]
        r = f"{v[3] / v[1]:8.2f}" if len(v) == 4 and v[1] else ""
        print(f"  {name[:40]:40}" + "".join(f"{x:12.3f}" for x in v) + "   " + r)
    for k in ("gpu", "record", "submit", "in_driver", "period"): line(k, lambda g: g["t"].get(k, [0])[0])
    line("gpu p50", lambda g: g["t"].get("gpu", [0, 0])[1])
    names = {}
    for g in got.values():
        for k, v in g["p"].items(): names[k] = max(names.get(k, 0), v[0])
    for k, v in sorted(names.items(), key=lambda x: -x[1]):
        if v >= 0.008 and not k.startswith("cb:(wgpu internal) Pre"): line(k, lambda g: g["p"].get(k, [0])[0])
