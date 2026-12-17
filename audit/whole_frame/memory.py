#!/usr/bin/env python3
"""memory.py run.jsonl [top]: live Vulkan resources of the last dump, grouped by name."""
import sys
from analyze import load
dumps = load(sys.argv[1])[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
d = [x for x in dumps if x["dump"] == "frame"] or dumps
d = d[-1]
by, total = {}, {"buf": 0, "img": 0, "mem": 0}
for kind, name, size, info, copied in d["objs"]:
    total[kind] += size
    if kind == "mem": continue
    k = (kind, name, info if kind == "img" else "")
    n, s, c = by.get(k, (0, 0, 0)); by[k] = (n + 1, s + size, c + copied)
M = 1 << 20
print(f"allocated {d['vkmem'] / M:.1f} MiB (peak {d['vkmem_peak'] / M:.1f}); images {total['img'] / M:.1f}, buffers {total['buf'] / M:.1f}, slack {(d['vkmem'] - total['img'] - total['buf']) / M:.1f}")
for (kind, name, info), (n, s, c) in sorted(by.items(), key=lambda x: -x[1][1])[:top]:
    print(f"  {s / M:8.2f} MiB {kind} x{n:<3} {name or '(unnamed)'}  {info}")
