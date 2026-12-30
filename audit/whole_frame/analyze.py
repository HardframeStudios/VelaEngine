#!/usr/bin/env python3
"""Summarise a layer run: analyze.py run.jsonl [warmup] -> timeline, per-pass, calls per frame."""
import json, sys, statistics as st

def med(v): return st.median(v) if v else 0.0

def load(path):
    frames, dumps, pipes, totals = [], [], [], {}
    with open(path) as lines:
        for line in lines:
            try: row = json.loads(line)
            except ValueError: continue
            if "s" in row: frames.append(row)
            elif "dump" in row: dumps.append(row)
            elif "pipe" in row: pipes.append(row)
            elif "totals" in row: totals = row["totals"]
    return frames, dumps, pipes, totals

def summary(path, warmup=60):
    frames, *_ = load(path)
    rows = frames[warmup:-1]
    out = {"n": len(rows), "t": {}, "p": {}, "c": {}}
    t = {k: [] for k in ("period", "record", "submit", "sub_gpu", "gpu", "gpu_wake", "in_driver")}
    passes, calls = {}, {}
    for i, f in enumerate(rows[:-1]):
        nxt = rows[i + 1]
        t["period"].append(nxt["sub0"] - f["sub0"])
        t["record"].append(f["sub0"] - f["begin"])
        t["submit"].append(f["sub1"] - f["sub0"])
        t["in_driver"].append(sum(v[1] for k, v in f["c"].items() if k not in ("WaitSemaphores", "WaitForFences", "QueueSubmit")))
        if "gpu0" in f:
            t["sub_gpu"].append(f["gpu0"] - f["sub1"])
            t["gpu"].append(f["gpu1"] - f["gpu0"])
            t["gpu_wake"].append(nxt["wait1"] - f["gpu1"])
            names, inside = {}, 0
            for cb in f["cbs"]:
                names["cb:" + (cb["n"] or "?")] = names.get("cb:" + (cb["n"] or "?"), 0) + cb["ns"]
                for p in cb["p"]:
                    names[p[0]] = names.get(p[0], 0) + p[2]; inside += p[2]
            names["(outside labels)"] = f["gpu1"] - f["gpu0"] - inside
            for k, v in names.items(): passes.setdefault(k, []).append(v)
        for k, v in f["c"].items(): calls.setdefault(k, []).append(v)
        calls.setdefault("copied bytes", []).append([f["copied"], 0])
    for k, v in t.items():
        if v: out["t"][k] = [min(v) / 1e6, med(v) / 1e6]
    for k, v in passes.items(): out["p"][k] = [min(v) / 1e6, med(v) / 1e6, len(v)]
    for k, v in calls.items(): out["c"][k] = [sum(x[0] for x in v) / len(rows), sum(x[1] for x in v) / len(rows) / 1e3]
    return out

if __name__ == "__main__":
    s = summary(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    print("frames", s["n"])
    for k, v in s["t"].items(): print(f"  {k:12} min {v[0]:7.3f}  p50 {v[1]:7.3f} ms")
    for k, v in sorted(s["p"].items(), key=lambda x: -x[1][0]): print(f"  {k:44} min {v[0]:7.3f}  p50 {v[1]:7.3f}  n {v[2]}")
    for k, v in sorted(s["c"].items(), key=lambda x: -x[1][1]): print(f"  {k:28} {v[0]:9.1f}/frame {v[1]:8.1f} us")
