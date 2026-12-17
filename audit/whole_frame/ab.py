#!/usr/bin/env python3
"""Interleaved A/B under the layer.
ab.py --rounds 6 --frames 240 --size 1920x1080 --mode still --args "--headless" A=path/to/bin B=path/to/bin
Prints, per pass and for the whole submission, min over all rounds and the median of the per-round
p10 (the GPU is shared: low percentiles are the uncontended cost), and the B/A ratio with the
number of rounds in which B won. --image also compares the last frames."""
import argparse, json, os, numpy as np, statistics as st, subprocess, sys, tempfile
from analyze import load

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--frames", type=int, default=240)
ap.add_argument("--warmup", type=int, default=60); ap.add_argument("--size", default="1920x1080")
ap.add_argument("--mode", default="still"); ap.add_argument("--args", default="--headless")
ap.add_argument("--cpu", action="store_true", help="no layer: compare the CPU marks")
ap.add_argument("--image", action="store_true"); ap.add_argument("--only", default="")
ap.add_argument("--env", action="append", default=[], help="NAME:VAR=value for one side")
ap.add_argument("bins", nargs="+")
o = ap.parse_args()
bins = [b.split("=", 1) for b in o.bins]
tmp = tempfile.mkdtemp(prefix="ab-")

def run(name, path, extra=(), layer=True):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(VELA_AUDIT=o.mode, VELA_AUDIT_SIZE=o.size)
    out = f"{tmp}/{name}.jsonl"
    if layer:
        env.update(VK_LAYER_PATH=f"{HERE}/layer", VK_INSTANCE_LAYERS="VK_LAYER_VELA_audit", VL_OUT=out, VL_PASSES="1", WGPU_DEBUG="1")
    for e in o.env:
        who, kv = e.split(":", 1)
        if who == name: env.update([kv.split("=", 1)])
    r = subprocess.run(["taskset", "-c", "0-15", path, *o.args.split(), "--frames", str(o.frames), *extra], env=env, capture_output=True, text=True, timeout=300)
    if r.returncode: sys.exit(f"{name} failed: {r.stderr[-1500:]}")
    return out, r.stdout

def passes(path):
    frames, *_ = load(path)
    got = {}
    for f in frames[o.warmup:-1]:
        if "gpu0" not in f: continue
        row = {"WHOLE gpu": f["gpu1"] - f["gpu0"]}
        inside = 0
        for cb in f["cbs"]:
            for p in cb["p"]: row[p[0]] = row.get(p[0], 0) + p[2]; inside += p[2]
        row["(outside labels)"] = row["WHOLE gpu"] - inside
        row["SUM labels"] = inside
        for k, v in row.items(): got.setdefault(k, []).append(v / 1e3)
    return got

def marks(text):
    line = next(l for l in text.splitlines() if l.startswith("AUDIT "))
    d = json.loads(line[6:])
    got = {k: [v["min"], v["p50"]] for k, v in d.items() if isinstance(v, dict)}
    cpu = [v for k, v in got.items() if k != "wait"]
    got["CPU total"] = [sum(v[0] for v in cpu), sum(v[1] for v in cpu)]
    return got

acc = {n: {} for n, _ in bins}
for r in range(o.rounds):
    order = bins if r % 2 == 0 else bins[::-1]
    for n, p in order:
        out, text = run(n, p, layer=not o.cpu)
        if o.cpu:
            for k, v in marks(text).items(): acc[n].setdefault(k, []).append((v[0], v[1], v[1]))
        else:
            for k, v in passes(out).items():
                v.sort(); acc[n].setdefault(k, []).append((v[0], v[len(v) // 10], v[len(v) // 2]))
            os.remove(out)
base = bins[0][0]
keys = sorted(acc[base], key=lambda k: -min(x[0] for x in acc[base][k]))
print(f"{o.size} {o.mode} {o.args} rounds {o.rounds} x {o.frames - o.warmup} frames, us; min | median over rounds of " + ("p50" if o.cpu else "p10"))
for k in keys:
    if o.only and not any(s in k for s in o.only.split(",")): continue
    a = acc[base][k]
    if min(x[0] for x in a) < 1.5: continue
    line = f"{k[:38]:38} {base}: {min(x[0] for x in a):8.1f} | {st.median(x[1] for x in a):8.1f}"
    for n, _ in bins[1:]:
        b = acc[n].get(k)
        if not b: line += f"   {n}: -"; continue
        wins = sum(y[1] < x[1] for x, y in zip(a, b))
        line += f"   {n}: {min(x[0] for x in b):8.1f} | {st.median(x[1] for x in b):8.1f} ({min(x[0] for x in b) / min(x[0] for x in a):.3f}, {st.median(y[1] / x[1] for x, y in zip(a, b)):.3f}, {wins}/{len(a)})"
    print(line)

def ppm(path):
    d = open(path, "rb").read(); parts = d.split(b"\n", 3)
    if parts[0] != b"P6": raise SystemExit("not a P6 file")
    return d[len(d) - eval(parts[1].replace(b" ", b"*")) * 3:]
if o.image:
    imgs = []
    for n, p in [*bins, (bins[0][0] + "-again", bins[0][1])]:
        path = f"{tmp}/{n}.ppm"; run(n, p, ["--output", path, "--no-hud"] if "volumetrics" not in p and "volumdyn" not in p else ["--output", path], layer=False); imgs.append((n, ppm(path)))
    ref = imgs[0][1]
    ref = np.frombuffer(ref, np.uint8).astype(np.int16)
    for n, d in imgs[1:]:
        diff = np.abs(np.frombuffer(d, np.uint8).astype(np.int16) - ref)
        print(f"image {n} vs {base}: max {diff.max()} MAD {diff.mean():.5f} bytes differ {(diff > 0).sum()} of {diff.size}")
