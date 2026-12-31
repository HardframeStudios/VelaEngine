"""Live SCI controls for pretrained.py. Frame latency includes the bridge.

Scene GPU queries do not include SCI. GPU post measures the pack, optional
native network and final blend, not DMA or waiting for the inference process.
"""

import json
import subprocess as sp
from statistics import median

import lab
import numpy as np
from PIL import Image


def capture(base, options, path):
    frame = path.with_suffix(".ppm")
    sp.run([*base, *options, "--frames", "24", "--output", frame], check=True, stdout=sp.DEVNULL)
    with Image.open(frame) as image:
        image.save(path)
        result = np.asarray(image.convert("RGB"), dtype=np.float32)
    frame.unlink()
    return result


def run(args, name, selection):
    endpoint = selection["selected"]
    request = args.out / f"{name}_garden_4-{endpoint}.json"
    kernels = args.out / f"{name}.sci"
    print(f"Garden: {name}, {endpoint}, {selection['runs'][endpoint]['status']}, L toggles SCI", flush=True)
    base = [
        lab.BUILD / "examples" / ("garden" + lab.EXE),
        "--method",
        "hybrid",
        "--altitude",
        "0",
        "--lights",
        "0",
    ]
    variants = {
        "stock": [],
        "gpu": ["--sci-gpu", kernels],
        "lut": ["--sci-lut", args.out / f"{name}.lut"],
        "sync": ["--sci-sync", request],
        "async": ["--sci", request],
    }
    if args.rounds:
        compare(args, name, endpoint, [*base, "--headless", "--no-hud", "--frozen"], variants)
    if args.live:
        limit = ["--frames", str(args.frames)] if args.frames else []
        key = "lut" if args.baked else "async"
        sp.run([*base, *variants[key], *limit], check=True)


def compare(args, name, endpoint, base, variants):
    report = {"model": name, "endpoint": endpoint, "benchmarks": [], "mae_255": {}}
    moving = [*base, "--camera-move"]
    # Same deterministic 60 Hz camera path; only the async light field may be stale.
    with Image.open(args.out / f"{name}_garden_4-mix.png") as image:
        reference = np.asarray(image.convert("RGB"), dtype=np.float32)
    for phase, command in [("fixed", base), ("moving", moving)]:
        frames = {
            key: capture(command, flags, args.out / f"{phase}-{key}.png") for key, flags in variants.items()
        }
        errors = {key: float(abs(rgb - frames["sync"]).mean()) for key, rgb in frames.items()}
        if phase == "fixed":
            errors["offline"] = float(abs(reference - frames["sync"]).mean())
            # Separately launched Hybrid captures can differ at foliage edges.
            with Image.open(args.out / "garden-native-1.png") as native:
                repeat = np.asarray(native.convert("RGB"), dtype=np.float32)
                errors["stock_repeat"] = float(abs(repeat - frames["stock"]).mean())
            if errors["offline"] > 1 + errors["stock_repeat"] or errors["async"] > 1:
                raise RuntimeError(f"SCI live/offline mismatch: {errors}")
        if errors["gpu"] > 1 or errors["stock"] <= 0:
            raise RuntimeError(f"SCI control mismatch: {errors}")
        print(f"{phase} mean RGB error vs sync /255: {errors}", flush=True)
        report["mae_255"][phase] = errors

    rows = report["benchmarks"]
    for trial in range(args.rounds):
        order = list(variants)
        if trial % 2:
            order.reverse()
        for key in order:
            path = args.out / f"live-{key}-{trial}.json"
            cmd = [
                *moving,
                *variants[key],
                "--benchmark",
                "--single",
                "--warmup",
                "30",
                "--frames",
                str(args.frames or 120),
                "--json",
                path,
            ]
            stdout = sp.check_output(cmd, text=True)
            measured = json.loads(path.read_text())["garden"]["ab_features"][0]
            sci = next(
                (json.loads(line[5:]) for line in stdout.splitlines() if line.startswith("SCI: ")), None
            )
            if key != "stock" and (
                not sci
                or sci["mode"] != key
                or sci["frames"] < 2
                or (sci["predictions"] != 0 if key == "lut" else sci["predictions"] < 2)
            ):
                raise RuntimeError(f"{key} has inconsistent inference telemetry: {sci}")
            row = {
                "round": trial,
                "variant": key,
                "frame_p50": measured["frame_ms_p50"],
                "frame_p95": measured["frame_ms_p95"],
                "scene_gpu_p50": measured["gpu_ms_p50"]["total"],
                "post_gpu_p50": (sci["gpu_post_ms"] or {}).get("p50") if sci else 0.0,
                "sci": sci,
            }
            print(row, flush=True)
            rows.append(row)
    report["medians_ms"] = {
        key: {
            k: median(values)
            if (values := [r[k] for r in rows if r["variant"] == key and r[k] is not None])
            else None
            for k in ("frame_p50", "frame_p95", "scene_gpu_p50", "post_gpu_p50")
        }
        for key in variants
    }
    print(report["medians_ms"], flush=True)
    (args.out / "live.json").write_text(json.dumps(report, indent=2, allow_nan=False))
