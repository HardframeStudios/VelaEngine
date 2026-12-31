# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=2", "onnx>=1.18", "onnxruntime>=1.23", "pillow>=11", "scikit-image>=0.25"]
# ///
"""Bake portable outside-light fields; compare them at fixed camera poses.

  uv run tests/npu/outdoors.py --target auto --capture
  uv run tests/npu/outdoors.py --target npu --effect clouds --rounds 3 --method hybrid
  cargo run --release --features neural-outdoors --example garden -- --altitude 0 --canopy target/npu/outdoors/canopy.field
  cargo run --release --features neural-outdoors --example garden -- --clouds target/npu/outdoors/clouds.field
  cargo run --release --features neural-outdoors --example render_methods -- --scenario overdraw-foliage --clouds target/npu/outdoors/clouds.field
  cargo run --release --features neural-outdoors --example terrain -- --alpine target/npu/outdoors/alpine.field --replace-gtao

N toggles the effect (B in render_methods). Inference runs at bake time, not per frame.
No EP or ONNX dependency in the demos. --target npu rejects CPU-only plans;
--target auto falls back to CPU. --target analytic uses the direct NumPy
control without a native inference runner. Replay the saved request with
vela-npu under a hardware profiler to verify placement. Only load trusted
runtimes/plugins. Capture compares the field and its non-neural equivalent;
it does NOT use a perceptual score to claim either looks better than stock.
"""

import argparse
import json
import subprocess as sp
from pathlib import Path
from time import perf_counter

import lab
import numpy as np
import outdoor_models as fields
from PIL import Image
from skimage.metrics import structural_similarity

TAGS = {"canopy": b"CNP1", "clouds": b"SKY1", "alpine": b"ALP1"}


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--target", choices=["auto", "cpu", "npu", "analytic"], default="auto")
    parser.add_argument("--effect", choices=TAGS, nargs="+", default=list(TAGS))
    parser.add_argument("--scale", type=int, choices=[0, 1, 2], default=2)
    parser.add_argument("--out", type=Path, default=lab.BUILD.parent / "npu" / "outdoors")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--ep", help="exact provider name")
    parser.add_argument("--plugin", type=lab.pair, action="append", default=[])
    parser.add_argument("--option", type=lab.pair, action="append", default=[])
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--threads", type=lab.positive, default=1)
    parser.add_argument("--samples", type=lab.positive, default=12, help="warm inference samples")
    parser.add_argument(
        "--capture", action="store_true", help="save before, prediction and analytic reference PNGs"
    )
    parser.add_argument("--method", choices=["vis-prepass", "hybrid"], default="vis-prepass")
    parser.add_argument(
        "--rounds", type=lab.positive, help="alternate stock and field benchmarks; off by default"
    )
    parser.add_argument("--frames", type=lab.positive, default=120)
    parser.add_argument("--no-build", action="store_true", help="reuse existing release binaries")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def example(name):
    return lab.BUILD / "examples" / (name + lab.EXE)


def source(args, name):
    if name == "clouds":
        return fields.clouds()
    if name == "canopy":
        path = args.out / "crowns.txt"
        sp.run([example("garden"), "--scale", str(args.scale), "--dump-crowns", path], check=True)
        return fields.canopy(path)
    path = args.out / "heights.bin"
    sp.run([example("terrain"), "--dump-heights", path], check=True)
    return np.fromfile(path, dtype="<f4").reshape(fields.TERRAIN, fields.TERRAIN)


def save_field(path, name, scale, values):
    preset = scale if name == "canopy" else 0
    pixels = np.rint(np.moveaxis(values, 0, -1) * 255).astype(np.uint8)
    path.write_bytes(TAGS[name] + preset.to_bytes(4, "little") + pixels.tobytes())


def bake(args, request, targets, name):
    start = perf_counter()
    workload = fields.network(name, source(args, name))
    setup = (perf_counter() - start) * 1000
    exact, elapsed = fields.reference(name, workload.data[0, 0])
    save_field(args.out / f"{name}-analytic.field", name, args.scale, exact)
    result = {"setup_ms": setup, "analytic_numpy_ms": elapsed, "runs": {}}
    path = args.out / f"{name}.field"
    if args.target == "analytic":
        save_field(path, name, args.scale, exact)
        print(f"{path} <- NumPy analytic: {elapsed:.2f} ms", flush=True)
        return {**result, "selected": "analytic"}
    model, dtype = workload.export(args.out, args.precision)
    selected = None
    for label, selection in targets:
        stem = f"{model.stem}-{label}"
        case = {
            "model": model.name,
            "input": model.with_suffix(".bin").name,
            "output": stem + ".raw",
            "selection": selection,
            "samples": args.samples,
            "warmup": 3,
            "threads": args.threads,
            "staging": False,
        }
        row = lab.invoke(args, {**request, "case": case}, stem)
        result["runs"][label] = row
        if row["status"] in ("rejected", "plan_mismatch"):
            print(f"{stem}: {row.get('error', row['status'])}", flush=True)
            continue
        r = fields.RADIUS
        values = np.fromfile(args.out / case["output"], dtype=dtype)
        values = values.reshape(4, *workload.data.shape[-2:])[:, r:-r, r:-r].astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{stem}: non-finite prediction")
        np.clip(values, 0, 1, out=values)
        row["field_mae"] = float(np.mean(abs(values - exact)))
        timing = row["inference"]
        print(
            f"{stem}: {timing['p50_ms']:.3f} / {timing['p95_ms']:.3f} ms, "
            f"MAE {row['field_mae']:.5f}, {row['status']} {row['plan_ops']}",
            flush=True,
        )
        if (
            selection
            and row["status"] != "measured"
            and selection["endpoint"]["provider"] == "CoreMLExecutionProvider"
        ):
            continue
        if row["field_mae"] > 0.02:
            raise ValueError(f"{stem}: field differs too much from analytic control")
        if not selection and args.target == "npu":
            continue
        if selected is None or (selected == "cpu" and selection):
            selected = label
            save_field(path, name, args.scale, values)
    if selected is None:
        raise SystemExit(f"{name}: no usable {args.target} endpoint, see {args.out}/*.log")
    result["selected"] = selected
    print(f"{path} <- {selected} (NumPy analytic: {elapsed:.2f} ms)", flush=True)
    return result


def score(ref, actual):
    error = np.mean((ref - actual) ** 2)
    return {
        "psnr_db": float(10 * np.log10(255**2 / error)) if error else "identical",
        "ssim": float(structural_similarity(ref, actual, channel_axis=2, data_range=255)),
    }


def benchmark_row(raw, name, method):
    if name == "foliage":
        key = "hybrid-balanced" if method == "hybrid" else method
        row = next(r for r in raw["slices"][0]["rows"] if r["key"] == key)
        return {
            "frame_ms_p50": row["frame_p50_ms"],
            "frame_ms_p95": row["frame_p95_ms"],
            "gpu_ms_p50": {"total": row["gpu_total_p50_ms"], "lighting": row["stages_ms"]["lit"]},
        }
    return (raw["terrain_shadows"]["modes"] if name == "alpine" else raw["garden"]["ab_features"])[0]


def render(args, name):
    methods = name == "foliage"
    field = "clouds" if methods else name
    exe = {"alpine": "terrain", "foliage": "render_methods"}.get(name, "garden")
    common = [example(exe), "--method", args.method, "--headless"]
    if methods:
        common += ["--scenario", "overdraw-foliage"]
    elif name == "alpine":
        common += ["--no-hud", "--size", "1024"]
    else:
        common += [
            "--no-hud",
            "--frozen",
            "--lights",
            "0",
            "--scale",
            str(args.scale),
            "--altitude",
            "0" if name == "canopy" else "36",
        ]
    flag = "--" + field
    variants = {"stock": [], "cache": [flag, args.out / f"{field}.field"]}
    if field != "clouds":
        variants["no_gtao"] = ["--no-gtao"]
        variants["replace"] = [*variants["cache"], "--replace-gtao"]
    result = {"method": args.method, "benchmarks": [], "example": exe}
    if args.capture:
        images = {}
        capture = {**variants, "analytic": [flag, args.out / f"{field}-analytic.field"]}
        for label, options in capture.items():
            path = args.out / f"{name}-{label}.ppm"
            sp.run([*common, *options, "--frames", "20", "--output", path], check=True, stdout=sp.DEVNULL)
            with Image.open(path) as frame:
                frame.save(path.with_suffix(".png"))
                images[label] = np.array(frame, dtype=np.float32)
            path.unlink()
        if np.array_equal(images["stock"], images["cache"]):
            raise RuntimeError(f"{name}: no effect visible in the rendered frame")
        result["cache_vs_analytic"] = score(images["analytic"], images["cache"])
        if "replace" in variants:
            result["replace_vs_cache"] = score(images["cache"], images["replace"])
            result["no_gtao_vs_stock"] = score(images["stock"], images["no_gtao"])
        print(name, result["cache_vs_analytic"], flush=True)
    for trial in range(args.rounds or 0):
        order = list(variants)
        if trial % 2:
            order.reverse()
        for label in order:
            path = args.out / f"{name}-{args.method}-{label}-{trial}.json"
            mode = ["--rounds", "1"] if methods else ["--single"]
            sp.run(
                [
                    *common,
                    *variants[label],
                    "--benchmark",
                    *mode,
                    "--warmup",
                    "30",
                    "--frames",
                    str(args.frames),
                    "--json",
                    path,
                ],
                check=True,
                stdout=sp.DEVNULL,
            )
            row = benchmark_row(json.loads(path.read_text()), name, args.method)
            result["benchmarks"].append({"variant": label, "round": trial, **row})
            print(
                f"{name} {trial} {label} frame {row['frame_ms_p50']} / {row['frame_ms_p95']} ms, "
                f"GPU {row['gpu_ms_p50']['total']} ms",
                flush=True,
            )
    return result


def main():
    args = arguments()
    if not args.no_build:
        if args.target != "analytic":
            sp.run(["cargo", "build", "--locked", "--release", "-p", "vela-npu"], cwd=lab.ROOT, check=True)
        sp.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--features",
                "neural-outdoors,render-all",
                "--example",
                "garden",
                "--example",
                "terrain",
                "--example",
                "render_methods",
            ],
            cwd=lab.ROOT,
            check=True,
        )
    request, report, targets = {}, {}, []
    if args.target != "analytic":
        request = {
            "runtime": str(lab.runtime_path(args)),
            "plugins": [(k, str(Path(v).resolve())) for k, v in args.plugin],
        }
        inventory = args.out / "devices.json"
        inventory.write_text(json.dumps(request))
        report = json.loads(sp.check_output([lab.RUNNER, inventory], text=True))
        targets = list(lab.selections(args, report["devices"]))
        if args.target == "npu" and len(targets) == 1:
            raise SystemExit(
                "No matching NPU. Use --target auto for CPU fallback or supply --runtime/--plugin."
            )
    report["config"] = {
        k: getattr(args, k)
        for k in ("target", "method", "scale", "precision", "samples", "threads", "frames", "rounds")
    }
    for name in args.effect:
        report[name] = bake(args, request, targets, name)
        report[name].update(render(args, name))
        if name == "clouds" and (args.capture or args.rounds):
            report["foliage"] = render(args, "foliage")
        (args.out / "outdoors.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
