# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=2", "onnx>=1.18", "onnxruntime>=1.23", "pillow>=11", "scikit-image>=0.25"]
# ///
"""Reproducible accelerator lab. Run from the Vela checkout, for example:

  uv run tests/npu/lab.py devices
  uv run tests/npu/lab.py sweep --target all --staging --precision fp32 fp16 int8
  uv run tests/npu/lab.py overlap --target npu --hz 60 0 --pairs 4
  uv run tests/npu/lab.py upscale --staging
  uv run tests/npu/lab.py lights --lights 1024 --target npu --samples 24 --pairs 1
  uv run tests/npu/lab.py shadows --scene pbr --steps 2 --reference-steps 8 --target all --samples 24 --pairs 1
  uv run tests/npu/lab.py morph --actors 128 --targets 256 --target all --samples 24 --pairs 1
  uv run tests/npu/lab.py morph --actors 256 --targets 1024 --rings 64 --target all --batched-only --samples 16 --pairs 2
  uv run tests/npu/lab.py morph --actors 256 --targets 1024 --rings 64 --active 8 --target all --batched-only --samples 16 --pairs 2

`auto` tries advertised NPUs, otherwise uses CPU. `all` adds GPU and Core ML CPU
controls. `npu` and `gpu` require a matching endpoint and reject known CPU-only
plans. A device or a plan is not proof of physical execution. For Instruments,
replay a saved request with `target/release/vela-npu <case>.json [runtime-library]`.
Copy .json/.onnx/.bin together; use devices.json to discover the new host's endpoints.
For WebNN/WASM, see tests/npu/web.mjs. Use only trusted libraries and plugins.
"""

import argparse
import json
import os
import platform
import re
import subprocess as sp
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import onnxruntime as ort

sys.dont_write_bytecode = True
import models

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "release"
EXE = ".exe" if os.name == "nt" else ""
RUNNER = BUILD / f"vela-npu{EXE}"


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def pair(text):
    key, separator, value = text.partition("=")
    if not (key and separator and value):
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return key, value


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "experiment", choices=["devices", "sweep", "upscale", "overlap", "lights", "morph", "shadows"]
    )
    p.add_argument("--runtime", type=Path, help="ONNX Runtime >= 1.23 library; defaults to the Python wheel")
    p.add_argument("--plugin", type=pair, action="append", default=[], help="register a plugin NAME=LIBRARY")
    p.add_argument("--ep", help="filter accelerator endpoints by exact provider name from devices")
    p.add_argument(
        "--option", type=pair, action="append", default=[], help="accelerator EP option NAME=VALUE"
    )
    p.add_argument("--target", choices=["auto", "cpu", "gpu", "npu", "all"], default="auto")
    p.add_argument(
        "--reverse",
        action="store_true",
        help="repeat with the opposite provider order to check thermal drift",
    )
    p.add_argument("--out", type=Path, help="scratch directory (default target/npu/<experiment>)")
    p.add_argument("--network", nargs="+", choices=["gemm", "mlp"])
    p.add_argument("--sites", type=positive, nargs="+")
    p.add_argument("--width", type=positive, default=64)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], nargs="+")
    p.add_argument(
        "--threads", type=positive, default=1, help="ORT intra-op threads, not vendor thread count"
    )
    p.add_argument("--warmup", type=positive, default=8)
    p.add_argument("--samples", type=positive, default=50)
    p.add_argument(
        "--staging", action="store_true", help="compare staged and supported direct-map wgpu round trips"
    )
    p.add_argument("--frames", type=positive, default=180, help="Garden frames per overlap run")
    p.add_argument("--pairs", type=positive, default=3, help="alternating baseline/worker pairs")
    p.add_argument("--lights", type=positive, help="plaza emitter count (lights: 1024; morph: 128)")
    p.add_argument(
        "--scene", choices=["pbr", "terrain", "foliage", "plaza"], default="pbr", help="shadow scene"
    )
    p.add_argument("--steps", type=positive, default=2, help="contact ray steps before filtering")
    p.add_argument("--reference-steps", type=positive, default=8, help="contact reference, 8 = Vela default")
    p.add_argument("--actors", type=positive, default=128, help="independent poses of a shared mesh")
    p.add_argument("--targets", type=positive, default=256, help="blend shapes per rig")
    p.add_argument("--active", type=positive, help="nonzero weights per actor (default: all)")
    p.add_argument("--rings", type=positive, default=32, help="each ring adds 32 vertices to the mesh")
    p.add_argument(
        "--batched-only",
        action="store_true",
        help="morph: time only batched GPU and ORT, still validate against SIMD",
    )
    p.add_argument("--res", type=positive, nargs=2, default=[1280, 720], metavar=("W", "H"))
    p.add_argument("--tile", type=int, choices=[16, 32, 64], default=64)
    p.add_argument("--slices", type=positive, default=16)
    p.add_argument("--padding", type=float, default=0.64, help="fraction of cluster bounding radius")
    p.add_argument("--cutoff", type=float, nargs="+", default=[0.70, 0.76], help="fraction of light range")
    p.add_argument("--hz", type=int, nargs="+", default=[60, 0], help="worker rates; zero means saturation")
    args = p.parse_args()
    sweep = args.experiment == "sweep"
    args.sites = args.sites or ([64, 1024, 4096, 16384, 65536, 1048576] if sweep else [65536])
    args.network = args.network or (["gemm", "mlp"] if sweep else ["mlp"])
    args.precision = args.precision or (["fp32", "fp16"] if sweep else ["fp16"])
    if any(not 0 <= rate <= 1_000_000_000 for rate in args.hz):
        p.error("worker rate must be in 0..1,000,000,000 Hz")
    if args.experiment == "overlap" and args.staging:
        p.error("overlap tests host-resident work, not GPU readbacks")
    if args.experiment == "shadows" and (
        args.steps >= args.reference_steps or args.reference_steps > 24 or args.res[0] % 2
    ):
        p.error("shadows require even width and steps < reference-steps <= 24")
    if args.experiment in ("lights", "morph", "shadows") and (args.precision != ["fp16"] or args.staging):
        p.error("render tests use FP16 and include the actual Hybrid consumer, not synthetic staging")
    if args.experiment == "upscale" and "int8" in args.precision:
        p.error("INT8 calibration is for the synthetic sweep, not RGB")
    args.out = (args.out or ROOT / "target/npu" / args.experiment).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def runtime_path(args):
    if args.runtime:
        return args.runtime.resolve(strict=True)
    capi = Path(ort.__file__).parent / "capi"
    for pattern in ["onnxruntime.dll", "libonnxruntime*.dylib", "libonnxruntime.so*"]:
        for path in sorted(capi.glob(pattern)):
            if "providers" not in path.name:
                return path.resolve()
    raise SystemExit("No shared library in this wheel. Supply --runtime PATH.")


def build(args):
    command = ["cargo", "build", "--release", "-p", "vela-npu"]
    if args.staging:
        command.extend(["--features", "staging"])
    if args.experiment in ("lights", "morph", "shadows"):
        command.extend(["--features", "render"])
    sp.run(command, cwd=ROOT, check=True)
    if args.experiment in ["overlap", "upscale"]:
        command = ["cargo", "build", "--release", "--example", "garden"]
        if args.experiment == "upscale":
            command.extend(["--example", "terrain"])
        sp.run(command, cwd=ROOT, check=True)


def selections(args, devices):
    # The CPU baseline is always run, even for explicit accelerator requests.
    yield "cpu", {}
    if args.target == "cpu":
        return
    coreml = False
    for index, device in enumerate(devices):
        kind = device["kind"].lower()
        if kind not in ("npu", "gpu") or (args.ep and args.ep != device["provider"]):
            continue
        if args.target == "all" and device["provider"] == "CoreMLExecutionProvider" and not coreml:
            yield "coreml-cpu", {"endpoint": device, "coreml_cpu": True}
            coreml = True
        if args.target in ("all", kind) or (args.target == "auto" and kind == "npu"):
            yield f"{kind}-{index}", {"endpoint": device, "options": args.option}


def workloads(args):
    if args.experiment != "upscale":
        for network in args.network:
            for sites in args.sites:
                yield models.synthetic(network, sites, args.width), {}
        return

    # Train on the overlook. Hold out both the trail camera and a different scene.
    def capture(example, name, *options):
        path = args.out / f"{name}.ppm"
        sp.run(
            [
                BUILD / "examples" / (example + EXE),
                "--headless",
                "--no-hud",
                "--frames",
                "30",
                "--output",
                path,
                *options,
            ],
            cwd=ROOT,
            stdout=sp.DEVNULL,
            check=True,
        )
        return path

    layers = models.fit_upscaler(capture("garden", "train", "--altitude", "36"))
    yield models.upscale_case(layers, capture("garden", "trail", "--altitude", "0"))
    yield models.upscale_case(layers, capture("terrain", "terrain"))


def garden(args, path):
    sp.run(
        [
            BUILD / "examples" / f"garden{EXE}",
            "--benchmark",
            "--single",
            "--no-hud",
            "--warmup",
            "30",
            "--frames",
            str(args.frames),
            "--json",
            path,
        ],
        cwd=ROOT,
        stdout=sp.DEVNULL,
        check=True,
    )
    row = json.loads(path.read_text())["garden"]["ab_features"][0]
    return {
        "frame_p50": row["frame_ms_p50"],
        "frame_p95": row["frame_ms_p95"],
        "gpu_p50": (row.get("gpu_ms_p50") or {}).get("total"),
        "fps": row["wall_fps"],
    }


def overlap(args, request, path, hz):
    # Worker reports ready *after* load and warmup. The two processes do not wait
    # on each other in the frame loop. Use adjacent pairs to limit thermal drift.
    base = f"{path.stem}-{hz}hz"
    worker_path = args.out / f"{base}.json"
    worker_path.write_text(json.dumps({**request, "case": {**request["case"], "worker_hz": hz}}))
    pairs = []
    for index in range(args.pairs):
        sample = {}
        for active in (False, True) if index % 2 == 0 else (True, False):
            label = "on" if active else "off"
            frame_path = args.out / f"{base}-{index}-{label}.json"
            if not active:
                sample[label] = garden(args, frame_path)
                continue
            with (
                worker_path.with_suffix(".log").open("a") as log,
                sp.Popen(
                    [RUNNER, worker_path], stdin=sp.PIPE, stdout=sp.PIPE, stderr=log, text=True
                ) as worker,
            ):
                try:
                    if worker.stdout.readline().strip() != "ready":
                        raise RuntimeError(f"worker failed: {log.name}")
                    sample[label] = garden(args, frame_path)
                finally:
                    output, _ = worker.communicate("x")
                if worker.returncode:
                    raise RuntimeError(f"worker exited {worker.returncode}: {log.name}")
                sample["worker"] = json.loads(output)
        pairs.append(sample)
    delta = {
        key: median(100 * (p["on"][key] / p["off"][key] - 1) for p in pairs)
        for key in pairs[0]["off"]
        if all(p["off"][key] and p["on"][key] for p in pairs)
    }
    jobs = median(p["worker"]["jobs_per_second"] for p in pairs)
    print(f"  {hz or 'max'} Hz: {jobs:.1f} jobs/s, paired median change (%): {json.dumps(delta)}", flush=True)
    return {"hz": hz, "jobs_per_second": jobs, "pairs": pairs, "delta_percent": delta}


def invoke(args, request, name):
    path = args.out / f"{name}.json"
    case = request["case"]
    path.write_text(json.dumps(request, indent=2))
    process = sp.run([RUNNER, path], capture_output=True, text=True, check=False)
    log = path.with_suffix(".log")
    log.write_text(process.stderr)
    if process.returncode == 2 and case["selection"]:
        return {"error": process.stderr.strip().splitlines()[-1], "status": "rejected"}
    if process.returncode:
        raise RuntimeError(f"{name}: exit {process.returncode}, see {log}: {process.stderr[-500:]}")
    row = json.loads(process.stdout)
    # A Core ML plan can assign every op to CPU even with the NPU endpoint selected.
    row["plan_ops"] = dict(Counter(re.findall(r"Device Usage: <ML(\w+?)ComputeDevice", process.stderr)))
    row["status"] = "measured"
    device = case["selection"].get("endpoint")
    if device and not case["selection"].get("coreml_cpu"):
        expected = "NeuralEngine" if device["kind"] == "NPU" else "GPU"
        if not row["plan_ops"]:
            row["status"] = "placement_unknown"
        elif expected not in row["plan_ops"]:
            row["status"] = "plan_mismatch"
    return row


def run_case(args, request, name, workload, dtype, reference, controls):
    row = invoke(args, request, name)
    if row["status"] == "rejected":
        return row
    case = request["case"]
    path = args.out / f"{name}.json"
    result = np.fromfile(args.out / case["output"], dtype=dtype).astype(np.float32)
    if result.shape != reference.shape or not np.isfinite(result).all():
        raise ValueError(f"{name}: bad shape or non-finite output")
    diff = result - reference
    row["max_abs"] = float(np.max(np.abs(diff)))
    row["relative_rmse"] = float(np.sqrt(np.mean(diff**2) / np.mean(reference**2)))
    if workload.truth is not None:
        row["image"] = models.image_score(workload.truth, models.reconstruct(workload, result))
        row["controls"] = controls
    timing = row["inference"]
    row["effective_tops"] = workload.ops / timing["p50_ms"] / 1e9
    extras = [f"rel_rmse={row['relative_rmse']:.4g}", f"plan={row['plan_ops']}"]
    if staging := row.get("staging"):
        for mode in ["staged", "mapped"]:
            if data := staging[mode]:
                extras.append(f"{mode}={data['round_trip']['p50_ms']:.3f} ms")
    if image := row.get("image"):
        extras.append(f"{image['rgb_psnr_db']:.2f} dB SSIM={image['rgb_ssim']:.4f}")
    print(f"{name:42} {timing['p50_ms']:8.3f} / {timing['p95_ms']:8.3f} ms", *extras, flush=True)
    if (
        args.experiment == "overlap"
        and (case["selection"] or args.target not in ("gpu", "npu"))
        and row["status"] != "plan_mismatch"
    ):
        row["overlap"] = [overlap(args, request, path, hz) for hz in args.hz]
    return row


def assess(cases):
    """Compare against the fastest acceptable controls, not just the original renderer.

    The image thresholds come from the branch's NPU roadmap. The extra geometric
    tolerances are for these metre-scale shells, not general animation defaults.
    A passing plan still needs a hardware trace before attributing a win to the NPU.
    """
    # Mask-level guards for this lab, not engine defaults. Bright ambient light
    # can hide missing contact shadows even when the final RGB scores are high.
    limits = {
        "min_psnr": 38,
        "min_ssim": 0.975,
        "max_position_m": 0.001,
        "max_normal_l2": 0.005,
        "min_soft_iou": 0.8,
        "max_shadow_mae": 0.2,
    }
    controls, candidates = [], []
    for case in cases:
        label = case["selection"]
        for row in case.get("rows", []):
            method = row["method"]
            q = row["quality"]
            error = row["vertex_error"]
            passed = q["min_psnr"] >= limits["min_psnr"] and q["min_ssim"] >= limits["min_ssim"]
            if error:
                passed &= all(error[key] <= limits[key] for key in ("max_position_m", "max_normal_l2"))
            if mask := row.get("shadow_error"):
                passed &= (
                    mask["min_soft_iou"] >= limits["min_soft_iou"]
                    and mask["max_shadow_mae"] <= limits["max_shadow_mae"]
                )
            row["quality_ok"] = passed
            projection = method == "Ort" or method.startswith("Projection(")
            if projection and label.startswith("npu-"):
                candidates.append((f"{label}/{method}", case["status"], row))
            elif passed and (not projection or case["status"] == "measured"):
                controls.append((f"{label}/{method}" if projection else method, row))

    # Use even the fastest repeat of a native control. The two percentiles may
    # have different winners; require a win on both, including queue completion.
    best = {}
    if controls:
        for clock in ("frame_ms", "wall_ms"):
            best[clock] = {}
            for stat in ("p50", "p95"):
                name, fastest = min(controls, key=lambda item: item[1][clock][stat])
                best[clock][stat] = {"method": name, "ms": fastest[clock][stat]}
    trials = []
    for name, status, row in candidates:
        ratios = {
            f"{clock}_{k}": row[clock][k] / v["ms"] for clock, stats in best.items() for k, v in stats.items()
        }
        if status != "measured":
            verdict = status
        elif not row["quality_ok"]:
            verdict = "quality_failed"
        elif not best:
            verdict = "no_control"
        else:
            verdict = "candidate" if max(ratios.values()) < 1 else "not_faster"
        trials.append({"method": name, "verdict": verdict, "frame_ratio": ratios})
    return {"limits": limits, "fastest_controls": best, "npu_trials": trials}


def render(args, request, targets, report, report_path):
    morph = args.experiment == "morph"
    shadows = args.experiment == "shadows"
    config = {
        "extent": args.res,
        "count": args.lights or (128 if morph else 256 if shadows else 1024),
        "tile_shift": args.tile.bit_length() - 1,
        "slices": args.slices,
        "padding": args.padding,
        "cutoffs": args.cutoff,
        "pairs": args.pairs,
    }
    if morph:
        config["morph"] = {
            "actors": args.actors,
            "targets": args.targets,
            "active": args.active or args.targets,
            "rings": args.rings,
            "batched_only": args.batched_only,
        }
    if shadows:
        config["shadow"] = {"steps": args.steps, "reference": args.reference_steps, "scene": args.scene}
    request = {**request, "render": config}
    path = args.out / "projection.json"
    path.write_text(json.dumps(request, indent=2))
    # Use Vela's own geometry, depth partition or held-out shadow calibration views.
    data = json.loads(sp.check_output([RUNNER, path], text=True))
    if shadows:
        center, neighbor = np.asarray(data["kernel"], dtype=np.float16).astype(np.float32).tolist()
        config["shadow"]["kernel"] = [center, neighbor]
        report["training_frames"] = data["training_frames"]
        weights = np.full((1, 1, 3, 3), neighbor, dtype=np.float32)
        weights[0, 0, 1, 1] = center
        bias = np.zeros(1, np.float32)
    elif morph:
        deltas = np.fromfile(args.out / "deltas.f32", dtype=np.float32)
        weights = deltas.reshape(args.targets, data["vertices"] * 6).T[:, :, None, None]
        bias = np.zeros(weights.shape[0], np.float32)
    else:
        filters = np.asarray(data["filters"], dtype=np.float32)
        weights, bias = filters[:, :-1, None, None], filters[:, -1]
    workload = models.Workload(args.experiment, np.zeros(data["shape"], np.float32), [(weights, bias)])
    model, _ = workload.export(args.out, "fp16")
    report["render"] = config
    failed = False
    for label, selection in targets:
        name = f"{model.stem}-{label}"
        case = {
            "model": model.name,
            "selection": selection,
            "input": model.with_suffix(".bin").name,
            "output": f"{name}.raw",
            "samples": args.samples,
            "warmup": args.warmup,
            "threads": args.threads,
            "staging": False,
        }
        result = invoke(args, {**request, "case": case}, name)
        report["cases"].append({"selection": label, **result})
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"{label}: {result['status']} {result.get('plan_ops', {})} {result.get('error', '')}")
        failed |= result["status"] in ("rejected", "plan_mismatch") and args.target in ("npu", "gpu")
        print(
            "Method              Frame p50 / p95 ms     Host / ORT ms    PSNR   SSIM    ΔMAE"
            + ("   mask IoU / MAE" if shadows else "")
        )
        for row in result.get("rows", []):
            f, q = row["frame_ms"], row["quality"]
            mask = row.get("shadow_error")
            scores = f"    {mask['min_soft_iou']:.3f} / {mask['max_shadow_mae']:.3f}" if mask else ""
            print(
                f"{row['method']:20} {f['p50']:6.2f} / {f['p95']:6.2f}   "
                f"{row['build_ms']['p50']:6.2f} / {row['infer_ms']['p50']:5.2f}   "
                f"{q['min_psnr']:5.2f}   {q['min_ssim']:.4f}   {q['max_delta_mae']:.2f}{scores}",
                flush=True,
            )
    # Capture step 1 (first light cutoff) from Vela, then run the same tensor
    # once on the reference CPU for the browser. No model creation in frame_ms.
    sample = args.out / f"{model.stem}-cpu.bin"
    sample.replace(model.with_suffix(".bin"))
    values = np.fromfile(model.with_suffix(".bin"), dtype=np.float16).reshape(data["shape"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    reference = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    output = reference.run(None, {"input": values})[0]
    if not np.isfinite(output).all():
        raise ValueError("non-finite CPU projection")
    output.tofile(args.out / f"{model.stem}-cpu.raw")
    report["assessment"] = assess(report["cases"])
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    for trial in report["assessment"]["npu_trials"]:
        print(f"{trial['method']}: {trial['verdict']}, frame / best measured control: {trial['frame_ratio']}")
    print(report_path)
    if failed:
        raise SystemExit(
            "A required provider rejected the projection or did not place it on the requested device."
        )


def main():
    args = arguments()
    build(args)
    request = {
        "runtime": str(runtime_path(args)),
        "plugins": [(k, str(Path(v).resolve())) for k, v in args.plugin],
    }
    inventory = args.out / "devices.json"
    inventory.write_text(json.dumps(request, indent=2))
    report = json.loads(sp.check_output([RUNNER, inventory], text=True))
    report.update(
        host=platform.platform(),
        experiment=args.experiment,
        command=sys.argv,
        reference_ort=ort.__version__,
        cases=[],
    )
    print(json.dumps(report["devices"], indent=2), flush=True)
    report_path = args.out / "report.json"
    report_path.write_text(json.dumps(report, indent=2))
    if args.experiment == "devices":
        return
    if not any(d["provider"] == "CPUExecutionProvider" for d in report["devices"]):
        raise SystemExit("No CPU reference endpoint. Use ONNX Runtime >= 1.23 or omit --runtime.")
    targets = list(selections(args, report["devices"]))
    if args.reverse:
        targets.reverse()
    if len(targets) == 1 and args.target in ("gpu", "npu"):
        raise SystemExit(f"No matching {args.target.upper()} endpoint. Check --runtime, --ep or --plugin.")
    if len(targets) == 1 and args.target != "cpu":
        print("No matching accelerator. CPU only.")
    if args.experiment in ("lights", "morph", "shadows"):
        return render(args, request, targets, report, report_path)
    failed = False
    print(
        "Model / selection                          p50 ms /   p95 ms  (inference; GPU round trips separately at p50)"
    )
    for workload, controls in workloads(args):
        # Compare every precision and provider to the same unquantized FP32 CPU output.
        fp32, _ = workload.export(args.out, "fp32")
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        session = ort.InferenceSession(str(fp32), options, providers=["CPUExecutionProvider"])
        reference = session.run(None, {"input": workload.data})[0].ravel()
        del session
        for precision in args.precision:
            model, dtype = (fp32, np.float32) if precision == "fp32" else workload.export(args.out, precision)
            for label, selection in targets:
                name = f"{model.stem}-{label}"
                case = {
                    "model": model.name,
                    "input": model.with_suffix(".bin").name,
                    "output": f"{name}.raw",
                    "selection": selection,
                    "samples": args.samples,
                    "warmup": args.warmup,
                    "threads": args.threads,
                    "staging": args.staging,
                }
                row = {"name": name, "selection": label, "precision": precision, "model": workload.name}
                row.update(
                    run_case(args, {**request, "case": case}, name, workload, dtype, reference, controls)
                )
                if row["status"] in ("rejected", "plan_mismatch"):
                    print(f"{name}: {row.get('error', 'plan excludes requested device')}", file=sys.stderr)
                    failed |= args.target in ("gpu", "npu")
                report["cases"].append(row)
                report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report_path)
    if failed:
        raise SystemExit("A required run failed. See report and logs.")


if __name__ == "__main__":
    main()
