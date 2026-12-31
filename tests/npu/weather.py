# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=2", "onnx>=1.18", "onnxruntime>=1.23", "pillow>=11", "scipy>=1.14", "scikit-image>=0.25"]
# ///
"""Weather lab: world fields, optionally followed by view-dependent light transport without GPU readback.

  uv run tests/npu/weather.py --show river
  uv run tests/npu/weather.py --show river --render-height 900 --target npu
  uv run tests/npu/weather.py --show garden --quality high --hz 24
  uv run tests/npu/weather.py --transport --replace-shafts --replace-gtao --target npu --show garden --quality high --hz 24 --maximized --render-height 900
  uv run tests/npu/weather.py --transport --replace-shafts --scene garden --camera-move --rounds 4 --hz 24
  uv run tests/npu/weather.py --transport --field-hz 12 --hz 48 --camera-move --scene garden --rounds 2
  uv run tests/npu/weather.py --show terrain --baked
  uv run tests/npu/weather.py --target npu --quality high --capture --rounds 3 --hz 6 12 24 60 --compare-gpu
  uv run tests/npu/weather.py --trace-ane --scene garden --quality high --hz 30

River opens Garden at water level with animated high-quality mist, light
transport and ambient visibility, maximized at native resolution by default.
N compares stock. J light, K wet ground, U snow/moss, F valley fog, Y leaf shade.
Garden: Z compares the 3D cap with native. 4 restores screen-space GTAO
when using --replace-gtao (world-space visibility, not dynamic contact AO).
X cycles rain/frost/dry in the live demo. The initial state is reproducible in
both modes. --target auto prefers an advertised NPU and falls back to ORT CPU;
--target npu refuses CPU-only plans. Verify physical placement with a profiler.
Only use requests, native runtimes and provider plugins from trusted sources.
"""

import argparse
import json
import struct
import subprocess as sp
import sys
from pathlib import Path
from time import perf_counter

import apple_trace
import lab
import numpy as np
import outdoors
import transport
import weather_model as model
from PIL import Image

SCENES = ("garden", "terrain")
EFFECTS = ("light", "water", "cover", "fog", "shade")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    p.add_argument("--quality", choices=model.PROFILES)
    p.add_argument("--transport", action="store_true", help="live incident lighting and integrated mist")
    p.add_argument("--replace-shafts", action="store_true", help="use transport instead of Garden's CSM rays")
    p.add_argument("--replace-gtao", action="store_true", help="use transport's ambient visibility in Garden")
    p.add_argument("--camera-move", action="store_true", help="Garden flight for benchmarks and tracing")
    p.add_argument("--sun-move", action="store_true", help="animate Garden's sun for live relighting")
    p.add_argument("--target", choices=["auto", "cpu", "npu"], default="auto")
    p.add_argument("--compare-gpu", action="store_true", help="also measure the same ONNX on a GPU endpoint")
    p.add_argument(
        "--trace-ane", action="store_true", help="macOS Instruments: verify NPU vs GPU at first Hz"
    )
    p.add_argument("--method", choices=["hybrid", "vis-prepass"], default="hybrid")
    p.add_argument("--scale", type=int, choices=range(3), default=2)
    p.add_argument("--hz", nargs="+", type=lab.positive)
    p.add_argument(
        "--field-hz", type=lab.positive, help="refresh weather more slowly than live lighting and mist"
    )
    p.add_argument("--out", type=Path, default=lab.BUILD.parent / "npu" / "weather")
    p.add_argument("--ep")
    p.add_argument("--plugin", type=lab.pair, action="append", default=[])
    p.add_argument("--option", type=lab.pair, action="append", default=[])
    p.add_argument("--runtime", type=Path)
    p.add_argument("--samples", type=lab.positive, default=12)
    p.add_argument("--threads", type=lab.positive, default=1)
    p.add_argument("--show", choices=(*SCENES, "river"), help="run the interactive demo or river preset")
    p.add_argument("--maximized", action="store_true", help="maximize the Garden window")
    p.add_argument("--render-height", type=lab.positive, help="Garden 3D height cap, Z for native")
    p.add_argument("--baked", action="store_true", help="use the portable cache for --show")
    p.add_argument("--rounds", type=lab.positive, help="alternate stock, baked and live at each rate")
    p.add_argument("--frames", type=lab.positive, default=180, help="measured frames per round")
    p.add_argument("--capture", action="store_true", help="compare at a fixed pose and isolate each effect")
    p.add_argument("--no-build", action="store_true")
    args = p.parse_args()
    args.river = args.show == "river"
    if args.river:
        args.show = "garden"
        args.transport = args.replace_shafts = args.replace_gtao = args.maximized = True
    args.quality = args.quality or ("high" if args.river else "balanced")
    args.hz = args.hz or ([24] if args.river else [12])
    if args.transport and args.baked:
        p.error("--transport needs a live camera, not --baked")
    if max(args.hz) > 120:
        p.error("update frequency must be 1..120 Hz")
    if args.field_hz and (not args.transport or args.field_hz > min(args.hz)):
        p.error("--field-hz requires --transport and cannot exceed any --hz")
    if args.trace_ane:
        if (
            sys.platform != "darwin"
            or args.target == "cpu"
            or args.ep not in (None, "CoreMLExecutionProvider")
        ):
            p.error("--trace-ane requires macOS, Core ML, and an NPU")
        args.ep = "CoreMLExecutionProvider"
        args.target = "npu"
        args.compare_gpu = True
    if (args.maximized or args.render_height) and args.show != "garden":
        p.error("--maximized and --render-height require --show garden")
    if args.show:
        args.scene = [args.show]
    if args.sun_move and "garden" not in args.scene:
        p.error("--sun-move requires Garden")
    if (args.replace_shafts or args.replace_gtao) and (not args.transport or "garden" not in args.scene):
        option = "--replace-gtao" if args.replace_gtao else "--replace-shafts"
        p.error(f"{option} requires --transport and Garden")
    args.out = args.out.resolve() / args.quality
    if args.transport:
        args.out /= "transport"
    if args.replace_gtao:
        args.out /= "ambient"
    if args.field_hz:
        args.out /= f"split-{args.field_hz}"
    args.out.mkdir(exist_ok=True, parents=True)
    return args


def prepare(args, scene):
    exe = outdoors.example(scene)
    height_path = args.out / f"{scene}-heights.bin"
    sp.run([exe, "--dump-heights", height_path], check=True)
    crowns = None
    if scene == "garden":
        crowns = outdoors.source(args, "canopy")
    side = 512 if scene == "garden" else 1024
    heights = np.fromfile(height_path, dtype="<f4").reshape(side, side)
    return model.weather(scene, args.quality, heights, crowns)


def pack(path, preset, data):
    channels, height, width = data.shape
    expected = {256: 12, 512: 20}
    if height != width or expected.get(width) != channels or not np.isfinite(data).all():
        raise ValueError("invalid weather volume")
    pixels = np.moveaxis(data.reshape(-1, 4, height, width), 1, -1)
    rgba = (model.saturate(pixels) * 255 + 0.5).astype(np.uint8)
    path.write_bytes(struct.pack("<4sII", b"WTH1", preset, width) + rgba.tobytes())


def predict(args, request, devices, scene):
    start = perf_counter()
    job = prepare(args, scene)
    path, dtype = job.export(args.out, "fp16")
    graph = args.out / f"{path.stem}-transport.onnx"
    blockers = None
    side = job.data.shape[-1]
    if args.replace_gtao and scene == "garden":
        geometry = args.out / "occluders.bin"
        sp.run(
            [outdoors.example(scene), "--scale", str(args.scale), "--dump-occluders", geometry], check=True
        )
        blockers = transport.understory(geometry, side)
    optics_ops = transport.export(graph, scene, side, blockers) if args.transport else 0
    result = {"runs": {}, "math_ops_per_update": job.ops + optics_ops}
    if args.field_hz:
        fog = args.out / f"{path.stem}-fog.onnx"
        result["fog_ops"] = transport.export(fog, scene, side, fog_only=True)
        result["relight_ops"] = optics_ops
    result["setup_s"] = perf_counter() - start
    preset = args.scale if scene == "garden" else 3
    pack(args.out / f"{scene}-reference.field", preset, job.truth)
    selected = None
    targets = list(lab.selections(args, devices))
    if args.target == "npu" and len(targets) == 1:
        raise SystemExit("No usable NPU: no matching device")
    if args.compare_gpu:
        gpu = argparse.Namespace(**vars(args))
        gpu.target = "gpu"
        targets.extend((label, ep) for label, ep in lab.selections(gpu, devices) if ep)
    for label, selection in targets:
        stem = f"{path.stem}-{label}"
        case = {
            "model": path.name,
            "input": path.with_suffix(".bin").name,
            "output": stem + ".raw",
            "selection": selection,
            "samples": args.samples,
            "warmup": 3,
            "threads": args.threads,
            "staging": False,
            "weather_preset": preset,
        }
        row = lab.invoke(args, {**request, "case": case}, stem)
        result["runs"][label] = row
        coreml = selection.get("endpoint", {}).get("provider") == "CoreMLExecutionProvider"
        if row["status"] in ("rejected", "plan_mismatch") or (coreml and row["status"] != "measured"):
            print(stem, row["status"], flush=True)
            continue
        values = np.fromfile(args.out / case["output"], dtype=dtype).reshape(job.truth.shape)
        error = np.abs(model.saturate(values.astype(np.float32)) - job.truth)
        row["mae"] = {
            name: float(diff.mean())
            for name, diff in [("light", error[:4]), ("material", error[4:8]), ("fog", error[8:])]
        }
        if not np.isfinite(values).all() or max(row["mae"].values()) > 0.08:
            raise ValueError(f"{stem}: prediction diverged: {row['mae']}")
        print(f"{stem}: {row['inference']} {row['plan_ops']} MAE {row['mae']}", flush=True)
        live = stem + ".json"
        if args.transport:
            if not transport.usable(row, selection):
                continue
            row["transport"] = transport.probe(
                args, scene, {**request, "case": case}, graph, stem, values, blockers
            )
            if not transport.usable(row["transport"], selection):
                continue
            live = f"{stem}-live.json"
            config = {**request, "case": {**case, "transport": graph.name}}
            if args.field_hz:
                row["fog"] = transport.probe(
                    args, scene, {**request, "case": case}, fog, stem, values, fog_only=True
                )
                if not transport.usable(row["fog"], selection):
                    continue
                config["case"]["fog_transport"] = fog.name
            (args.out / live).write_text(json.dumps(config, indent=2))
        if label.startswith("gpu-"):
            result.setdefault("gpu_request", live)
            continue
        if not selection and args.target == "npu":
            continue
        if selected is None or (selection and selected == "cpu"):
            selected = label
            pack(args.out / f"{scene}.field", preset, values.astype(np.float32))
            result["field_request"] = stem + ".json"
            result["request"] = live
    if not selected:
        raise SystemExit("No usable NPU; try --target auto or specify --runtime and --plugin")
    if args.compare_gpu and "gpu_request" not in result:
        raise SystemExit("No usable GPU endpoint for --compare-gpu")
    result["selected"] = selected
    if args.transport:
        result["transport_stream"] = transport.check_stream(args, scene, args.out / result["request"])
    print(f"{scene}: {selected}, setup {result['setup_s']:.2f} s, {result['request']}", flush=True)
    return result


def demo(args, scene, *, replay=False):
    common = [outdoors.example(scene), "--method", args.method]
    if scene == "garden":
        if replay and args.camera_move:
            common.append("--camera-move")
        elif args.river:
            common.extend(["--position", "-1", "-36"])
        if replay and args.sun_move:
            common.append("--sun-move")
        return [*common, "--lights", "0", "--altitude", "0", "--scale", str(args.scale)]
    return [*common, "--size", "1024"]


def climates(args, scene, request):
    """Exercise the same binary pipe and advection controls as the window."""
    source = (args.out / f"{scene}.field").read_bytes()
    winds = (13, -6, 18, 3, 0, 0, 0, 0)
    commands = b"".join(
        struct.pack("<8i2f", *shift, wet, cold)
        for shift, wet, cold in [(winds, 0.89, 0.93), (winds, 0.06, 0.04), ((0,) * 8, model.RAIN, model.COLD)]
    )
    with (args.out / f"{scene}-stream.log").open("w") as log:
        data = sp.check_output([lab.RUNNER, request, "--weather-stream"], input=commands, stderr=log)
    size = len(source) - 12
    selection = json.loads(request.read_text())["case"]["selection"]
    target = selection.get("endpoint", {}).get("kind", "CPU")
    if len(data) != 16 + 4 * (size + 8) or data[:16] != f"{target}1".encode() + source[:12]:
        raise ValueError("weather stream has an invalid target, header or length")
    frames = np.frombuffer(data, dtype=[("ms", "<f8"), ("pixels", "u1", (size,))], offset=16)
    if not np.isfinite(frames["ms"]).all() or np.any(frames["ms"] <= 0):
        raise ValueError("weather stream did not report valid ORT timings")
    initial, frost, dry, reset = frames["pixels"]
    for predicted in [initial, reset]:
        if np.max(abs(predicted.astype(np.int16) - np.frombuffer(source, np.uint8, offset=12))) > 1:
            raise ValueError("inconsistent initial, restored and baked weather")
    fields = {}
    for label, pixels in [("frost", frost), ("dry", dry)]:
        if np.array_equal(pixels, initial):
            raise ValueError(f"{label} failed to change the prediction")
        path = args.out / f"{scene}-{label}.field"
        path.write_bytes(source[:12] + pixels.tobytes())
        fields[label] = ["--weather", path]
    return fields


def live_variants(args, scene, result, hz):
    """Compare different cadences with the same worker, then isolate GPU passes."""
    cadence = ["--weather-hz", str(hz)]
    base = ["--weather-live", args.out / result["request"], *cadence]
    shafts = ["--replace-shafts"] if scene == "garden" and args.replace_shafts else []
    ambient = ["--replace-gtao"] if scene == "garden" and args.replace_gtao else []
    variants = {}
    if args.transport:
        variants[f"fields-{hz}"] = ["--weather-live", args.out / result["field_request"], *cadence]
    if args.field_hz:
        variants[f"live-coupled-{hz}"] = [*base, *ambient, *shafts]
        slow = ["--weather-field-hz", str(args.field_hz)]
        cadence.extend(slow)
        base.extend(slow)
    if ambient and shafts:
        # Compare against fields-only with both screen-space passes enabled.
        variants[f"live-full-{hz}"] = base
    if shafts:
        variants[f"live-csm-{hz}"] = [*base, *ambient]
    if ambient:
        variants[f"live-gtao-{hz}"] = [*base, *shafts]
        variants[f"live-off-{hz}"] = [*base, *shafts, "--no-gtao"]
    variants[f"live-{hz}"] = [*base, *ambient, *shafts]
    if args.compare_gpu:
        gpu = args.out / result["gpu_request"]
        variants[f"live-gpu-{hz}"] = ["--weather-live", gpu, *cadence, *ambient, *shafts]
    return variants


def capture(args, scene, variants, request):
    baked = variants["baked"]
    common = [*demo(args, scene), "--headless", "--no-hud", "--frames", "20"]
    if scene == "garden":
        # Freeze the wind and eagerly upload the same mesh detail in every
        # capture; budgeted streaming can change foliage between restarts.
        common += ["--frozen", "--stream-budget-kb", "0"]
    shots = {"stock": [], "baked": baked, "reference": ["--weather", args.out / f"{scene}-reference.field"]}
    active = "baked"
    if args.transport:
        # Frozen Garden or Terrain's first frame: no wind or pose drift.
        if scene == "terrain":
            common = [*demo(args, scene), "--headless", "--no-hud", "--frames", "1"]
        active = "transport"
        shots[active] = variants[f"live-{args.hz[0]}"]
        if args.replace_shafts and scene == "garden":
            shots["transport-csm"] = variants[f"live-csm-{args.hz[0]}"]
        if args.replace_gtao and scene == "garden":
            shots["gtao"] = variants[f"live-gtao-{args.hz[0]}"]
            shots["without-ao"] = variants[f"live-off-{args.hz[0]}"]
            if args.replace_shafts:
                shots["full"] = variants[f"live-full-{args.hz[0]}"]
    stock_passes = shots.get("gtao", shots[active])
    shots["disabled"] = [*stock_passes, "--weather-off", ",".join(EFFECTS)]
    shots.update(climates(args, scene, request))
    shots.update(
        {
            f"no-{fx}": [*shots[active], "--weather-off", fx]
            for fx in EFFECTS
            if scene == "garden" or fx != "shade"
        }
    )
    images = {}
    for label, flags in shots.items():
        path = args.out / f"{scene}-{label}.ppm"
        sp.run([*common, *flags, "--output", path], stdout=sp.DEVNULL, check=True)
        with Image.open(path) as frame:
            images[label] = np.asarray(frame, dtype=np.float32)
            frame.save(path.with_suffix(".png"))
        path.unlink()
    disabled = outdoors.score(images["stock"], images["disabled"])
    if disabled["ssim"] < 0.99:
        raise ValueError(f"{scene}: disabled weather differs from stock: {disabled}")
    matched = images.get("transport-csm", images[active])
    lighting = images.get("full", images.get("gtao", matched))
    ambient = None
    if "gtao" in images:
        ambient = {}
        for mode, label in [("transport", active), ("off", "without-ao")]:
            delta = images[label] - images["gtao"]
            ambient[f"{mode}_vs_gtao"] = {
                **outdoors.score(images["gtao"], images[label]),
                "rgb_mae": float(np.abs(delta).mean()),
                "rgb_bias": float(delta.mean()),
            }
        if np.array_equal(images[active], images["without-ao"]):
            raise ValueError("ambient layer had no effect")
    changes = {}
    for label, image in images.items():
        if label.startswith("no-"):
            # Disabling mist also restores the CSM shafts. Keep them enabled
            # on both sides of this isolation so only weather fog changes.
            control = matched if label == "no-fog" else images[active]
            delta = np.abs(image - control)
            changes[label] = {"rgb_mae": float(delta.mean()), "pixels": int(np.any(delta > 2, axis=2).sum())}
            if changes[label]["pixels"] == 0:
                raise ValueError(f"{scene}: {label} made no visible difference")
    return {
        "prediction_vs_reference": outdoors.score(images["reference"], images["baked"]),
        "live_vs_gpu_march": outdoors.score(images["baked"], lighting) if args.transport else None,
        "ambient": ambient,
        "replaced_vs_csm": outdoors.score(images["transport-csm"], images[active])
        if "transport-csm" in images
        else None,
        "disabled_vs_stock": disabled,
        "without_effect": changes,
    }


def measure(args, scene, variants):
    results = []
    common = [
        *demo(args, scene, replay=True),
        "--headless",
        "--no-hud",
        "--benchmark",
        "--single",
        "--warmup",
        "30",
        "--frames",
        str(args.frames),
    ]
    for trial in range(args.rounds or 0):
        order = list(variants)
        if trial % 2:
            order.reverse()
        for label in order:
            path = args.out / f"{scene}-{args.method}-{label}-{trial}.json"
            command = [*common, *variants[label], "--json", path]
            with path.with_suffix(".log").open("w") as log:
                sp.run(command, stdout=log, stderr=sp.STDOUT, check=True)
            name = "alpine" if scene == "terrain" else "canopy"
            row = outdoors.benchmark_row(json.loads(path.read_text()), name, args.method)
            results.append({"variant": label, "round": trial, **row})
            cadence = ""
            if label.startswith(("live", "fields-")):
                lines = path.with_suffix(".log").read_text().splitlines()
                stats = json.loads(next(line[9:] for line in lines if line.startswith("Weather: {")))
                if not stats["updates"]:
                    raise RuntimeError("no prediction arrived; increase --frames")
                stats["effective_hz"] = stats["updates"] / stats["active_s"]
                stats["effective_field_hz"] = stats["full_updates"] / stats["active_s"]
                stats["upload_mib_s"] = stats["uploaded_bytes"] / (1024**2 * stats["active_s"])
                if (
                    sum(stats[k] for k in ("full_updates", "relight_updates", "fog_updates"))
                    != stats["updates"]
                ):
                    raise RuntimeError(f"{label}: incorrect update counts")
                if stats["transport"] != (args.transport and label.startswith("live")):
                    raise RuntimeError(f"{label}: unexpected transport mode")
                expected = "GPU" if label.startswith("live-gpu") else args.target.upper()
                if expected != "AUTO" and stats["ort_target"] != expected:
                    raise RuntimeError(f"{expected} benchmark used {stats['ort_target']}")
                results[-1]["weather"] = stats
                cadence = (
                    f", ORT/{stats['ort_target']} {stats['ort_ms_mean']:.2f} ms"
                    f" {stats['effective_hz']:.1f}/{stats['requested_hz']:.0f} Hz"
                    f" (weather {stats['effective_field_hz']:.1f} Hz, {stats['upload_mib_s']:.1f} MiB/s)"
                )
            print(
                f"{scene} {trial} {label}: frame {row['frame_ms_p50']} / {row['frame_ms_p95']}, "
                f"GPU {row['gpu_ms_p50']['total']} ms{cadence}",
                flush=True,
            )
    return results


def main():
    args = arguments()
    if not args.no_build:
        build = ["cargo", "build", "--locked", "--release"]
        sp.run([*build, "-p", "vela-npu"], cwd=lab.ROOT, check=True)
        examples = [arg for scene in args.scene for arg in ["--example", scene]]
        sp.run([*build, "--features", "render-all,neural-outdoors", *examples], cwd=lab.ROOT, check=True)
    request = {
        "runtime": str(lab.runtime_path(args)),
        "plugins": [(k, str(Path(v).resolve())) for k, v in args.plugin],
    }
    inventory = args.out / "devices.json"
    inventory.write_text(json.dumps(request))
    report = json.loads(sp.check_output([lab.RUNNER, inventory], text=True))
    report["config"] = {
        k: getattr(args, k)
        for k in (
            "target",
            "compare_gpu",
            "trace_ane",
            "transport",
            "replace_shafts",
            "replace_gtao",
            "camera_move",
            "sun_move",
            "method",
            "quality",
            "scale",
            "frames",
            "rounds",
            "samples",
            "threads",
            "hz",
            "field_hz",
        )
    }
    for scene in args.scene:
        result = predict(args, request, report["devices"], scene)
        report[scene] = result
        variants = {"stock": [], "baked": ["--weather", args.out / f"{scene}.field"]}
        for hz in args.hz:
            variants.update(live_variants(args, scene, result, hz))
        if args.capture:
            result["images"] = capture(args, scene, variants, args.out / result["field_request"])
        result["benchmarks"] = measure(args, scene, variants)
        if args.trace_ane:
            command = demo(args, scene, replay=True)
            result["traces"] = apple_trace.verify(args.out, scene, command, variants, args.hz[0], args.frames)
        (args.out / "weather.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        if args.show:
            flags = variants["baked" if args.baked else f"live-{args.hz[0]}"]
            window = ["--maximized"] if args.maximized else []
            if args.sun_move:
                window.append("--sun-move")
            if args.render_height:
                window.extend(["--render-height", str(args.render_height)])
            sp.run([*demo(args, scene), *flags, *window], check=True)


if __name__ == "__main__":
    main()
