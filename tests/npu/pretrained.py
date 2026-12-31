# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=2", "onnx>=1.18", "onnxruntime>=1.23", "opencv-contrib-python-headless>=4.11,<5", "pillow>=11", "scikit-image>=0.25", "tensorboard>=2.18"]
# ///
"""Compare published restoration models on real Hybrid captures.

  uv run tests/npu/pretrained.py --download --target auto
  uv run tests/npu/pretrained.py --download --live              # Garden: toggle with L
  uv run tests/npu/pretrained.py --download --live --baked      # one LUT, no frame readback
  uv run tests/npu/pretrained.py --download --rounds 3 --frames 120
  uv run tests/npu/pretrained.py --target npu --models fsrcnn-small sci-easy --samples 24

Download is opt-in. Cache files are SHA-256 pinned; weights are not bundled.
The provider request and logs are saved alongside each result for profiling.
Staging includes fences and a complete GPU -> host -> GPU tensor round trip,
not color conversion, final compositing or scene rendering. No zero-copy claim.
"""

import argparse
import json
import subprocess as sp
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import lab
import live_sci
import models
import numpy as np
import zoo_models as zoo
from PIL import Image

SCENES = ("overdraw-foliage", "pbr-materials", "virtual-terrain", "many-lights")
# One native size for all scale factors; both 2x and 3x have exact pixel grids.
SIZE = (1152, 648)


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", choices=["cpu", "auto", "npu"], default="auto")
    p.add_argument("--models", nargs="+", choices=zoo.CATALOG)
    p.add_argument("--live", action="store_true", help="open Garden with one SCI model; L bypasses it")
    p.add_argument("--baked", action="store_true", help="use a static SCI color table in the live demo")
    p.add_argument("--rounds", type=lab.positive, help="compare stock, GPU, LUT, sync and async in Garden")
    p.add_argument("--frames", type=lab.positive, help="interactive limit or timed frames per round")
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    p.add_argument("--download", action="store_true", help="fetch missing pinned checkpoints")
    p.add_argument("--weights", type=Path, default=lab.BUILD.parent / "npu" / "weights")
    p.add_argument("--out", type=Path, default=lab.BUILD.parent / "npu" / "pretrained")
    p.add_argument("--samples", type=lab.positive, default=12)
    p.add_argument("--threads", type=lab.positive, default=1)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--ep", help="exact provider name")
    p.add_argument("--plugin", type=lab.pair, action="append", default=[])
    p.add_argument("--option", type=lab.pair, action="append", default=[])
    p.add_argument("--no-build", action="store_true")
    args = p.parse_args()
    if args.baked and not args.live:
        p.error("--baked requires --live")
    if args.live or args.rounds:
        args.models = args.models or ["sci-easy"]
        if len(args.models) != 1 or zoo.CATALOG[args.models[0]].scale != 1:
            p.error("--live/--rounds require one SCI model")
        if args.rounds and args.frames and args.frames < 16:
            p.error("benchmark requires at least 16 frames")
        args.scenes = []
    else:
        args.models = args.models or list(zoo.CATALOG)
        if args.frames:
            p.error("--frames requires --rounds or --live")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def capture(args, scene, scale):
    garden = scene == "garden"
    exe = "garden" if garden else "render_methods"
    frame = args.out / f"{scene}-native-{scale}.ppm"
    w, h = (size // scale for size in SIZE)
    options = (
        ["--altitude", "0", "--lights", "0", "--no-hud", "--frozen"]
        if garden
        else ["--scenario", scene, "--res", f"{w}x{h}"]
    )
    sp.run(
        [
            lab.BUILD / "examples" / (exe + lab.EXE),
            "--headless",
            "--method",
            "hybrid",
            *options,
            "--frames",
            "24",
            "--output",
            frame,
        ],
        check=True,
        stdout=sp.DEVNULL,
    )
    with Image.open(frame) as image:
        image.save(frame.with_suffix(".png"))
        result = np.array(image.convert("RGB"), dtype=np.float32) / 255
    frame.unlink()
    return result


def save(path, image):
    Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def run(args, request, targets, name, data, src, timed):
    model = args.out / f"{name}.onnx"
    model.write_bytes(zoo.export(name.split("_")[0], data, src.shape))
    src.astype(np.float16).tofile(model.with_suffix(".bin"))
    runs, selected, output, cpu = {}, None, None, None
    for label, selection in targets:
        stem = f"{name}-{label}"
        case = {
            "model": model.name,
            "input": model.with_suffix(".bin").name,
            "output": stem + ".raw",
            "selection": selection,
            "samples": args.samples if timed else 1,
            "warmup": 3 if timed else 0,
            "threads": args.threads,
            "staging": timed and bool(selection),
        }
        row = lab.invoke(args, {**request, "case": case}, stem)
        runs[label] = row
        if row["status"] in ("rejected", "plan_mismatch"):
            print(stem, row["status"], row.get("error", "")[-140:], flush=True)
            continue
        values = np.fromfile(args.out / case["output"], dtype=np.float16).astype(np.float32)
        values = values.reshape(-1, *src.shape[-2:])
        if not np.isfinite(values).all():
            raise ValueError(f"{stem}: non-finite output")
        if not selection:
            cpu = values
        else:
            row["mae_vs_cpu"] = float(np.mean(abs(values - cpu)))
            if row["mae_vs_cpu"] > 0.01:
                raise ValueError(f"{stem}: accelerator disagrees with CPU")
        if timed:
            latency = row["inference"]["p50_ms"]
            bridge = row["staging"]
            staged = bridge["staged"]["round_trip"]["p50_ms"] if bridge else None
            print(f"{stem}: {latency:.3f} ms, staged {staged}, {row['status']} {row['plan_ops']}", flush=True)
        if (
            selection
            and selection["endpoint"]["provider"] == "CoreMLExecutionProvider"
            and row["status"] != "measured"
        ):
            continue
        if selected is None or (selected == "cpu" and selection):
            selected, output = label, values
    result = {"selected": selected, "runs": runs, "shape": list(src.shape)}
    if args.target == "npu" and selected == "cpu":
        result["selected"] = None
        output = None
    return result, output


def bake(args, request, targets, name, data):
    # Three 3x3 layers see a 7x7 patch. Isolate each RGB knot in a flat patch,
    # evaluate all 4096 in one call and keep only the uncontaminated centres.
    n, patch = 16, 7
    atlas = np.indices((n, n, n), dtype=np.float32)[::-1].reshape(1, 3, 64, 64) / (n - 1)
    atlas = atlas.repeat(patch, axis=2).repeat(patch, axis=3)
    report, light = run(args, request, targets, f"{name}_lut", data, atlas, False)
    if light is not None:
        centres = light[:, patch // 2 :: patch, patch // 2 :: patch]
        table = np.ones((n**3, 4), dtype="<f2")
        table[:, :3] = centres.reshape(3, -1).T
        (args.out / f"{name}.lut").write_bytes(b"SCL1" + table.tobytes())
    return report


def upscale(args, request, targets, name, data, scene, frames, timed):
    scale = zoo.CATALOG[name].scale
    truth, small = frames[1], frames[scale]
    ycc = cv.cvtColor(small, cv.COLOR_RGB2YCrCb)
    result, packed = run(args, request, targets, f"{name}_{scene}", data, ycc[None, None, :, :, 0], timed)
    if packed is not None:
        rgb = cv.resize(ycc, SIZE, interpolation=cv.INTER_CUBIC)
        rgb[:, :, 0] = zoo.reconstruct(small, packed, scale)
        rgb = cv.cvtColor(rgb, cv.COLOR_YCrCb2RGB)
        save(args.out / f"{scene}-{name}.png", rgb)
        result["quality"] = models.image_score(truth, rgb)
    return result


def brightness(rgb):
    luma = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    return {
        "median_luma_255": float(np.median(luma) * 255),
        "nearly_black_pct": float(np.mean(luma < 12 / 255) * 100),
        "clipped_white_pct": float(np.mean(luma > 254 / 255) * 100),
    }


def exposure(args, request, targets, name, data, scene, rgb, timed):
    h0, w0 = rgb.shape[:2]
    result, full = {"stock": brightness(rgb)}, None
    for factor in (4,) if args.live and not args.rounds else (1, 4):
        low = cv.resize(rgb, (w0 // factor, h0 // factor), interpolation=cv.INTER_AREA)
        stem = f"{name}_{scene}_{factor}"
        row, light = run(args, request, targets, stem, data, low.transpose(2, 0, 1)[None], timed)
        result[str(factor)] = row
        if light is None:
            continue
        enhanced = zoo.reconstruct(rgb, light, 1)
        row["brightness"] = brightness(enhanced)
        save(args.out / f"{stem}.png", enhanced)
        if factor == 1:
            full = enhanced
        elif full is not None:
            row["vs_full"] = models.image_score(full, enhanced)
        # A separate artistic option, not the raw model. Preserve the sunset
        # and deep blacks rather than forcing a daylight exposure everywhere.
        luma = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        weight = 0.35 * np.clip((0.58 - luma) / 0.42, 0, 1)
        mixed = rgb + weight[:, :, None] * (enhanced - rgb)
        row["mix"] = brightness(mixed)
        save(args.out / f"{stem}-mix.png", mixed)
    return result


def main():
    args = arguments()
    cv.setNumThreads(1)
    weights = {}
    checks = {}
    for name in args.models:
        spec = zoo.CATALOG[name]
        data = spec.read(args.weights, args.download)
        weights[name] = data
        checks[name] = {**asdict(spec), "max_export_error": zoo.verify(name, data, args.weights)}
        print(f"{name}: original vs split FP32 max error {checks[name]['max_export_error']:.6g}", flush=True)
    if not args.no_build:
        sp.run(
            ["cargo", "build", "--release", "--locked", "-p", "vela-npu", "--features", "staging"],
            cwd=lab.ROOT,
            check=True,
        )
        sp.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--features",
                "render-all,neural-outdoors",
                "--example",
                "render_methods",
                "--example",
                "garden",
            ],
            cwd=lab.ROOT,
            check=True,
        )
    request = {
        "runtime": str(lab.runtime_path(args)),
        "plugins": [(k, str(Path(v).resolve())) for k, v in args.plugin],
    }
    devices = args.out / "devices.json"
    devices.write_text(json.dumps(request))
    report = json.loads(sp.check_output([lab.RUNNER, devices], text=True))
    targets = list(lab.selections(args, report["devices"]))
    if args.target == "npu" and len(targets) == 1:
        raise SystemExit("No matching NPU. Use --target auto for CPU fallback.")
    report.update(
        checkpoints=checks, samples=args.samples, threads=args.threads, target=args.target, scenes={}
    )
    scales = {zoo.CATALOG[name].scale for name in weights}
    scenes = (["garden"] if 1 in scales else []) + args.scenes
    failed = []
    for scene in scenes:
        garden = scene == "garden"
        frames = {s: capture(args, scene, s) for s in sorted({1} if garden else scales | {1})}
        rows = report["scenes"][scene] = {}
        for scale, frame in frames.items():
            if scale == 1:
                continue
            for label, mode in [
                ("bilinear", cv.INTER_LINEAR),
                ("bicubic", cv.INTER_CUBIC),
                ("lanczos", cv.INTER_LANCZOS4),
            ]:
                control = cv.resize(frame, SIZE, interpolation=mode)
                save(args.out / f"{scene}-{label}-{scale}.png", control)
                rows[f"{label}-{scale}"] = models.image_score(frames[1], control)
        for name, data in weights.items():
            if zoo.CATALOG[name].scale == 1:
                row = exposure(args, request, targets, name, data, scene, frames[1], garden)
                results = [row[str(factor)] for factor in (1, 4) if str(factor) in row]
                if garden:
                    (args.out / f"{name}.sci").write_bytes(zoo.sci_kernels(data))
                    if args.rounds or args.baked:
                        row["lut"] = bake(args, request, targets, name, data)
                        results.append(row["lut"])
            elif garden:
                continue
            else:
                row = upscale(args, request, targets, name, data, scene, frames, scene == args.scenes[0])
                results = [row]
            if any(item["selected"] is None for item in results):
                failed.append((scene, name))
            rows[name] = row
            (args.out / "pretrained.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"{scene} finished", flush=True)
    if failed:
        raise SystemExit(f"No usable endpoint: {failed}; see pretrained.json")
    if args.rounds or args.live:
        name = args.models[0]
        live_sci.run(args, name, report["scenes"]["garden"][name]["4"])


if __name__ == "__main__":
    main()
