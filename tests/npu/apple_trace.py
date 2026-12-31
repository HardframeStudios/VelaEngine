"""Optional Apple Instruments hardware check for the live weather lab.

The Core ML plan is a scheduling hint. Count only actual prediction intervals
attributable to the child that produced the displayed maps, not compile/load
intervals, device-wide activity, or Metal commands from the renderer.
"""

import json
import re
import statistics
import subprocess as sp
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def predictions(xml, pid):
    trace = ET.parse(xml)
    if trace.find(".//schema[@name='ane-hw-intervals']") is None:
        raise ValueError(f"missing Neural Engine hardware table: {xml}")
    # Instruments interns strings and repeated values, even across rows.
    ids = {e.get("id"): e for e in trace.iter() if "id" in e.attrib}
    times = []
    for row in trace.iter("row"):
        fields = {e.tag: ids[e.attrib["ref"]] if "ref" in e.attrib else e for e in row}
        label = fields["formatted-label"].get("fmt", "")
        if (
            label.startswith("onnxruntime-")
            and f"-{pid}-" in label
            and label.endswith("AneInference Prediction")
        ):
            times.append((label, int(fields["duration"].text) / 1e6))
    return times


def analyze(folder, target):
    log = (folder / f"{target}.log").read_text()
    stats = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("Weather: {")]
    if len(stats) != 1 or not stats[0]["updates"] or stats[0]["ort_target"] != target:
        raise RuntimeError(f"incomplete {target} replay; check logs in {folder} and increase --frames")
    stats = stats[0]
    plan = re.findall(r"Device Usage: <ML(\w+?)ComputeDevice", log)
    expected = "NeuralEngine" if target == "NPU" else "GPU"
    if set(plan) != {expected}:
        raise RuntimeError(f"expected an all-{expected} Core ML plan, got {plan}: {folder}")
    events = predictions(folder / f"{target}.xml", stats["worker_pid"])
    labels = list(dict.fromkeys(label for label, _ in events))
    times = [duration for _, duration in events]
    # Startup identifies the weather and transport partitions, in that order.
    # Every subsequent weather call must be followed by transport. Relighting
    # skips weather; camera-only work is a separate ray integration graph.
    count = stats["updates"]
    full = stats.get("full_updates", count)
    relight = stats.get("relight_updates", 0)
    fog = stats.get("fog_updates", 0)
    graph_count = 2 if stats.get("transport") else 1
    calls = [full + 1]
    if graph_count == 2:
        calls.extend([full + 1 + relight, fog])
    completed = sum(calls)
    medians = [None, None, None]
    if target == "NPU":
        sequence = [labels.index(label) for label, _ in events]
        done, extra = sequence[:completed], sequence[completed:]
        pending = stats.get("in_flight", 0)
        tail = {None: [], 0: list(range(graph_count)), 1: [1], 2: [2]}[pending]
        valid = (
            full + relight + fog == count
            and done[:graph_count] == list(range(graph_count))
            and [done.count(i) for i in range(len(calls))] == calls
            and (graph_count == 1 or all(done[i + 1 : i + 2] == [1] for i, g in enumerate(done) if g == 0))
            and extra == tail[: len(extra)]
        )
        for index in range(len(calls)):
            samples = [times[i] for i, g in enumerate(done) if i >= graph_count and g == index]
            if samples:
                medians[index] = statistics.median(samples)
    else:
        valid = not times
    if not valid:
        raise RuntimeError(f"{target}: {len(times)} ANE predictions for {count} updates; inspect {folder}")
    return {
        **stats,
        "plan_ops": len(plan),
        "ane_predictions": len(times),
        "ane_by_graph": {label: sum(name == label for name, _ in events) for label in labels},
        "ane_ms_p50_excl_startup": medians[0],
        "ane_transport_ms_p50": medians[1],
        "ane_fog_ms_p50": medians[2],
    }


def verify(out, scene, demo, variants, hz, frames):
    folder = Path(tempfile.mkdtemp(prefix=f"{scene}-instruments-", dir=out))
    result = {"folder": folder.name}
    print(f"Recording Core ML hardware traces: {folder}", flush=True)
    for target, label in [("NPU", f"live-{hz}"), ("GPU", f"live-gpu-{hz}")]:
        trace = folder / f"{target}.trace"
        record = [
            "xcrun",
            "xctrace",
            "record",
            "--template",
            "Core ML",
            "--time-limit",
            "90s",
            "--output",
            trace,
            "--target-stdout",
            folder / f"{target}.log",
            "--launch",
            "--",
        ]
        command = [*demo, *variants[label], "--no-hud", "--headless", "--frames", str(frames)]
        sp.run([*record, *command], check=True)
        query = '/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals"]'
        export = ["xcrun", "xctrace", "export", "--input", trace, "--xpath", query]
        sp.run([*export, "--output", folder / f"{target}.xml"], check=True)
        row = result[target] = analyze(folder, target)
        print(f"{target}: {row['ane_predictions']} ANE predictions, {row['updates']} updates", flush=True)
    (folder / "hardware.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
