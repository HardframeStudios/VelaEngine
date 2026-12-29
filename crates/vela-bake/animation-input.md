# Dense animation input, version 1

Enable the `vanim` feature of `vela-bake`. The offline tool accepts a UTF-8 job and contiguous binary arrays. Only the resulting `.vanim` goes into the application.

```sh
vela-bake animation --input scene.json --output motion.vanim
```

The same Rust entry point is `vela_bake::vanim::input::Scene::read("scene.json")?.bake(Layout::Bundle)?`. Use `Scene::parse(json, directory)` when the descriptor is in memory. Inspect `Output.bytes` and `Output.clips`. The CLI prints JSON with maximum and RMS errors in millimetres, constant channels, protected joints and omissions.

- `--layout bundle` includes the rig, meshes and clips in one archive. This is the default.
- `--layout rig` takes `clips: []` and writes the shared static asset.
- `--layout clips` writes one or more clips for an external rig. Keep the matching static asset for playback.
- `--max-surface-mm` overrides the job tolerance. `--block-seconds` (0.5 to 2) rounds to whole intervals per clip. The corresponding library call is `scene.bake_with_blocks(layout, Some(seconds))`.

### Choosing the key rate

The clip's `rate` always describes the input. The job field `key_rate`, CLI
`--key-rate` and Rust `Options.key_rate` control the output.

| Setting | Behaviour |
|---|---|
| `"auto"` (default) | For dense input, compare nested grids by encoded byte count. Each grid keeps every kth input sample, where k divides the rate numerator and the interval count. Retain at least one Hz. Prefer more samples on a tie. |
| `"source"` | Keep the source grid. |
| Positive integer Hz | Require an exact subgrid, including the last sample. Fail if the rate is incompatible or violates the error limits. |

Clips with cuts retain their original grid. Auto also keeps inputs below 240 Hz
and reports a warning because the poses between samples are unknown. All modes
validate against the original dense motion, including morphs and attachments.
Inspect `source_rate`, `key_rate`, `grids`, `full_checks` and `warning` in the
CLI report or `Baked.frequency` in Rust. Keep the dense input for subsequent bakes.

## Python example

Given an evaluated array `poses` and a matching prepared rig without morph slots, write one external clip. Use a sample rate that captures motion **between** authored keys.

```python
import json
from pathlib import Path
import subprocess
import numpy as np

def export(poses, hz, joint):
    x = np.ascontiguousarray(poses, dtype="<f4")
    x.tofile("clip.bin")
    trs = dict(file="clip.bin", offset=0, dtype="f32", shape=list(x.shape))
    clip = dict(name="Motion", rate=[hz, 1], trs=trs)
    job = dict(version=1, rig_asset="rig.vanim", clips=[clip], arms=[[joint, 0.45]])
    Path("scene.json").write_text(json.dumps(job), encoding="utf-8")
    return json.loads(subprocess.check_output([
        "vela-bake", "animation", "--input", "scene.json",
        "--layout", "clips", "--output", "motion.vanim"
    ]))
```

## Job schema

All array descriptors have `file` (a child file relative to the job), `offset` (aligned byte position), `dtype` and `shape`. Use little-endian C order with no stride. Indices start at zero. Matrices occupy 16 floats in column-major order. Supply finite values, metres and local TRS in the order Tx Ty Tz Qx Qy Qz Qw Sx Sy Sz. Supply unit quaternions. Evaluate constraints and animation layers before converting axes, units and quaternion order once.

| Field | Contents |
|---|---|
| `version` | 1 |
| `rig_asset` | Prepared static V5 with geometry. Alternatively supply the next three fields. |
| `rig` | `names` string list of length J, `parents` i32[J] (−1 or an earlier joint), `rest` f32[J,10]. For W morphs give `morph_names` and `rest_weights` f32[W]. |
| `skins[]` | `joints` u32[K] and `inverse_bind` f32[K,16]. Optional for unskinned meshes. |
| `meshes[]` | `node`, `position` and `normal` f32[V,3], triangle `indices` u32[I]. For a non-null `skin` index supply palette `joints` u16[V,4] and `weights` f32[V,4]. |
| Optional mesh data | `uv` f32[V,2], `morph_position` and `morph_normal` deltas f32[M,V,3] mapped from `weight_offset` (default 0). `material` contains name, base_color[4], roughness, metalness, emissive[3], double_sided. |
| `clips[]` | `name`, reduced rational `rate` [P,Q] in Hz, `trs` f32[N,J,10], `weights` f32[N,W] required when W > 0. Optional `loop` requires matching endpoints. Optional `cuts` are ordered first-frame indices after edits. |

If the source contains affine matrices, include `rig.rest_matrices` f32[J,16] and `clips[i].matrices` f32[N,J,16] before decomposition. Compute local matrices from evaluated parent and child world matrices. Any component differing from reconstructed TRS by more than `2e-5 * max(1, abs(source))` fails with the index. TRS alone cannot reveal an earlier loss of shear.

Optional job fields follow `vanim::Options::default()`. Set `max_surface_mm`, `rms_surface_mm`, `validation_hz`, `intervals`, `protected` (joint indices), `arm_m`, `arms` (pairs of joint index and length in local metres), `protected_mm` or `protected_rms_mm`. Each arm override protects the joint and its ancestors. Validate the final motion against the evaluated source. The reported compression error is relative to interpolation of the supplied samples.
