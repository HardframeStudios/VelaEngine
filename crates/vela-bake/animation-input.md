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

**Export at the original key rate.** For a 24 Hz action keyed on every frame,
send those keys at 24 Hz with `"input_kind":"keys"`. Sampling the editor's
interpolation at a higher rate can bake a different curve into the clip.
Use dense evaluation for additional motion from constraints, simulations or
higher-rate capture. Preserve the capture rate when it is available.

The clip's `rate` always describes the input. The job field `key_rate`, CLI
`--key-rate` and Rust `Options.key_rate` control the output.

| Setting | Behaviour |
|---|---|
| `"auto"` (default) | For dense input, compare nested grids by encoded byte count. Each grid keeps every kth input sample, where k divides the rate numerator and the interval count. Retain at least one Hz. Prefer more samples on a tie. |
| `"source"` | Keep the source grid. |
| Positive integer Hz | Require an exact subgrid, including the last sample. Fail if the rate is incompatible or violates the error limits. |

Set each clip's `input_kind` or Rust `Options.input_kind` to describe the input.

- `"keys"` preserves original keys in Auto without a warning.
- `"samples"` (default) lets Auto compare grids at any input rate.
- `"sparse"` preserves the grid in Auto and warns that the tool missed intermediate motion.

Cuts always keep the input grid. The CLI reports **error against supplied samples**
and their SLERP/linear interpolation, including morphs and attachments.
The validation clock does not establish accuracy against unobserved motion.
Inspect `error_reference`, `source_rate`, `key_rate`, `grids`, `full_checks` and
`warning` in the CLI report or `Baked.frequency` in Rust.

## Surface speed and optional pose reuse

The CLI reports `speed_m_s.observed` over decoded vertices at `sample_hz`.
`bound` covers the continuous shortest-arc SLERP and linear grid within
one period. It excludes resets and may be absent, including on RAW or cuts.
These numbers describe clip seconds before instance scale or playback rate.

Reuse is off by default. For a known schedule, build a `Job` from the supplied
samples and the matching static asset. Pass that job and its decoded clip to
`vanim::certify::Verifier::new`. Call `certify(step)` offline for each pair.
Keep proofs in the application with the same archive and skinning path.
They are independent of the V5 payload. Regenerate on changes to either.

During playback, call `BoundClip::can_hold` with the exact step and proof
and an explicit `archive::v5::lod::Reuse`. Supply the active surface ID, current
view, upper scale, pixel budget and any pose modifiers. Elapsed time runs from
the last evaluated pose. On a miss, seek, wrap or rate change, sample normally.
The continuous bound does not certify floating-point roundoff or a different
GPU deformation path.

## Python example

Given an array of authored keys `poses` and a matching prepared rig without morph slots, write one external clip.

```python
import json
from pathlib import Path
import subprocess
import numpy as np

def export(poses, hz, joint):
    x = np.ascontiguousarray(poses, dtype="<f4")
    x.tofile("clip.bin")
    trs = dict(file="clip.bin", offset=0, dtype="f32", shape=list(x.shape))
    clip = dict(name="Motion", input_kind="keys", rate=[hz, 1], trs=trs)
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
