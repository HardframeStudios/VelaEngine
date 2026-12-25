# Procedural Geometry & Live Scene Updates

`Scene`, `Object`, `Geometry`, `Mesh`, and `RenderList` are base APIs. A chunk can be a group with local meshes and lights — the group carries the world offset and inherited visibility (no special chunk type required).

## Generate a Height Patch

`Geometry::surface(u, v, sample)` emits `(u + 1) × (v + 1)` vertices, normalized UVs, and `2uv` triangles. Winding is `du × dv`. For `+Y` up, advance `u` along `+X` and `v` along `−Z`; for `y = h(x, z)`, the upward normal is `normalize(−∂h/∂x, 1, −∂h/∂z)`.

```rust
use vela::prelude::*;

fn patch(offset: Vec3) -> Result<Geometry, vela::geometry::GeometryError> {
    Geometry::surface(32, 32, |u, v| {
        let x = 16. * u;
        let z = -16. * v;
        let (sx, cx) = ((offset.x + x) * 0.5).sin_cos();
        let (sz, cz) = ((offset.z + z) * 0.5).sin_cos();
        let normal = Vec3::new(-0.5 * cx * cz, 1., 0.5 * sx * sz).normalize();
        Vertex::new(Vec3::new(x, sx * cz, z), normal)
    })
}
```

Sample height and derivative in **world** XZ so adjacent patches match, and store **local** vertex positions. Build geometry before mutating the scene graph:

```rust
let origin = Vec3::new(16., 0., 0.);
let geometry = patch(origin)?;
let root = scene.group("chunk").at(origin.x, origin.y, origin.z).id();
let terrain = scene.child(root, "ground")?.with(Mesh::new(geometry, 0x719451_u32)).id();
```

For arbitrary topology use `Geometry::new(vertices, indices)?.with_uvs(uvs)?` with `Vec<[f32; 2]>` (one UV per vertex), splitting vertices at hard normals and UV seams. Verify UV orientation and `geometry.bounds()` before tuning lights. For large offsets, sample in `f64` and attach a root `WorldPos`.

## Change the Smallest Unit

| Change | API | Consequence |
| --- | --- | --- |
| Move whole chunk | `scene.transform_mut(root)?.position = origin` | Local vertices stay unchanged; resample if pattern must remain world-locked. |
| Replace one surface | `if let Some(m) = scene.get_mut::<Mesh>(terrain) { m.set_geometry(patch(origin)?); }` | Refreshes mesh bounds; keep LOD levels consistent with the new geometry. |
| Repeated parts | Clone `Geometry` into separate meshes, or use `InstancedMesh` | Clones share buffers; separate objects allow independent visibility and picking IDs. |
| Change appearance | `Mesh.material`, `Mesh.material_id`, or `Texture::write_layer` | No vertex rebuild; for per-seed variation bake distinct inputs or use a custom shader. |
| Hide representation | `scene.set_visible(root, false)?` | Descendants inherit visibility (including lights); buffers stay allocated. |
| Retire subtree | `let removed = scene.remove(root)?;` | Returns removed node count; discard all saved descendant `Object` IDs. |

## Replace a Subtree Over Multiple Frames

- Generate immutable geometry with `vela::workers` and tag async results with an input revision to drop stale edits (`parallel_map` is synchronous and returns completed values, not a job handle).
- Assemble under a hidden replacement root while keeping the previous root and its material slots valid. A hidden root alone does not preload GPU buffers (use `ResidencyManager` for demand-driven uploads).
- Between draws, install the matching material table, apply visibility to **each new root** even if display mode did not change, then retire the old subtree. Keep alternatives mutually exclusive and repeat regeneration under an unchanged mode to catch duplicate draws.
- `scene.update_world()` synchronizes transforms and visibility (`RenderList::capture` and `LightingPipeline::render` call it automatically). Picking uses the **captured** list, not subsequent edits — compare `list.stats()`, a known `list.pick(ndc)`, and rendered pixels before and after replacement.
