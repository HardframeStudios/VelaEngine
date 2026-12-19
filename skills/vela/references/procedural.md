# Procedural geometry and live Scene updates

`Scene`, `Object`, `Geometry`, `Mesh` and `RenderList` are base APIs. A chunk can be a group with local meshes and lights. The group carries the world offset and inherited visibility; Vela doesn't require a chunk type.

## Generate a height patch

`Geometry::surface(u, v, sample)` emits `(u+1) × (v+1)` vertices, normalized UVs and `2uv` triangles. Winding is `du × dv`. For +Y up, let `u` advance along +X and `v` along −Z. For `y = h(x,z)`, the upward normal is `normalize(−∂h/∂x, 1, −∂h/∂z)`.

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

Sample height and derivative in **world** XZ so adjacent patches agree. Store **local** vertex positions. In an existing `scene`, build geometry before mutating the graph:

```rust
let origin = Vec3::new(16., 0., 0.);
let geometry = patch(origin)?;
let root = scene.group("chunk").at(origin.x, origin.y, origin.z).id();
let terrain = scene.child(root, "ground")?.with(Mesh::new(geometry, 0x719451)).id();
```

For arbitrary topology use `Geometry::new(vertices, indices)?.with_uvs(uvs)?` with `Vec<[f32; 2]>` and one UV per vertex. Split vertices at hard normals and UV seams. Check [UV orientation](coordinates.md) and `geometry.bounds()` before tuning lights. For very large offsets, sample in higher precision and use a root [WorldPos](scene.md).

## Change the smallest unit

| Change | API | Consequence |
| --- | --- | --- |
| Move the whole chunk | `scene.transform_mut(root)?.position = origin` | Local vertices stay unchanged; resample if the pattern must stay world-locked. |
| Replace one surface | `if let Some(m) = scene.get_mut::<Mesh>(terrain) { m.set_geometry(patch(origin)?); }` | Refreshes mesh bounds. Keep [LOD](geometry.md) levels consistent with the new geometry. |
| Repeated identical parts | Clone `Geometry` into independent meshes, or use `InstancedMesh` | Clones share buffers. Separate objects allow independent visibility and picking identities. |
| Change appearance | `Mesh.material`, `Mesh.material_id` or [texture layers](material-arrays.md) | No need to rebuild vertices. For per-seed variation bake distinct inputs or use a [shader](shaders.md) that consumes the seed. |
| Hide a representation | `scene.set_visible(root, false)?` | Descendants inherit visibility, including [lights](lighting.md). Data remains allocated. |
| Retire a subtree | `let removed = scene.remove(root)?;` | Returns node count. Discard all saved descendant IDs, including selection and light handles. |

## Replace a subtree over multiple frames

- Generate immutable geometry with [workers](core.md); tag asynchronous results with the input revision. Reject late results from obsolete edits. A synchronous `parallel_map` returns completed results, not a job handle.
- Assemble under a hidden replacement root. Keep the previous root and its material slots valid while preparing the new assets. A hidden root alone doesn't preload GPU buffers. For demand-driven uploads see [streaming](streaming.md).
- Between draws, install the matching table, apply visibility to **each new root** even if the display mode hasn't changed, then retire the old subtree. Keep alternatives mutually exclusive. Repeat regeneration with an unchanged mode to catch duplicate draws.
- `scene.update_world()` synchronizes transforms and visibility. `RenderList::capture` and `LightingPipeline::render` do this automatically. Picking uses the **captured** list, not later edits. Compare `list.stats()`, a known `list.pick(ndc)` and [pixels](capture.md) before and after replacement.
