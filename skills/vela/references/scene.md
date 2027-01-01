# Scene, views and picking

```rust
use vela::prelude::*;

let mut scene = Scene::new();
let camera = scene.add("camera").at(0., 2., 6.).look_at(Vec3::new(0., 1.5, 0.))
    .with(Camera::perspective(55., 0.1, 200.)).id();
let rig = scene.add("rig").at(0., 1., 0.).id();
let mesh = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xcccccc_u32);
let node = scene.child(rig, "box")?.with(mesh).id();
scene.transform_mut(node)?.position.y += 0.5;
let mut list = RenderList::default();
list.capture(&mut scene, camera, 640, 360)?;
let hit = list.pick(Vec2::ZERO); // center of the screen, aimed at the moved box
```

## Objects and transforms

- Store `Object` handles, not slots or dense rows. Use `scene.insert(id, component)?`, `get::<T>(id)`, `get_mut::<T>(id)`, `take::<T>(id)` and `iter::<T>()` (`(Object, &T)`). Components must be `Send + Sync + 'static`.
- `Transform` is local `position: Vec3`, `rotation: Quat`, `scale: Vec3`. `set_parent(child, Some(parent))?` keeps local TRS, not world pose. `traverse(root, visit)?` walks the subtree; `remove(root)?` removes it recursively.
- `set_visible(id, flag)?` affects descendants; `local_visibility(id)?` reads only that node. Call `scene.update_world()` after edits. `world_matrix` returns `None` and `is_visible` returns `false` for dirty or invalid nodes. Slot accessors skip generation checks: use only live component IDs from a clean scene.

## Extraction

- `capture` synchronizes transforms; `list.extract(&scene, camera, w, h)?` requires a clean scene, camera component and nonzero viewport. Reuse lists. For multiple cameras use `RenderList::extract_many(&scene, &mut [(&mut list, camera, w, h), …])?` after one sync.
- Camera and mesh layers must intersect (defaults `u32::MAX` and `1`). `Camera::lod_pixels` defaults to `1.0`; `0` selects original meshes. `list.pick(ndc)` returns the nearest `Option<Hit>` in the extracted view. `Raycaster::from_camera(ndc, &list)` starts with all layers; `set_from_camera(ndc, &scene, camera, aspect)?` copies camera layers.

## Persistence and large worlds

- `prefab`: `Prefab::capture(&scene, Some(root))?` or `None` for the scene. `instantiate(&mut scene, parent)?` returns document-index → `Object`; `level()?` creates a scene. Encode mesh prototypes by `vela::prefab::MeshKey`; resolve with `Prefab::decode_with(&bytes, |key| … /* Option<Mesh> */)?`. Store custom state in `Props(Vec<u8>)`; arbitrary components are not serialized.
- `scene.spawn_at_world(name, [x,y,z]).id()` creates a root with `WorldPos([f64; 3])`. Use `set_world_pos(id, coords)?` and `world_pos(id)`. Parenting an anchor fails with `ParentedAnchor`.
- `scene.rebase_origin(anchor, quantum)` snaps per axis beyond `0.6 * quantum`. Anchored roots and the world-space targets of spot lights shift; ordinary local roots do not. The target of a directional light shifts only with an anchored light (`scene.is_anchored(id)`), so a sun keeps its direction. Re-extract before `list.world_hit_position(&hit, &scene)`.
