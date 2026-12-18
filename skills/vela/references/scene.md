# Scene graph, picking & prefabs

```rust
use vela::prelude::*;
let mut scene = Scene::new();
let camera = scene.add("eye").at(0., 0., 5.).with(Camera::perspective(60., 0.1, 100.)).id();
let root = scene.group("rig").id();
let mesh = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xff8800);
scene.child(root, "box")?.with(mesh);
scene.transform_mut(root)?.rotation = Quat::from_rotation_y(0.2);
let mut list = RenderList::new(); // retain per view
list.capture(&mut scene, camera, 640, 360)?;
assert!(Raycaster::from_camera(Vec2::ZERO, &list).and_then(|r| r.intersect_list(&list)).is_some());
```

- RH, +Y↑, camera −Z; rotations rad **but** vertical FOV ∈ (0°,180°); perspective 0 < near < far < ∞. Reverse-Z 1→0. Parent-relative `look_at`; hex sRGB → linear RGB.
- `Object` = scene:slot:generation. `remove` kills subtree. Edit via `transform_mut` / `insert` / `get_mut::<T>`; raw writes bypass tracking. Dirty → `capture`; after sync → `extract` / `extract_many`. Pixel (x,y) from top left → NDC (2x/W−1, 1−2y/H).
- Large coordinates → `spawn_at_world` / `set_world_pos` on roots incl. camera, `scene.rebase_origin(eye_f64, 256.)` before sync. Only `WorldPos` shifts. Hit → `list.world_hit_position(&hit, &scene)`.
- `prefab`: `Prefab::capture(&scene, None)?` → `encode` → `decode_with` (resolve `MeshKey` → `Option<Mesh>`) → `instantiate(&mut dst, None)?`. Persist keys before encoding, custom data in `Props`; rebuild components via returned IDs.
- Custom components → `scene.insert(id, health)?` → `scene.iter::<Health>()` yields `(Object, &Health)`. Removal may move rows; keep `Object`, not row indices.
