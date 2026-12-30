# Scene, Transforms, Cameras, Picking & Prefabs

`use vela::prelude::*;` (`use vela::view::Projection;` to match variants). Base except `prefab`.
**Gotchas:** `world_matrix(id) -> Option<Affine3A>` is `None` and `is_visible(id)` is `false` until `scene.update_world()` (use `local_visibility(id)?` for the local flag). Do not edit transforms between `capture_view` and `render_captured`. Store `Object` handles, not dense indices.

## Math & Public Structs

```rust
Transform { pub position: Vec3, pub rotation: Quat, pub scale: Vec3 }
// Transform: IDENTITY, from_xyz, from_position, from_rotation, from_scale, from_position_rotation,
//            look_at(target, up) [2 args], affine()
// Builder:   at(x, y, z), at_position(Vec3), transform(Transform), scale(Vec3), rotate(Quat),
//            look_at(target) [1 arg, implicit +Y up], with(comp), local() -> Option<&mut Transform>, id() -> Object

Camera { pub projection: Projection, pub near: f32, pub far: f32, pub layers: u32, pub lod_pixels: f32 }
// Default: Perspective { fov: 55. }, near: 0.05, far: 1000., layers: u32::MAX, lod_pixels: 1.
// Projection::{ Perspective { fov }, Orthographic { height }, OrthographicOffCenter { left, right, top, bottom } }
// Reverse-Z perspective (RH, cam -Z, fov = vertical deg):
//   y = 1 / tan(fov.to_radians() * 0.5)
//   P = cols([y/aspect,0,0,0], [0,y,0,0], [0,0,n/(f-n),-1], [0,0,n*f/(f-n),0])  // near→1, far→0

// RenderList fields: clip: Mat4 (jittered in effects hook), view: Affine3A, projection: Mat4,
//   near, far, eye: Vec3, parallel: Option<Vec3>, lod_pixels, mesh_fade, lod_rows,
//   count_visible_spheres (opt-in CPU per-sphere stats), objects, rows, instances, batches, clusters, lod_fade, stats, extract_ms
```

```rust
let mut scene = Scene::new();
let cam = scene.add("cam").at(0., 2., 6.).look_at(Vec3::ZERO)
    .with(Camera::perspective(55., 0.1, 200.)).id();
let rig = scene.add("rig").at(0., 1., 0.).id();
let node = scene.child(rig, "box")?.with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xcccccc_u32)).id();
scene.transform_mut(node)?.position.y += 0.5; // marks subtree dirty
scene.update_world();
let mut list = RenderList::default();
list.extract(&scene, cam, 640, 360)?; // or list.extract_at(&scene, cam, world_affine, w, h)?
let hit = list.pick(Vec2::ZERO); // NDC [-1,1]^2 (+Y up); picks Mesh + InstancedMesh tris
// Map RenderList draw row back to InstancedMesh transform index (or read GPU-quantized UV phase):
// let local_idx = list.local_instance_index(hit.instance); let uv_phase = list.uv_phase_at(hit.instance as usize);
// Zero-alloc nearest-only scene query returning mesh-local Hit::instance:
// let nearest = Raycaster::new(origin, dir).intersect_scene_nearest(&scene);
```

- **Hierarchy & layers:** `set_parent(child, Option<parent>)` preserves local TRS; `set_visible(id, bool)` inherits; `remove(id)` is recursive; `scene.group(name)`, `scene.get_object_by_name(name)`, `scene.traverse(root, |id| ...)`; `slot_visible_world(id)` is the unchecked fast path after sync. Visible iff `cam.layers & mesh.layers != 0` (default `Mesh.layers = 1`); shadows ignore the camera's layers (`shadow_layers` in [`lighting.md`](lighting.md)).
- **`Prefab` (`prefab`):** `Prefab::capture(&scene, root: Option<Object>) -> Result<Self, Error>`, `prefab.instantiate(&mut scene, parent: Option<Object>) -> Result<Vec<Object>, Error>`, `prefab.level() -> Result<Scene, Error>`, `prefab.validate()`, `prefab.encode() -> Result<Vec<u8>, Error>`, `Prefab::decode(&bytes)`, `Prefab::decode_with(&bytes, resolve)` (requires `MeshKey` for encoded meshes). Custom runtime components are **not** reflected — store app state in `Props`.
- **`WorldPos` (`large_world`):** `WorldPos(pub [f64; 3])` world coordinates eliminate `f32` jitter.
  - `scene.spawn_at_world(name, world_pos)`, `scene.set_world_pos(id, world_pos)`, `scene.world_pos(id) -> Option<[f64; 3]>`.
  - `scene.rebase_origin(anchor: [f64; 3], quantum: f64) -> bool` (dead band `<= quantum * 0.6` avoids oscillation). It moves what `scene.is_anchored(id)` says: roots with a `WorldPos` and all below them, and the `target` of `DirectionalLight`/`SpotLight` there. `AudioScene` hears no motion in it.
  - `WorldPos` anchors must be scene roots (parenting returns `SceneError::ParentedAnchor`). Use `list.world_hit_position(&hit, &scene)` for double-precision pick results.
