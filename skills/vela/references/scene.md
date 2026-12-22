# Scene, Transforms, Cameras, Picking & Prefabs

`use vela::prelude::*;` (`use vela::view::Projection;` to match variants). Base except `prefab`.
**Gotchas:** `world_matrix(id) -> Option<Affine3A>` is `None` and `is_visible(id)` is `false` until `scene.update_world()` (use `local_visibility(id)?` for local flag). Never edit transforms between `capture_view` and `render_captured`. Keep `Object` handles, never indices.

## Math & Public Structs

```rust
Transform { pub position: Vec3, pub rotation: Quat, pub scale: Vec3 } // IDENTITY, from_xyz, from_position, from_rotation, from_scale, from_position_rotation, look_at(t, up), affine(); Builder: at, at_position, transform
Camera { pub projection: Projection, pub near: f32, pub far: f32, pub layers: u32, pub lod_pixels: f32 }
// Default: Perspective { fov: 55. }, near: 0.05, far: 1000., layers: u32::MAX, lod_pixels: 1.
// Projection::{ Perspective { fov }, Orthographic { height }, OrthographicOffCenter { left, right, top, bottom } }
// Reverse-Z perspective (RH, cam -Z, fov = vertical deg):
//   y = 1 / tan(fov.to_radians() * 0.5)
//   P = cols([y/aspect,0,0,0], [0,y,0,0], [0,0,n/(f-n),-1], [0,0,n*f/(f-n),0])  // near→1, far→0
// RenderList fields: clip: Mat4 (jittered in effects hook), view: Affine3A, projection: Mat4,
//                    near, far, eye: Vec3, parallel: Option<Vec3>, objects, rows, instances, batches, clusters, lod_fade
```

```rust
let mut scene = Scene::new();
let cam = scene.add("cam").at(0., 2., 6.).look_at(Vec3::ZERO)
    .with(Camera::perspective(55., 0.1, 200.)).id();
let rig = scene.add("rig").at(0., 1., 0.).id();
let node = scene.child(rig, "box")?.with(Mesh::new(Geometry::box_geometry(1.,1.,1.)?, 0xcccccc)).id();
scene.transform_mut(node)?.position.y += 0.5; // marks subtree dirty
scene.update_world();
let mut list = RenderList::default();
list.extract(&scene, cam, 640, 360)?;
let hit = list.pick(Vec2::ZERO); // NDC [-1,1]^2 (+Y up); picks Mesh + InstancedMesh tris
```

- **Hierarchy & layers:** `set_parent(child, Option<parent>)` preserves local TRS; `set_visible(id, bool)` inherits; `remove(id)` is recursive; `slot_visible_world(id)` is unchecked fast path after sync. Visible iff `cam.layers & mesh.layers != 0` (default `Mesh.layers = 1`).
- **`Prefab` (`prefab`):** `Prefab::from_scene(&scene, root)?.with_component::<T>().instantiate(&mut scene)?`.
- **`WorldPos` (`large_world`):** `DVec3` world coords + `scene.rebase_origin(focus)` eliminates `f32` jitter; `scene.world_position(id) -> Option<DVec3>`. Live replacement → [procedural.md](procedural.md).
