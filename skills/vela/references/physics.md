# Physics

Features: `collision` → `physics`/`collision` (`Aabb`, `OrientedBox`, `Sphere`, `Capsule`, `Shape`, `Contact`, mesh); `spatial` → `SpatialWorld`, BVH, raycast, sweeps; `character` → `Character`; `dynamics` → `Body`, `Dynamics`, `Distance`; `gameplay` includes character only. Y-up, right-handed, world-space. Prelude's `Sphere` is cloud `CloudSphere`: import physics `Sphere` explicitly/aliased.

```rust
use vela::prelude::*;
use vela::physics::{Aabb, Capsule, Character, Collider, Filter, Shape, SpatialWorld};

let space = SpatialWorld::new(vec![Collider::new(0, Shape::Box(Aabb {
    center: Vec3::new(0., -0.5, 0.), half: Vec3::new(20., 0.5, 20.),
}))]);
let mut player = Character::new(Capsule { center: Vec3::Y, radius: 0.35, half_segment: 0.65 });
player.step_height = 0.3; // 0 disables step-up

fn step_actor(scene: &mut Scene, actor: Object, space: &SpatialWorld, player: &mut Character,
              motion: Vec3, jump: bool, dt: f32) -> Result<(), SceneError> {
    player.step(space, motion, jump, dt); // displacement, not velocity
    scene.transform_mut(actor)?.position = player.body.center; // local transform
    scene.update_world(); // before sensors/render
    Ok(())
}
```

- **Runtime fracture:** `fracture` → `physics::fracture::Voronoi::new(site_count, cut_count)`. `fracture(aabb, &cuts, &sites, |face| ...)` clips in 3D. Extra planes use `n.dot(p) <= w`. Provide distinct finite sites, non-redundant cuts. Faces wind outward from `face.cell`; reverse for `face.neighbor` if present. The callback borrows scratch: copy before returning. Empty cells emit nothing. Sum `a.dot(b.cross(c))/6` over oriented triangles for volume, multiply each term by `(a+b+c)/4` before summing for the first moment.
- **World/queries:** `Collider { id, layers, shape }` (`layers` all default); `id` identifies the owner, so IDs need not be unique — all triangles of one mesh share its ID. `new` builds BVH; `rebuild()` after static edits; never mutate while borrowed; `dynamic` scans linearly. `Filter { layers, ignore }` intersects layers and skips `ignore == Some(id)`. `raycast(origin, dir, limit, filter) -> Option<RayHit { id, distance, normal, point }>` (dir need not normalize; inside = 0); `query(aabb, filter, |c|)`; `query_limits([min, max], filter, |c|)`; `sweep_capsule(capsule, delta, filter) -> Option<(u32, SweepHit)>`; `sweep_capsule_hits(capsule, delta, filter, |id, hit|)`; `overlap_capsule(capsule, filter, |id, contact|)`; `Capsule::separation(Shape)`; `Capsule::sweep(Shape, delta)`. `SweepHit { fraction, contact: Contact { normal, depth } }` (positive depth = initial overlap).
- **Character:** `step(&space, motion, jump, dt) -> Vec3` handles slopes/walls/snap; `motion` is XZ displacement and its Y component is ignored; gravity `19.6`, `jump_speed` `6.2`, `slope_limit` in radians (`0..=π/2`, default `45°` = `0.785398`), `snap` `0.12`, `skin` `0.001`, `step_height` `0`. Invalid input → `ZERO`; jump requires `ground.is_some()`. Filter out own collider; copy `body.center`/`feet()` to scene; `climb` handles curbs.
- **Primitives/meshes:** `Aabb::sweep(Aabb, delta)`, `Aabb::move_and_slide(&mut self, &[Aabb], delta) -> Movement { displacement, normals }`, `Aabb::contact`, `Aabb::overlaps`, `Sphere::contact`/`contact_box`, `Aabb::from_min_max`, `OrientedBox::from_transform(local_aabb, translation, rotation)` (single hinged/rotated box collider for rays, capsule separation and sweeps without rebuilding static BVH). `Geometry::append_colliders(&self, world: Affine3A, id, &mut Vec<Collider>)` (`spatial`, one triangle collider per face, all sharing `id`) before `SpatialWorld::new`; `Geometry::contact_sphere(&self, world: Affine3A, sphere) -> Option<MeshContact { contact, point, triangle }>` CPU deepest contact (nonuniform ok; `Aabb::attached` for GPU-deform).

```rust
// Dynamics (feature `dynamics`): translation-only swept spheres, no angular solver.
use vela::physics::{Sphere as PhysSphere, dynamics::{Body, Dynamics}, solver::Distance};
let mut sim = Dynamics::default();
let body = |center, inverse_mass| Body {
    sphere: PhysSphere { center, radius: 0.5 },
    velocity: Vec3::ZERO, inverse_mass, restitution: 0.4, friction: 0.5,
};
sim.bodies.extend([body(Vec3::Y, 1.), body(Vec3::Y * 2., 0.)]); // 0 pins
sim.constraints.push(Distance { a: 0, b: 1, length: 2. }); // valid body indices
sim.step(&space, Vec3::NEG_Y * 19.6, dt, 4); // dt > 0 finite
```

- **Dynamics/pitfalls:** `Body { sphere, velocity, inverse_mass, restitution, friction }` (`0` pins); `impulse`, `move_in`, `move_projected`, `sweep_integrated`; `step` = gravity + static CCD + positional `Distance` links; no rotation, dynamic pairs, stacking or articulation; set `sim.filter`; `filter.ignore` must equal collider `id`; spawn outside solids.

Tests: `crates/vela-physics/tests/queries.rs`, `tests/cpu/collision.rs`.
