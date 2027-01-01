# Physics (`vela::physics`)

`collision` provides basic shapes and sliding. `spatial` adds `SpatialWorld`, filters, rays, narrow phase, sweeps and hashes. Each of `character`, `dynamics`, `crawlers`, `voxel-cache`, `articulated` enables `spatial`. `fracture` and `physics-serde` need only `collision`.

## Collision and casts

- `Aabb::move_and_slide(&mut self, obstacles: &[Aabb], delta: Vec3)` moves the box without a step height. `sweep_face(obstacle, delta)` returns `Option<FaceHit>`; `rest_on` returns a coordinate to assign to `center[axis]`. `contact_rounding(a, b, extent)` is per-axis, not a global skin.
- `Capsule { center, half_segment, radius }` spans `center ± Y * half_segment`. `OrientedCapsule::new(a, b, radius)` takes world endpoints; `from_transform(center, half_segment, radius, rotation)` rotates local Y. Use finite endpoints and a positive, finite radius. Coincident endpoints are valid.
- `capsule.separation(shape)` may return `Some(Contact)` **without** overlap. Depth is positive for penetration, zero for touch, negative for a gap. Translate by `normal * depth` only for positive depth. A zero-length capsule still computes signed separation; `Sphere::contact_triangle` reports contacts only.
- `OrientedCapsule::sweep(shape, delta)` translates without rotation. It selects `sweep_long` when `delta.abs().max_element() > 4096. * radius`. `Ray::oriented_capsule` from inside returns `(0., -direction)`.

## World and queries

Build static triangles with `geometry.append_colliders(world_transform, id, &mut colliders)`. `SpatialWorld::new(colliders)` builds the static index. After static edits call `rebuild()`: it reorders the array and advances `epoch`. Key by `Collider.id`, not index. Keep moving shapes only in `world.dynamic`.

```rust
use vela::physics::{Collider, Filter, OrientedBox, Shape, SpatialWorld};
let mut world = SpatialWorld::new(static_colliders);
let door = OrientedBox::from_transform(local_bounds, position, rotation);
let door_idx = world.dynamic.len();
world.dynamic.push(Collider::new(door_id, Shape::OrientedBox(door)));
let filter = Filter { layers: u32::MAX, ignore: Some(player_id) };
```

- Update `world.dynamic[door_idx].shape` before queries. `Collider::new` accepts all layers and has surface 0. Set `.with_layers(bits)` and `.with_surface(id)`; read `RayHit.surface`. `TriangleSurface::from_collider` derives normal and slope from winding.
- `overlaps_aabb(bounds, filter)` checks collider bounds, not exact shapes. Use `query_with_bounds(bounds, filter, |collider, bounds| …)` or `query_batch` with `FnMut(usize, &Collider, Aabb)` for broad phase. `raycast_any(origin, dir, limit, filter)` stops at the first obstruction.
- `world.sweep_oriented_capsule(body, delta, filter)` returns `Option<(u32, SweepHit)>`: lowest fraction, greatest depth, lowest ID. `_hits` visits all hits. `overlap_oriented_capsule(body, filter, |id, contact| …)` visits overlaps.

## Character (`character`)

`Character::new(body)` defaults to gravity 19.6, jump speed 6.2, slope limit π/4, snap 0.12, skin 0.001 and step height 0. Enable a positive step height for stairs.

```rust
let delta = player.step(&world, velocity * dt, jump, dt);
scene.transform_mut(player_object)?.position = player.body.center;
scene.update_world();
```

Pass a finite **displacement**; motion Y is ignored. `step` returns actual displacement. `step_with_outcome` also reports `landed_speed`; inspect `last_climb` for climb rejection. `jump_ungrounded()` launches immediately; the app owns the grace period. Test swinging obstacles separately: a translation sweep does not cover rotation.

## PlanePatchCache (`voxel-cache`)

`PlanePatchCache::new(PlanePatchConfig::default())` caches static triangles and box faces as patches. Spheres, capsules and oriented capsules are cached separately. Epoch, layer mask and ignored ID invalidate the static cache. Clear or replace it when switching worlds with equal epochs or changing parameters.

- `resolve_sphere(&world, filter, old_p, p, radius)` and `support_for_sphere(&world, filter, p, skin, wall_normal_y)` use live dynamics.
- For grouped `resolve_sphere_synced` / `support_for_sphere_synced` calls, `cache.sync_dynamic(&world, filter)` after each dynamic change. It packs **all** accepted dynamic bounds.
- `resolve_spheres_a` and `support_for_spheres_a` repack their own batch region. Sync again before later synced calls outside it. `resolve_spheres_a` counts spheres hit, not contacts; missing radii reuse the first radius, an empty slice supplies zero.

## Chains and crawlers

`SpatialHash3D` supports unbounded coordinates. Reuse `build_a` results via `visit_built_pairs` or `project_built`. Each unordered pair is visited once per traversal; index order is unspecified. Test bonded neighbors with `i.abs_diff(j) == 1`.

`vela::physics::crawlers` (`crawlers`): `Colony::new(settings, &blocks)` returns `Option<Colony>`. `colony.step(goal: Vec3A)` advances 1/60 s. `crawler-view` adds `Habitat::simulation()` for the app's fixed update.

- `project_chain_contacts_with(&hash, points, previous, chain_of, headings, &cfg, opts)` takes a prebuilt hash and `ChainContactOptions` by value. The result counts nonzero pair corrections.
- `chunk_of: Option<&[u32]>` separates broken segments. Adjacent beads skip contact only within one chain and chunk. `friction_of: Option<&[f32]>` uses the larger coefficient, clamped to `[0,1]`. `dead_of: Option<&[bool]>` suppresses only the upper bead's riding thrust, not contact or friction.
- All options default to `None`. `solve_chain_links(points, rest, passes)` needs a rest length for each consecutive pair.

## Translation-only dynamics (`dynamics`)

`Dynamics` sweeps spheres against the world and solves distance links. It does not integrate rotation or solve arbitrary dynamic pairs. Zero inverse mass pins a body.

```rust
use vela::physics::{Sphere, dynamics::{Body, Dynamics}, solver::Distance};
let mut sim = Dynamics::default();
sim.bodies = [Vec3::Y, Vec3::Y * 3.].map(|center| Body {
    sphere: Sphere { center, radius: 0.5 }, velocity: Vec3::ZERO,
    inverse_mass: 1., restitution: 0.4, friction: 0.5,
}).into();
sim.constraints = vec![Distance { a: 0, b: 1, length: 2. }];
sim.step(&world, Vec3::NEG_Y * 19.6, dt, 4);
```

Both `DynamicsConfig` flags default to true. `island_broadphase` shares candidates only with `swept_constraints = false`; more than 64 candidates falls back to per-body sweeps.

## Articulated bodies and fracture

- `articulated::ArticulatedBody` (`articulated`) supports `JointKind::Fixed`, `Revolute { axis }`, `Spherical`, limits and motors. `step_world(&world, filter, dt)` requires finite positive seconds. Use a fixed step; contact response depends on `dt`.
- `root_vel.ang` and `.lin` are root-local. Rotation re-expresses them in the new basis so world velocity does **not** turn with the root. Set `last_root = None` to reset triangle history after teleporting.
- After manual pose changes run `update_kinematics()` and `compute_aba()` before `unit_impulse_velocity(link, dir, world_point)` or `apply_world_impulse(link, impulse, world_point)`. `flush_velocities()` propagates changes.
- `fracture::Voronoi::new(sites.len(), cuts.len()).fracture(bounds, &cuts, &sites, visit)` takes `&[Vec4]` planes (`n.dot(p) <= w`) and `&[Vec3]` sites. Copy borrowed face data inside `visit`.
