# Physics: Collision, SpatialWorld, Character, Dynamics & Fracture

Features: `collision`, `spatial`, `character`, `dynamics`, `fracture` (`gameplay` pulls `character`). 3D fluid/spatial-hash → [fluids-water](fluids-water.md).
**Imports:** `use vela::physics::{Aabb, Capsule, Character, Collider, Contact, Filter, OrientedBox, Ray, RayHit, Shape, SpatialWorld, Sphere as PhysSphere, SweepHit, narrowphase};` (`prelude::Sphere` is `CloudSphere`!)

## Math & Invariants

- **`Capsule` is strictly Y-aligned:** segment `[center - Y*half_segment, center + Y*half_segment]` (`half_segment` excludes caps). Rotate rays/segments into link space for arbitrary axes.
- **`Capsule::separation(Shape) -> Option<Contact>` sign convention:** `signed_separation = -depth`; `normal` pushes capsule out of obstacle; **`depth > 0` hit, `depth == 0` touch, `depth < 0` gap → ALWAYS filter `depth >= 0.`** (or use `space.overlap_capsule`).
- **BVH rules:** `SpatialWorld::rebuild()` **reorders `colliders` in place** (key by `Collider.id`, never index). `space.dynamic` scans linearly O(N) (keep small). Batch multi-node entities with 1 `space.query(union_aabb, ...)` instead of per-node `overlap_capsule`.
- **`Character::step(space, motion_xz, jump, dt)`:** `motion` is **XZ displacement** (Y ignored); does not continuously sweep rotating obstacles. **`Dynamics`:** swept spheres + `Distance` links only (no rotation, no body-body).

## Public API Cheat-Sheet

```rust
Shape::{ Box(Aabb), OrientedBox(OrientedBox), Sphere(PhysSphere), Capsule(Capsule), Triangle([Vec3; 3]) } // .bounds() -> Aabb
Aabb { center, half } // from_min_max, overlaps, contact, sweep, move_and_slide, transformed, swept, attached(pose,j,m)
OrientedBox { center, half, rotation: Quat } // new, from_aabb, from_transform(local_aabb, pos, rot), valid, bounds
PhysSphere { center, radius } // contact(Sphere), contact_box(Aabb), contact_oriented_box(OrientedBox)
Ray { origin, direction } // slab(aabb,lim), oriented_box(obb,lim), relative_slabs(lo,hi,lim), triangle(tri), capsule(c), hit(col,lim)
Collider { id: u32, layers: u32, shape: Shape }   // new(id, shape) -> layers = u32::MAX
Filter   { layers: u32, ignore: Option<u32> }     // Default: all layers, None
// narrowphase::{ point_triangle(p, tri), edge_delta(c, a, b), segment_box_delta(a, v, half), capsule_oriented_box(c, obb) }
// Character::new(body) defaults: gravity=19.6, jump_speed=6.2, slope_limit=45°(rad), snap=0.12, step_height=0., skin=0.001
// Geometry::append_colliders(&self, world: Affine3A, id, &mut Vec<Collider>); Geometry::contact_sphere(world, sphere)
```

## Kinematic Door (`OrientedBox`) + Batched Swarm Query

```rust
let mut space = SpatialWorld::new(static_colliders); // exclude moving leaf from static append_colliders
space.dynamic.push(Collider::new(DOOR_ID, Shape::OrientedBox(OrientedBox::from_transform(door_aabb, pos, rot))));
let next = OrientedBox::from_transform(door_aabb, pos, next_rot);
if player.body.separation(Shape::OrientedBox(next)).is_none_or(|c| c.depth < 0.01) {
    space.dynamic[door_idx].shape = Shape::OrientedBox(next);
    scene.transform_mut(door_obj)?.rotation = next_rot;
}
player.step(&space, move_xz, jump, dt);
scene.transform_mut(player_obj)?.position = player.body.center;
scene.update_world();

// Batched BVH query (1 traversal per entity instead of N):
candidates.clear();
space.query(entity_union_aabb, filter, |c| candidates.push(c.shape));
for p in &mut chain_nodes {
    let probe = Capsule { center: *p, half_segment: 0., radius: link_r };
    for &s in &candidates { if let Some(h) = probe.separation(s) && h.depth > 0. { *p += h.normal * h.depth; } }
}
```

## Worms: deformable swarms (`examples/worms`)

`cargo run --release --example worms` runs 600 independently driven chains. Move to lure, click to scatter, right-drag to orbit, wheel to zoom, `A` to resume the tour. Use `-- --worms 600 --benchmark --save` for GPU-complete timings or `-- --frames 300 --burst 220 --output /tmp/worms.ppm` for a snapshot.

```rust
use vela::physics::crawlers::{Block, Colony, Settings};
let dock = Block::new([-3.45, -0.65], [1.26, 1.35], 1.05);
let mut sim = Colony::new(Settings::default(), &[dock])?; // Option, CPU-only `crawlers`
sim.step(dock.top()); // 1/60 s, manual target overrides this goal
```

- The wave travels head → tail: phase `ωt + φ - i·wave_spacing`; `rest = link·(1 - contraction·(1 + cos(phase))/2)`. Local curvature corrections have zero sum (`-½, 1, -½`). Heading changes pad velocity **only** at a supporting contact. On a wall the component pressing into the wall redirects up, on release gravity takes over. Impulses change velocities, never the two interpolated poses.
- Front pads steer; rear pads progressively favor sliding along the spine. `adhesion` holds pads on loaded walls and `crest_links` controls how early to slow at a rim. On other bodies, the upper worm pushes back against the lower one. Alternate odd/even batches of disjoint bonds before and after contacts to restore length.
- `SphereGrid::project` (`spatial`) visits each overlapping pair at most once per sweep. Return the correction to `i`; `j` gets its negative. Skip direct bonds and limit tangential slip by `friction·penetration`. The 27-cell query precedes insertion; rebuild on the next sweep because projection can invalidate a bin. HUD pairs count candidates, not collisions.
- `Field` bakes XZ candidate masks for ≤32 floor extrusions. Resolve the exact rounded box rim at the current bead position. Rebuild after changing the room. These are discrete contacts, not continuous collision detection; avoid sub-bead obstacles or impulses crossing an entire wall per tick.
- `crawler-view`: `Habitat::simulation()` builds a fixed-update plugin for `App`, or use `preview::run::<CrawlerView>` for a complete window/headless view. `route` animates only the lure. `src/shaders/crawlers.glsl` expands the solved points into tapered tubes with Hermite midpoints and strain-driven thickness in both shadow and color passes.

## `Dynamics` & `Voronoi` Fracture

```rust
use vela::physics::{Sphere as PhysSphere, dynamics::{Body, Dynamics}, solver::Distance};
let mut sim = Dynamics::default();
sim.bodies.push(Body { sphere: PhysSphere { center: Vec3::Y, radius: 0.5 }, velocity: Vec3::ZERO, inverse_mass: 1., restitution: 0.4, friction: 0.5 }); // inv_mass=0 pins
sim.constraints.push(Distance { a: 0, b: 1, length: 2. });
sim.step(&space, Vec3::NEG_Y * 19.6, dt, 4);
```
- **Fracture (`fracture`):** `Voronoi::new(sites, cuts).fracture(aabb, &cuts, &sites, |face| ...)` (extra planes `n.dot(p) <= w`; copy face in callback; outward winding; vol = `Σ a·(b×c)/6`, first moment = `Σ (a·(b×c)/6)*(a+b+c)/4`).

## Stairs, Chains & Unbounded Spatial Hash

- **Stair climb diagnostics (`character`):** `Character::last_climb: Option<ClimbOutcome>` (`ClimbOutcome::{None, Climbed { rise, landed_on }, Rejected(ClimbRejection)}`) reports why a step-up succeeded or failed (`NoStepHeight`, `WallNotSteep`, `NoTread`, `RiseOutOfRange`, `HeadroomBlocked`, `LandingBlocked`). `try_climb` uses inward `-wall_normal_xz` + inset tread probes and allows stepping onto adjacent landing colliders or partial forward clearance.
- **BVH & Rays (`spatial`):** `SpatialWorld::overlaps_aabb(aabb, filter) -> bool` early-exits on the first hit; `raycast::PreparedRay::new(ray)` precomputes `inv_dir` + Ize-2013 watertight pad (`1 + 4*EPSILON`) to replace per-node divisions with multiplies.
- **Dense chains / fabric (`dynamics`, `spatial`):**
  - `Dynamics::step_with_config(&space, gravity, dt, iterations, DynamicsConfig { swept_constraints, island_broadphase })` reuses internal scratch (`prev_centers`, `scratch_colliders`) with zero steady-state allocations; disable `swept_constraints` for soft chains or enable `island_broadphase` to batch world queries per connected island.
  - `vela::physics::spatial_hash::SpatialHash3D` provides an unbounded, zero-steady-state-alloc CSR + pure-bucket 14-cell SIMD (NEON/SSE2/AVX2) spatial hash for large point/bead swarms across arbitrary negative/positive coordinates (`rebuild(&positions, cell_size)`, `for_each_pair_within(&positions, radius, |i, j, dist_sq| ...)`).
