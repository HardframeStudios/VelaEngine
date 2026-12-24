# Physics: Collision, SpatialWorld, Character, Dynamics & Fracture

Features: `collision`, `spatial`, `character`, `dynamics`, `voxel-cache` (`PlanePatchCache`), `crawlers`, `articulated` (opt-in Featherstone ABA ragdoll), `physics-serde` / `physics-serde-strict` (`deny_unknown_fields`), `fracture` (`gameplay` pulls `character`). 3D fluid/SPH → [fluids-water](fluids-water.md).
**Imports:** `use vela::physics::{Aabb, Capsule, Character, Collider, Contact, Filter, OrientedBox, Ray, RayHit, Shape, SpatialWorld, Sphere as PhysSphere, SweepHit, narrowphase};` (`prelude::Sphere` is `CloudSphere`!)

## Math & Invariants

- **`Capsule` vs `OrientedCapsule`:** `Capsule` is Y-aligned (`[center ± Y*half_segment]`); **`OrientedCapsule { a, b, radius }`** (`Shape::OrientedCapsule`) supports arbitrary 3D endpoints (limbs/ragdolls/weapons) with native raycast, overlap, sweep (`SpatialWorld::{overlap_oriented_capsule, sweep_oriented_capsule[_hits]}`), OBB/triangle/capsule/sphere narrowphase, and zero `Shape` size bloat.
- **`Capsule::separation(Shape) -> Option<Contact>` sign convention:** `signed_separation = -depth`; `normal` pushes capsule out of obstacle; **`depth > 0` hit, `depth == 0` touch, `depth < 0` gap → ALWAYS filter `depth >= 0.`** (or use `space.overlap_capsule`).
- **BVH & SIMD Batch Queries:** `SpatialWorld::rebuild()` **reorders `colliders` in place** (key by `Collider.id`, never index). Each `Collider` carries a zero-cost `surface: u32` material tag (returned in `RayHit::surface` + `TriangleSurface` helper). Use `SpatialWorld::query_with_bounds(aabb, filter, |col, bounds| ...)` (avoids recomputing leaf AABBs) and **SIMD `SpatialWorld::query_batch(&[Aabb], filter, |query_idx, col, bounds| ...)`** (single traversal for up to 64 limb AABBs, ~2.6× faster than separate queries). **`PlanePatchCache` (`voxel-cache`):** call `cache.sync_dynamic(&world)` once per tick for 4-wide NEON/SSE2 SoA dynamic OBB culling (`resolve_spheres_a`, `support_for_spheres_a`, `resolve_sphere_synced`, `support_for_sphere_synced` — up to 84× faster with dynamic doors!), plus `PlanePatchConfig::{min_wall_rise, max_scratch_patches}`.
- **Crawlers & Articulated Ragdolls:** `ChainStepInput::speed_scale` scales per-worm locomotion speed; `project_chain_contacts_with` supports severed chunk boundaries (`ChainContactOptions`), per-bead friction, and dead-mask drag. Opt-in **`articulated` (`vela::physics::articulated`)** provides SIMD 6D Featherstone ABA (`ArticulatedBody`, `JointKind::{Fixed, Revolute, Spherical}`, `JointLimits`, PD `JointMotor`, O(depth) `unit_impulse_velocity` & `apply_world_impulse`, 3×3 Coulomb friction PGS contact solver via `SpatialWorld::query_batch`).
- **Contact precision:** gaps are judged against the rounding error of their inputs (`contact_rounding(a, b, extent)`, `4·ε·max(|a|, |b|, extent)`), never against zero or a fixed epsilon: one `f32` step is 15 µm at 200 m, 1 mm at 10 km. Tested to 10 km for `Aabb`, `Capsule`, `OrientedCapsule`, `Character`. In your own tests use random sizes (0.5 and 0.125 round exactly and hide defects).
- **`Aabb::move_and_slide(&obstacles, delta)`:** crosses seams of flush boxes, rests exactly on the face (`rest_on`), SIMD-rejects far boxes (`visit_swept`). No skin or step: tops that differ by more than rounding are a real ledge and block. Place tiles from one height (`top - half.y`), don't accumulate `+=` per tile; use `Character` for `skin` + `step_height`. In your own loop over `sweep_face`, set the hit axis to `rest_on(obstacle, axis, sign)`: `center += delta * fraction` alone creeps inside by a few f32 steps, and `sweep` treats that as a touch, not a push-out.
- **`Character::step(space, motion_xz, jump, dt)`:** `motion` is **XZ displacement** (Y ignored); does not continuously sweep rotating obstacles. **`Dynamics`:** swept spheres + `Distance` links only (no rotation, no body-body).

## Public API Cheat-Sheet

```rust
Shape::{ Box(Aabb), OrientedBox(OrientedBox), Sphere(PhysSphere), Capsule(Capsule), Triangle([Vec3; 3]) } // .bounds() -> Aabb
Aabb { center, half } // from_min_max, overlaps, contact, sweep, sweep_face -> FaceHit, move_and_slide, transformed, swept, attached(pose,j,m)
OrientedBox { center, half, rotation: Quat } // new, from_aabb, from_transform(local_aabb, pos, rot), valid, bounds
PhysSphere { center, radius } // contact(Sphere), contact_box(Aabb), contact_oriented_box(OrientedBox), contact_triangle([Vec3;3])
Ray { origin, direction } // slab(aabb,lim), oriented_box(obb,lim), relative_slabs(lo,hi,lim), triangle(tri), capsule(c), hit(col,lim)
Collider { id: u32, layers: u32, shape: Shape }   // new(id, shape) -> layers = u32::MAX
Filter   { layers: u32, ignore: Option<u32> }     // Default: all layers, None
// narrowphase::{ point_triangle(p, tri), edge_delta(c, a, b), segment_box_delta(a, v, half), capsule_oriented_box(c, obb) }
// Character::new(body) defaults: gravity=19.6, jump_speed=6.2, slope_limit=45°(rad), snap=0.12, step_height=0., skin=0.001, climb: ClimbConfig::default()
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
- `Field` bakes XZ candidate masks for ≤32 floor extrusions and optional `Settings::ceiling: Option<f32>` (`Field::with_ceiling`) to clamp `p.y <= ceiling - radius` before and after links. `Colony::shift_origin(delta)` rebases all poses/target for floating-origin worlds; `Colony::scatter_scaled(origin, speed)` scales burst velocity cleanly.
- **Reusable chain primitives (`vela::physics::crawlers::*`):** `FREQ_PACK_SCALE` (`0.1` shader ABI constant), `ChainGaitConfig` (all gait/steering/wave/grip + downhill climb suppression knobs), `ScatterConfig` + free `scatter_chain`/`scatter_chains`, `StackedContactConfig` + `project_chain_contacts` (tangential friction + upper-worm riding thrust), variable-length SIMD `solve_chain_links` (no 64-bead cap), `step_chain_locomotion`, and `pack_chain_spines`. Optional `serde` on configs via `physics-serde`. Linear-HDR GPU rendering: `gpu-crawlers` ([lighting.md](lighting.md)).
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

- **Stair climbing, coyote jump & landing (`character`):** `Character::{step_with_outcome -> StepOutcome { motion, landed_speed }, last_landing_speed, jump_ungrounded()}` + `Character::last_climb: Option<ClimbOutcome>` (`ClimbOutcome::{Climbed { rise, normal, collider_id }, Rejected(ClimbRejection)}`, where `ClimbRejection` is `{NoHorizontalMotion, BlockedHeadroom, BlockedForward, NoLandingSurface, UnwalkableLanding, RiseOutOfRange}`). Tune probes/tolerances via `Character::climb: ClimbConfig` (`grazing_normal_y`, `slide_iterations`, `overhang_clearance`, `lip_probe_inward`, `lip_probe_lateral`). Handles narrow open-riser treads (bottom-hemisphere lip probes), grazing corridor walls (`|ny| < grazing_normal_y` filtered on vertical sweeps & ground-snap), horizontal slide during lifted advance, and strictly non-forward sideways shift off wall conduits/handrails while rejecting real low ceilings.
- **BVH, Rays & Sphere Fast Paths (`spatial`):** `SpatialWorld::raycast_any(origin, dir, limit, filter) -> bool` iterative SIMD early-exit shadow/occlusion raycast; `SpatialWorld::overlaps_aabb(aabb, filter) -> bool`; `SpatialWorld::epoch: u64` bumps on `rebuild()`; `Capsule::separation(Shape::Triangle)` fast-paths `half_segment == 0.` directly to `Sphere::contact_triangle`; `raycast::PreparedRay::new(ray)` uses Ize-2013 watertight slabs.
- **Voxel Plane-Patch Cache (`voxel-cache`):** `PlanePatchCache` (`PlanePatchConfig { cell_size, query_pad, normal_cos, plane_epsilon, merge_gap, max_patches_per_voxel, backside_tolerance_factor, max_back_pen, max_voxels, max_cached_blocks }` (`sync_dynamic(&world, filter)` refreshes dynamic AABB blocks; `OrientedCapsule::sweep_long` handles 10+ km sweeps; `Collider::surface` / `TriangleSurface` carries per-triangle metadata)) caches static triangles, `OrientedBox` faces, and non-planar static `Sphere`/`Capsule`s (plus live `world.dynamic` uncached so moving doors stay fresh) into 4-wide NEON/SSE2 SoA `PlanePatch` blocks with doorway-safe `merge_gap`, rounded edge/corner projection, unclamped `top_y`, and `support_for_sphere(&space, filter, p, r, max_step)` with wall-over-floor priority.
- **Dense chains / fabric (`dynamics`, `spatial`):**
  - Set `sim.config = DynamicsConfig { swept_constraints, island_broadphase }` before `sim.step(&space, gravity, dt, iterations)` — reuses `prev_centers` & `scratch_colliders` with zero steady-state allocations; disable `swept_constraints` for soft chains and enable `island_broadphase` to share one broadphase slice per connected island.
  - `vela::physics::spatial_hash::SpatialHash3D` provides an unbounded, zero-steady-state-alloc CSR + pure-bucket 14-cell SIMD (NEON/AVX2/SSE4.1/baseline SSE2; `project_built` counts only non-zero pushes) spatial hash across arbitrary coordinates: `build(&positions, cell_size)` / `build_a(&positions_a, cell_size)`, `for_each_pair(&positions, radius, |i, j, delta, dist_sq| ...)` / `for_each_pair_a(...)`, `visit_built_pairs(r2, |i, j, delta: [f32; 3], dist_sq| ...)`, and in-place Gauss-Seidel `project_built(&mut points, diameter, query_radius, |i, j, delta: Vec3A, dist_sq| -> Vec3A)`. Pair callbacks are **unordered** (both `i < j` and `j < i` can occur across cells) — ALWAYS skip bonded chain neighbors symmetrically with `i.abs_diff(j) == 1`, never `j == i + 1`!
