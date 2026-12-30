# Physics: Collision, `SpatialWorld`, `Character`, `Dynamics`, Ragdolls & Fracture

Features: `collision`, `spatial`, `character`, `dynamics`, `voxel-cache` (`PlanePatchCache`), `crawlers`, `crawler-view`, `articulated` (opt-in Featherstone ABA ragdoll), `physics-serde` / `physics-serde-strict` (`deny_unknown_fields`), `fracture` (`gameplay` pulls `character`).
**Imports:** `use vela::physics::{Aabb, Capsule, Character, Collider, Contact, Filter, OrientedBox, OrientedCapsule, Ray, RayHit, Shape, SpatialWorld, Sphere as PhysSphere, SweepHit, narrowphase};` (`prelude::Sphere` is `CloudSphere`).

## Contents

- [Math & Invariants](#math--invariants)
- [Public API Cheat-Sheet](#public-api-cheat-sheet)
- [Kinematic Door & Batched Swarm Query](#kinematic-door--batched-swarm-query)
- [Crawlers & Deformable Swarms](#crawlers--deformable-swarms)
- [`Dynamics` & `Voronoi` Fracture](#dynamics--voronoi-fracture)
- [Stairs, Voxel Cache & Unbounded Spatial Hash](#stairs-voxel-cache--unbounded-spatial-hash)

## Math & Invariants

- **`Capsule` vs `OrientedCapsule`:** `Capsule` is Y-aligned (`center ± Y * half_segment`); `OrientedCapsule { a, b, radius }` (`Shape::OrientedCapsule`) supports arbitrary 3D endpoints (limbs/weapons/ragdolls) with native raycast, overlap, sweep (`SpatialWorld::{overlap_oriented_capsule, sweep_oriented_capsule[_hits]}`, `OrientedCapsule::sweep_long` for 10+ km sweeps), and OBB/triangle/capsule/sphere narrowphase.
- **`Capsule::separation(Shape) -> Option<Contact>` sign convention:** `signed_separation = -depth`; `normal` pushes capsule out of the obstacle. `depth > 0` = penetration, `depth == 0` = touch, `depth < 0` = separated — filter `depth >= 0.` (or call `space.overlap_capsule`) so separated pairs are not treated as hits.
- **Seams of a ragdoll floor:** `ArticulatedBody::flatten_seams` flattens coplanar edge contacts across triangles, `Shape::Box`, `Shape::OrientedBox`, and mixed box+triangle seams (`TouchedSurface`), leaving protruding steps (`> 1e-3 * radius`), real floor edges, and walls intact.
- **BVH & batch queries:** `SpatialWorld::rebuild()` reorders `colliders` in place (key by `Collider.id`, not slice index) and bumps `SpatialWorld::epoch: u64`. Each `Collider` carries `surface: u32` (returned in `RayHit::surface` + `TriangleSurface`). Use `query_with_bounds(aabb, filter, |col, bounds| ...)` to avoid recomputing leaf AABBs, and `query_batch(&[Aabb], filter, |query_idx, col, bounds| ...)` (chunks any slice in groups of 64 boxes, 1 BVH traversal per chunk).
- **Articulated ragdolls (`articulated`, `vela::physics::articulated`):** 6D Featherstone ABA (`ArticulatedBody`, `Link`, `LinkShape`, `JointKind::{Fixed, Revolute, Spherical}`, `JointLimits`, PD `JointMotor`, O(depth) `unit_impulse_velocity` / `apply_world_impulse`, 3×3 Coulomb friction PGS contact solver via `query_batch`). Step against the world with `body.step_world(&world, filter, dt)`. Flight and bounce height do not depend on `dt`; `root_vel` is in the axes of the root and turns with it. `ArticulatedConfig::{linear_damping, angular_damping}` are rates in 1/s; `angular_damping: 8.` suits a doll, set less for a single body that rolls or spins through the air. A doll with loose joints may gain energy when it lands at 30 or 60 Hz: step it faster (none gained at 240 Hz with `restitution` 0.05 and 0.5). With `restitution` 1 any doll may. A capsule or box link that lies flat on a triangle or a box is held at both ends (`OrientedCapsule::resting_ends`): `contacts` may hold two points of a link on one face, and one with a negative `depth` that gets there within the tick. Links stay on the side of a `Shape::Triangle` they came from (`from_shapes`), also when the floor moves between ticks (same `Collider.id`, less than half the shortest edge of a triangle per tick; links that did not touch it follow the ones that did, but a body wholly in the air in the first tick a floor moves does not). A body rides on a triangle or box that moves: `ArticulatedContact::floor_velocity` is the speed of the floor at the point, which contacts, friction and `restitution` count from. It is told from where the floor was in the last two ticks, so move floors a little every tick and keep their `Collider.id`. A floor that jumps for one tick moves the body out of it and gives no speed; two ticks of motion in a row count as a ride, so do not spread a teleport over ticks. When a floor that goes up stops, the body flies on. First touch: a body in the air, or on a floor that moves, sees floors coming at up to `RISE` (5 m/s) `AHEAD` (3) ticks before, the `NEAR` (64) nearest; if all near it fit, one it does not know moves only with a floor it shares a corner with, so the ground beside a lift stands (where more are near, as on triangles of 0.1 m, it goes with the nearest one it knows and may get a wrong speed for a tick); one that meets a floor faster than that, or in the first two ticks it moves, takes it for a standing one for a tick and may hop (at most as before on boxes and wide triangles). A body whose `root_pos` or `root_rot` was set by hand starts anew where it was put; after turning a joint through a wall by hand set `last_root = None`.
- **Contact precision:** gaps compare against input rounding (`contact_rounding(a, b, extent)` = `4 * ε * max(|a|, |b|, extent)`), not zero or a fixed epsilon (1 `f32` ULP is 15 µm at 200 m, 1 mm at 10 km).
- **Flight of ragdolls.** Set `ArticulatedBody::root_vel` in root-local axes. As free joints turn, the solver transports the body's motion to the new pose. Midpoint gravity integration scales by the share of gravity impulse not cancelled by external post-gravity contacts (free fall, smooth walls and elastic bounces take full gravity; resting links, smooth slopes and frictionless ditches are not lifted). `ArticulatedConfig::{linear_damping, angular_damping_rate}` are rates in 1/s. The angular default of 8 suits a human-sized doll; set less for a spinning ball. `max_angular_speed` limits the turn per step (separately for axial spin and transverse swing on spherical capsules, so spin about the capsule axis does not stall swing out of a floor); passive separating overlaps (`normal_impulse == 0` with `contact_speed > 0`) resolve link pose without lifting the centre of mass.
- **Ragdoll contacts.** Set `Link::restitution` in `0..=1` (default 0.05). Contacts that hit together share the work stored in compression. With friction (default 0.65) a doll can lose energy even at 1. Use a fixed `dt` when tuning the bounce. On an incline of angle θ, set `Link::friction` to at least tan(θ) for static grip. Motors can still cause slip. A capsule or box link lying flat can have two outermost contacts per plane (`OrientedCapsule::resting_ends`, `add_resting`), counting ends whose motion under gravity reaches the plane within `dt`, with `flatten_seams` skipping edge records whose contact slot now holds a different normal. Negative `depth` means an end can reach the face this step. `ArticulatedContact::restitution_bias` is the separation speed before support or the allowed approach at a gap.
- **Resting links.** On a stationary level floor with friction, another link in the same passive ragdoll can confirm the support plane across a gap that gravity closes this tick. Impacts, moving floors and motorized rigs still require contact on the same link. The solver keeps integrating the body at rest.
- **Anchored chains.** Set `fixed_base = true` to anchor the root. Under gravity, two or more moving joints without contacts, motors or limits use midpoint joint rates. A single pendulum keeps its original step. When the predicted turn exceeds `max_angular_speed * dt`, the solver adjusts the gravity impulse for the shortened arc. Joint speed `qd` may still exceed the limit. Use a smaller `dt` to reduce integration error.
- **`Aabb::move_and_slide(&obstacles, delta)`:** crosses flush box seams, rests on faces (`rest_on`), and rejects far boxes (`visit_swept`). No skin or step height: tops differing by more than rounding act as ledges (place tiles from one height `top - half.y`, don't accumulate `+=`; use `Character` for `skin` + `step_height`). In custom `sweep_face` loops, snap the hit axis with `rest_on(obstacle, axis, sign)` so `center += delta * fraction` does not creep inward by rounding error.
- **Ragdolls on triangles.** Links return to the side of a `Shape::Triangle` they came from (`from_shapes`). Setting `root_pos` or `root_rot` by hand starts a new path. After turning a joint through a wall by hand, set `last_root = None`.
- **Moving floors.** Update triangles or boxes in `SpatialWorld::dynamic` or call `rebuild` after moving them. Keep `Collider::id` and the order of each triangle's corners stable. For rotation or sliding, keep each corner's travel per tick below half the shortest edge. A horizontal lift can jump farther vertically if its three corners still line up. Use different ids for stacked platforms.
- **Contact velocity.** `step_world` estimates `ArticulatedContact::floor_velocity` in m/s at each point. Bounce, grip and support use velocity relative to that point. A rising floor needs two successive displacements to establish its speed. A single upward jump corrects overlap without a launch at the jump speed. A receding floor can release the body immediately. A fast start can leave links briefly below the surface.
- **Floor history.** `floor_moves` and `last_floor_moves` track touched faces and up to 64 nearby ones. `looked` means the last nearby search covered all candidates. When that list is incomplete, a new face can inherit the motion of the nearest known one. A floor that has never been near a link may cross it undetected in one tick.
- **`Character::step(space, motion_xz, jump, dt)`:** `motion` is **XZ displacement** (Y ignored); does not continuously sweep rotating obstacles. **`Dynamics`:** swept spheres + `Distance` links only (no rotation, no body-body).
- **Articulated cross-link impulses:** `ArticulatedBody::{unit_impulse_cross_velocity, cross_inv_mass_3x3}` support arbitrary chain depth with zero per-step allocations via `q_chain_scratch` (preallocated by `ArticulatedBody::new`).

## Public API Cheat-Sheet

```rust
Shape::{ Box(Aabb), OrientedBox(OrientedBox), Sphere(PhysSphere), Capsule(Capsule), OrientedCapsule(OrientedCapsule), Triangle([Vec3; 3]) } // .bounds() -> Aabb
Aabb { center, half } // from_min_max, overlaps, contact, sweep, sweep_face -> FaceHit, move_and_slide, transformed, swept, attached(pose,j,m)
OrientedBox { center, half, rotation: Quat } // new, from_aabb, from_transform(local_aabb, pos, rot), valid, bounds
PhysSphere { center, radius } // contact(Sphere), contact_box(Aabb), contact_oriented_box(OrientedBox), contact_oriented_capsule(OrientedCapsule), contact_triangle([Vec3;3])
Ray { origin, direction } // slab(aabb,lim), oriented_box(obb,lim), relative_slabs(lo,hi,lim), triangle(tri), triangle_distance(tri), capsule(c), oriented_capsule(c), hit(col,lim)
Collider { id: u32, layers: u32, surface: u32, shape: Shape } // new(id, shape) -> layers=u32::MAX, surface=0; .with_layers(l), .with_surface(s)
Filter   { layers: u32, ignore: Option<u32> }                 // Default: all layers, None
// narrowphase::{ point_triangle(p, tri), edge_delta(c, a, b), segment_box_delta(a, v, half),
//   segment_box_closest, segment_segment_closest, capsule_oriented_box(c, obb),
//   oriented_capsule_oriented_box, oriented_capsule_triangle }
// Character::new(body) defaults: gravity=19.6, jump_speed=6.2, slope_limit=45°(rad), snap=0.12, step_height=0., skin=0.001, climb: ClimbConfig::default()
// Geometry::append_colliders(&self, world: Affine3A, id, &mut Vec<Collider>); Geometry::contact_sphere(world, sphere)
```

## Kinematic Door & Batched Swarm Query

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

## Crawlers & Deformable Swarms

```rust
use vela::physics::crawlers::{Block, Colony, Settings};
let dock = Block::new([-3.45, -0.65], [1.26, 1.35], 1.05);
let mut sim = Colony::new(Settings::default(), &[dock])?; // Option, CPU-only `crawlers`
sim.step(dock.top()); // 1/60 s, manual target overrides this goal
```

- **Locomotion & waves:** phase `ωt + φ - i * wave_spacing`, `rest = link * (1 - contraction * (1 + cos(phase)) / 2)`; local curvature corrections sum to zero (`-½, 1, -½`). Heading steers pad velocity only at a supporting contact; wall-normal push redirects upward, release returns to gravity. Impulses edit velocities, not interpolated poses. Front pads steer; rear pads slide along the spine; `adhesion` holds loaded walls; `crest_links` slows at rims. Alternate odd/even disjoint bond batches before and after contacts.
- **Swarm & field helpers:** `SphereGrid::project` (`spatial`) visits each overlapping pair at most once per sweep (return correction for `i`, `j` gets `-corr`; skip direct bonds, clamp tangential slip by `friction * penetration`; 27-cell query precedes insertion, rebuild next sweep). `Field` bakes XZ masks for ≤32 floor extrusions + optional `Settings::ceiling: Option<f32>` (`Field::with_ceiling`) clamping `p.y <= ceiling - radius`. `Colony::shift_origin(delta)` rebases poses/target; `Colony::scatter_scaled(origin, speed)` scales burst velocity. Change the lists of a `Colony` together: `step` panics if `previous`, `worm_of` or `is_head` do not cover `points`, or `worm_of` names a worm past `worms`. `SphereGrid::project` and `Field::mask` panic as well if `size`/`heads`/`occupied` or `cells` no longer fit: build a new grid or field instead of resizing one.
- **Chain primitives (`vela::physics::crawlers::*`):** `FREQ_PACK_SCALE` (`0.1`), `ChainGaitConfig`, `ChainStepInput::speed_scale`, `ScatterConfig` + `scatter_chain`/`scatter_chains`, `StackedContactConfig` + `project_chain_contacts[_with]` (`ChainContactOptions`: severed boundaries, per-bead friction, dead-mask drag), variable-length `solve_chain_links`, `step_chain_locomotion`, `pack_chain_spines`. `physics-serde` derives `Serialize`/`Deserialize` on crawler, climb, dynamics, plane-patch, and articulated configs.
- **Colony in a world with a sliding origin:** `Colony::shift_origin(delta)` moves worms, target, `blocks` and arena together, `Colony::arena` says where the arena is (`field` and `grid`, called alone or built anew, work relative to it).
- **`crawler-view`:** `Habitat::simulation(self) -> anyhow::Result<Simulation>` builds a fixed-update plugin for `App`; `preview::run::<CrawlerView>` provides a window/headless host (`route` animates the lure only).

## `Dynamics` & `Voronoi` Fracture

```rust
use vela::physics::{Sphere as PhysSphere, dynamics::{Body, Dynamics}, solver::Distance};
let mut sim = Dynamics::default();
sim.bodies.push(Body { sphere: PhysSphere { center: Vec3::Y, radius: 0.5 }, velocity: Vec3::ZERO, inverse_mass: 1., restitution: 0.4, friction: 0.5 }); // inv_mass=0 pins
sim.constraints.push(Distance { a: 0, b: 1, length: 2. });
sim.step(&space, Vec3::NEG_Y * 19.6, dt, 4);
```

- **`Body::velocity`:** velocity at the end of the tick. A body hanging still on a link reads `gravity * dt / 2`, not zero: put a sleep threshold above it.
- **Uneven ticks (`Dynamics::link_guard`, on by default):** after a tick that differs by more than `tolerance` (0.3), and for `bounce_steps` (8) near a body that bounced, `Distance` links take energy out but add none, so a rope does not fly off. Off: `tolerance = f32::INFINITY, bounce_steps = 0`. For bodies stepped by hand: `Distance::solve_passive`. Still prefer a fixed step: it is faster and keeps ropes tighter; never pass a pause of a second as one `dt`.
- **Jump height (`Character`):** `jump_speed² / (2 * gravity)` at any `dt`.
- **Bodies stepped by hand (`Body::sweep_mean_delta`, `sweep_mean_delta_with`):** add the acceleration to `velocity` first, then pass `delta = (velocity - acceleration_step * 0.5) * dt`, not `velocity * dt`.

- **Fracture (`fracture`):** `Voronoi::new(sites, cuts).fracture(aabb, &cuts /* &[Vec4] */, &sites /* &[Vec3] */, |face| ...) -> bool` (extra planes `n.dot(p) <= w`; copy face in callback; outward winding; vol = `Σ a·(b×c)/6`, first moment = `Σ (a·(b×c)/6)*(a+b+c)/4`).

## Stairs, Voxel Cache & Unbounded Spatial Hash

- **Stair climbing, coyote jump & landing (`character`):** `Character::{step_with_outcome -> StepOutcome { motion, landed_speed }, last_landing_speed, jump_ungrounded()}` and `Character::last_climb: Option<ClimbOutcome>` (`Climbed { rise, normal, collider_id }` | `Rejected(ClimbRejection::{NoHorizontalMotion, BlockedHeadroom, BlockedForward, NoLandingSurface, UnwalkableLanding, RiseOutOfRange})`). Tune via `Character::climb: ClimbConfig` (`grazing_normal_y`, `slide_iterations`, `overhang_clearance`, `lip_probe_inward`, `lip_probe_lateral`).
- **BVH & ray fast paths (`spatial`):** `SpatialWorld::raycast_any(origin, dir, limit, filter) -> bool` early-exit occlusion raycast; `SpatialWorld::overlaps_aabb(aabb, filter) -> bool`; `Capsule::separation(Shape::Triangle)` fast-paths `half_segment == 0.` to `Sphere::contact_triangle`; `raycast::PreparedRay::new(ray)` stores `{ ray, inv_dir, axis_zero }` (SIMD `Packet::ray_mask_prepared` applies a 4-ULP outward slab pad). A ray through the common edge or corner of `Shape::Triangle` colliders hits one of them.
- **Voxel `PlanePatchCache` (`voxel-cache`):** caches static `Triangle`, `Box`, `OrientedBox`, `Sphere`, and `Capsule` colliders (leaving `world.dynamic` live) into `PlanePatch` blocks (`PlanePatchConfig { cell_size, query_pad, normal_cos, plane_epsilon, merge_gap, min_wall_rise, max_patches_per_voxel, max_scratch_patches, backside_tolerance_factor, max_back_pen, max_voxels, max_cached_blocks }`). Call **`cache.sync_dynamic(&world, filter)`** once per tick for dynamic OBB culling (`resolve_spheres_a`, `support_for_spheres_a`, `resolve_sphere_synced`, `support_for_sphere_synced`, `support_for_sphere`). Static eviction/epoch invalidation uses **`cache.clear_static()`** so synced dynamic blocks stay intact (use `cache.clear()` only to wipe both).
- **Dense chains / fabric (`dynamics`, `spatial`):**
  - Reserve `sim.rebounds` for the body count before the first swept bounce with links to avoid an allocation. For an outgoing normal speed above 0.5 m/s, links reached by the impact limit their velocity correction during that tick to avoid adding kinetic energy.
  - `sim.config = DynamicsConfig { swept_constraints, island_broadphase }` reuses scratch buffers with zero steady-state allocs (disable `swept_constraints` for soft chains: linked bodies then do not bounce; enable `island_broadphase` to share one broadphase slice per island).
  - `vela::physics::spatial_hash::SpatialHash3D` handles unbounded coordinates (`build`/`build_a`, `for_each_pair`/`for_each_pair_a`, `visit_built_pairs`, in-place Gauss-Seidel `project_built`). Its arrays are public to read; lengths that do not fit panic, as do ranges past the particles in `scan_pure_range`/`scan_mixed_range` (the `_unchecked` pair skips the check). Pair callbacks are unordered (`i < j` and `j < i` both occur across cells) — skip bonded neighbors symmetrically with `i.abs_diff(j) == 1` rather than `j == i + 1` so opposite-order pairs are not double-pushed.
- **Articulated resting & solver (`articulated`):** `OrientedCapsule::resting_ends` + `add_resting` keep the outermost two coplanar contacts per flat face (including gravity-arriving ends within `dt`), paired with `flatten_seams` and `prune_unsupported_resting` for seamless tiled floors. `RootSolve` caches the 6×6 root Schur complement and `Link::axes` caches the world rotation matrix per step.
