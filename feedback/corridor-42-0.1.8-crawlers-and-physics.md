# Corridor 42 — Vela 0.1.8 physics, `SpatialHash3D`, `DynamicsConfig`, `Character::try_climb` & `physics::crawlers`

## Confirmed wins in 0.1.8

- `SpatialHash3D` (`vela-physics 0.1.3`) cleanly replaced `vela-fluid::Liquid` for every-bead worm separation (`src/swarm.rs`). Splitting `build_a(&points, max_diameter)` from `visit_built_pairs` allowed true in-place Gauss-Seidel contact + Coulomb friction + upper-worm thrust transfer on unbounded 3D coordinates with variable worm radii, zero pair-capacity retries, and zero steady-state allocations — letting Corridor 42 drop the `"liquid"` (`vela-fluid`) feature completely.
- `DynamicsConfig { swept_constraints: false, island_broadphase: true }` resolved the hanging cloth cost reported in `corridor-42-0.1.7-chains.md` (`src/linen.rs`).
- `Character::try_climb` resolved the rounded-lip cross-collider stair stall reported in `corridor-42-0.1.7-stairs.md`, letting Corridor 42 replace its custom lip raycast workaround while keeping `ascend_baked_stairs_without_jumping` green.

## Reusing `physics::crawlers` inside full `LightingPipeline` games

Repro: attempt to embed `vela::physics::crawlers::Colony` and `vela::crawlers::render::Renderer` (`examples/worms`) directly inside an existing `LightingPipeline` FPS scene with multi-storey baked `SpatialWorld` geometry, clustered `RectAreaLight`s, local shadows, TAA, and variable-radius worms.

Current constraints preventing direct drop-in:
1. `Colony::step(&mut self, goal: Vec3A)` hardcodes `HZ = 60.` (no `dt` argument), `POINTS = 14`, single uniform `radius`, and a `≤32` flat-ground `y = 0` extruded-`Block` `Field` (`crates/vela-physics/src/crawlers/terrain.rs`). It cannot collide with arbitrary multi-storey `SpatialWorld` triangles, ceilings, or dynamic doors.
2. `crawlers::render::Renderer` creates its own standalone `wgpu::Device`, MSAA 4× targets, and Phong/sun/ACES shader (`src/shaders/crawlers.glsl`), bypassing `LightingPipeline` (losing clustered lights, `RectAreaLight`, local shadows, PBR materials, GTAO, TAA, and motion vectors).

Suggestions:
- Export the reusable chain-dynamics primitives (`Colony::links` NEON/portable parity solver, `WormFrame::transport`, and a small per-bead pad-traction / zero-sum curvature step helper) independently of `Field` and `CrawlerView`, accepting arbitrary per-bead support normals (`SpatialWorld`), `dt`, and variable per-worm radii.
- Optionally add a `SpatialHash3D` in-place Gauss-Seidel helper (`project_built` or documented pattern with `build_a` + `visit_built_pairs`) alongside `SphereGrid::project` so multi-room / large-world colonies don't need a dense world-sized `SphereGrid`.

## Follow-up: Direct `Colony` + `crawlers.glsl` integration inside `LightingPipeline`

Corridor 42 subsequently deleted its custom humanoid stalker / `GpuSkin` implementation and directly adopted `vela::physics::crawlers::Colony` (`features = ["crawlers"]`, 600 worms, exact `Settings::default()` gait) paired with a build-time `crawlers.glsl` pass inside `LightingPipeline`'s `effects` HDR hook (shared across bodycam and 1P86 rifle scope views, dropping `"texture-encode-bc"` and 8,100 skinning bones).

Remaining ergonomic friction when embedding `Colony` + `crawlers.glsl` inside an existing `LightingPipeline` game:
1. **Sliding domain / recentering:** `Colony` exposes `points`, `previous`, `center`, `target`, `blast`, and `pending_blast` as `pub` fields, which allowed implementing a seamless sliding corridor window (`shift_colony_z`) along a 60 m hallway with 2 corridor-wall `Block`s. A built-in `Colony::shift_origin(&mut self, delta: Vec3A)` helper would make sliding arenas first-class and avoid missing internal fields if new ones are added.
2. **Ceiling height on `Field`:** `Field` clamps `p.y <= limit - radius` with no separate `ceiling` parameter, so indoor corridors must clamp `points[i].y` and upward `velocities[i].y` after `Colony::step`. Adding an optional `ceiling: Option<f32>` to `crawlers::Settings` would prevent indoor wall-climbing worms from poking through ceilings cleanly before the second length-constraint pass.
3. **Damage-scaled scatter:** `Colony::scatter(origin)` reads `self.settings.scatter_speed` directly; adding `Colony::scatter_scaled(&mut self, origin: Vec3A, speed: f32)` avoids temporarily mutating and restoring `settings.scatter_speed` per ballistic weapon hit.
4. **Reusable `LightingPipeline` crawler HDR pass:** `crawlers::render::Renderer` is still coupled to standalone `CrawlerView` (`wgpu::Device`, 4× MSAA, room box, ACES tonemap). Exporting `WormFrame::transport`, `Spine` packing, and a `LightingPipeline`-compatible linear HDR pass (testing reverse-Z `screen.depth_view`, reading `RenderList::clip` + scene lights, skipping `finish()` tonemap) would let any `LightingPipeline` game drop in `examples/worms` visuals with ~10 lines of glue.

## Follow-up 2: Full-building multi-storey `SpatialWorld` crawlers (`Colony::links` + `SpatialHash3D`)

To let 600 crimson `examples/worms` pursue the player across all 3 storeys, all 3 stairwells (including open-riser steel treads), doorways, forced hinged doors, and the flooded basement without `Field`'s `[-limit, limit]` box boundary, Corridor 42 moved simulation to Vela's standalone `Colony::links` (NEON SIMD) + `SpatialHash3D::build_a`/`visit_built_pairs` + batched per-worm `SpatialWorld::query` + `narrowphase::point_triangle`.

Concrete engine improvements noticed while building this:
1. **`Shape::Triangle` sphere fast path in `Capsule::separation` (`crates/vela-physics/src/narrowphase.rs:259-311`):** Even when `half_segment == 0.` (pure sphere), `Capsule::separation` unconditionally computes `(b - a).cross(c - a).try_normalize()` and a full Möller–Trumbore `ray.triangle(tri)` before calling `point_triangle(lo, tri)`. Adding an early `if self.half_segment == 0.` branch using `point_triangle` directly (plus a `Sphere::contact_triangle` helper) avoids 3–4× wasted work for sphere swarms/particles/worms.
2. **Any-hit / shadow ray helper (`SpatialWorld::raycast_any`):** `PreparedRay::new` and `trace_prepared` being `pub` made early-exit LOS trivial (`return -1.0` on first hit), and wrapping that as a built-in `SpatialWorld::raycast_any(origin, dir, limit, filter) -> bool` (including `self.dynamic`) would benefit AI sight checks and audio occlusion alike.
3. **`SpatialHash3D` symmetric bonded-pair note:** Because `visit_built_pairs` iterates in hash-sorted bucket order rather than particle index order, chains using `SpatialHash3D` must skip bonded neighbors symmetrically (`i.abs_diff(j) == 1 && worm_of[i] == worm_of[j]`), unlike `SphereGrid::project`'s one-sided `i == j + 1`. Worth noting in `SpatialHash3D`'s doc comment.
4. **High-poly architectural `SpatialWorld` meshes vs. small-sphere swarms:** When static render meshes (`append_colliders`, ~2M triangles total) are queried directly by 600 × 14 = 8,400 small spheres (`r = 0.047 m`), dense prop/trim cells (radiators, pipe clamps, doorframes) can contain 1,800–5,300 micro-triangles per `0.5 m` cell, driving naive per-bead `point_triangle` checks to >20 ms/frame and allowing heavy piles to crush beads through zero-thickness floor triangles. Merging static triangles lazily per visited `0.32 m` voxel into compact one-sided `old_p`-aware `PlanePatch`es reduced static world contact time by >23× (from ~23 ms down to ~1.0 ms/frame) while completely eliminating floor tunneling. A built-in optional static voxel/plane-patch cache or decimated collision-mesh helper in `vela-physics` would let large particle/crawler/debris swarms collide against full-detail levels out of the box.
