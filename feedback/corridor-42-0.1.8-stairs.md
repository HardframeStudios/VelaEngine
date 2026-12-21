# Corridor 42 — `Character::try_climb` edge cases, vela-physics 0.1.3 / Vela 0.1.8

`Character::try_climb` (`ClimbOutcome` / `ClimbRejection`) fixed the cross-collider rounded-lip stall reported in `corridor-42-0.1.7-stairs.md` and made debugging dramatically easier. However, testing all 9 stair flights in `assets/world_heat.vela` (North, Central, and South stairwells across walk, sprint, crouch, and `±15°..±25°` wall-brushing approaches) exposed four edge cases in `crates/vela-physics/src/character.rs::try_climb_inner`:

## 1. Open-riser narrow metal treads fail at `yaw = 0°` (`Rejected(UnwalkableLanding)`)

Repro: `Central F1->F2 lo` (`start = (6.8, 1.22, 3.00)`, walk `+X`) and `Central F1->F2 hi` (`start = (10.5, 2.88, 5.30)`, walk `-X`), capsule `radius = 0.35`, `half_segment = 0.55`, `step_height = 0.25`, `slope_limit = 45°`.

`mat_34_stair_diamond_plate` has thin open-riser treads only `~0.065 m` deep (`x = 7.38..7.44`, `y = 1.388`) separated by `~0.19 m` open-air gaps down to Floor 1 (`y = 1.22`), plus occasional diamond-plate bumps with `normal.y ≈ 0.56`. When the bottom hemisphere contacts Step 1's nosing at `feet.x = 7.09` (`normal = (-0.828, 0.560, 0.0)`), `try_climb_inner` probes at fixed offsets `0.35r` (`+0.12 m`), `0.65r` (`+0.23 m`), and `1.0r` (`+0.35 m`): `0.35r` and `0.65r` undershoot in front of the tread, while `1.0r` overshoots (`7.47`) straight into the open air gap behind the `6.5 cm` steel plate — stalling Step 1 on every gait (`walk`, `sprint`, `crouch`).

Suggested fix: compute the exact bottom-hemisphere lip contact point from `hit.contact.normal`:
```rust
let sphere_center = body.center - Vec3::Y * body.half_segment;
let contact = sphere_center - normal * body.radius;
let lip_inward = Vec3::new(-normal.x, 0.0, -normal.z).normalize_or_zero();
```
and probe tightly past `contact` along `lip_inward` (e.g. `0.01..0.18 m`, plus small `±0.03 m` lateral offsets to sidestep diamond bumps/rebar) instead of only coarse fractions of `radius`. This also fixes rubble/rebar-edged steps (`Central B->F1` `broken_rebar`, `South B->F1` `stair_rubble`).

## 2. Grazing vertical walls (`|normal.y| ≈ 1e-6..1e-4`) poison both vertical sweeps

Repro: walk up `North B->F1`, `Central B->F1`, or `South B->F1` at `±15°` while brushing the stairwell side wall (`mat_00_wall_panel_concrete_face`).

1. **Upward sweep (`+up`):** `world.sweep_capsule(body, Vec3::Y * max_up, filter)` returns the grazing vertical wall at `fraction = 0.0` whenever floating-point mesh tilt yields `normal.y < 0` (observed `normal = Vec3(-1.0, -2.72e-6, 0.0)`), immediately returning `Rejected(BlockedHeadroom)` despite open air overhead.
2. **Downward sweep (`-up`):** `world.sweep_capsule(body, -up, filter)` returns a grazing vertical wall with tiny positive tilt at `fraction = 0.0` (observed `normal = Vec3(0.831, 0.000398, 0.556)` on `South B->F1`), causing `try_climb_inner` to treat it as a landing at `rise = step_height + skin` → `Rejected(RiseOutOfRange)` (or `normal.y <= 0` → `Rejected(UnwalkableLanding)`).

Suggested fix: use `world.sweep_capsule_hits` (matching `Character::step`'s own ground-snap logic at `character.rs:330`) on both `+up` and `-up`, ignoring grazing nearly-vertical contacts (`|normal.y| < 0.05` when `depth <= skin * 2 + tol`).

## 3. No horizontal wall sliding during the lifted forward sweep (`Rejected(BlockedForward)`)

Repro: brush any stairwell side wall or handrail at `±15°..±25°` while ascending.

`try_climb_inner` calls a single `world.sweep_capsule(body, forward, filter)` without projecting `forward` tangentially along steep side walls (`fraction = 0` → `BlockedForward`), and does not clear `skin` horizontally away from the wall before sweeping `-up`. Running 2–3 horizontal collide-and-slide iterations (keeping only motion with positive dot product along `forward`) lets players glide smoothly up stairs while brushing walls/handrails while still blocking head-on or angled tall obstacles.

## 4. Wall-mounted cylindrical handrails / conduits cap vertical lift at `fraction ≈ 0`

Repro: `South F1->F2 hi` at `(9.79, 3.15, 37.64)` brushing wall conduit `Bay/0/mat_91_electrical_ussr` (`normal = Vec3(-0.127, -0.298, -0.946)`, protruding `1.6 cm` off the `+Z` wall).

During `+up`, the capsule's shoulder hits the underside of the `1.6 cm` conduit (`-threshold < normal.y < -0.05`), capping `up_dist` to `0.0003 m`. Allowing a small, swept sideways clearance shift (`≤ 0.08 m`, strictly perpendicular/non-forward) off steep side overhangs (`normal.y > -threshold`) while still stopping strictly on real ceilings/soffits (`normal.y <= -threshold`) eliminates snagging on handrails and wall pipes without weakening low-ceiling checks.
