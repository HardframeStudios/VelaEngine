# Corridor 42 — native chain and fabric simulation (0.1.7)

Repro: `cargo run -- --bench swarm --size 640x360 --frames 240 --warmup 10` on Apple Silicon. Set `form.contact_stride: 1` in `assets/world/swarm.ron` to sample all 4,800 spine nodes. Profile the ascent hold with macOS sample. Of 467 samples in the game's separation pass, 423 were in `vela_fluid::Liquid::neighbors`; the full swarm step took roughly twice as many samples as separation. This is a CPU hotspot, not a correctness failure. The game now hashes a subset of contact anchors.

Consider a reusable compact proximity-only API for `refresh_neighbors` clients: emit index pairs without pressure gradients/weights or full parcel data and support visiting pairs directly with no capacity/retry loop. Test against `Liquid` on negative coordinates, dense coils and coincident nodes. A native capsule-chain constraint primitive could also share broadphase work across a chain.

Fabric repro: see `src/linen.rs` and `cargo test baked_panels_bend`. Each 4×7 pinned lattice uses `Dynamics` with distance links. Solving every link against the building BVH is unnecessary in open space; the game supplies a player-only local world. An opt-in island broadphase or unswept distance projection plus one collision pass per node would make larger cloth islands easier to support without giving up the default swept constraints.
