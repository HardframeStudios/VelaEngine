# Shadow audit probes (agent/audit-shadows, master 25465df)

Audit-only changes (never for master):
- `forward_lit.glsl`: DebugView::CacheStatus + LDR returns raw CSM visibility; negative
  `pcf_radius_texels` switches the 9-tap tent to a receiver-plane depth bias (RPDB).
- `examples/garden.rs`: `AUDIT_RPDB=1` negates `pcf_radius_texels`.
- `src/lighting.rs`: `AUDIT_SLOTS=1` prints per-slot GPU scratch bytes each frame.
- `src/lighting_shadows.rs`: `AUDIT_NO_SHRINK=1` disables the immediate large-scratch release.

Commands:
- `cargo run --release -j 6 --example audit_shadows -- <revision|classify|cascades|bias|penumbra|cache|sun|stability|splits|all>`
- `AUDIT_NO_WALLS=1 [AUDIT_RPDB=1] cargo run --release -j 6 --example audit_shadows_gpu -- -0.05 0.0`
- `[AUDIT_RPDB=1] target/release/examples/garden --headless --benchmark --single --frames 240 --no-hud`
- `AUDIT_SLOTS=1 target/release/examples/garden --headless --benchmark --single --frames 300 --no-hud --camera-move 2> slots.err`

Outputs in `out/`.
