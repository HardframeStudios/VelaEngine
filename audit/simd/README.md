# CPU SIMD audit probes (agent/audit-simd)

Standalone crate (own workspace, own `target/`) that links `vela` with
`default-features = false, features = ["software"]`, so a rebuild touches only glam + vela core.

    cd audit/simd
    cargo build --release -j 6
    taskset -c 10 ./target/release/audit-simd <probe>      # pin to one P-core of the i9-14900K

Probes: `parity`, `conserv`, `f16`, `rcp`, `cull`, `thread` (pin with `taskset -c 0-15`),
`epos`, `splat`, `fma`, `threshold` (pin with `taskset -c 0-15`), `xcrate` (compare with `CARGO_PROFILE_RELEASE_LTO=fat CARGO_TARGET_DIR=target/lto`), `ap` (run under `strace -f -c`), `all`.
Syscalls per garden frame: `garden_60.strace`, `garden_240.strace` (strace -f -c of `garden --headless --benchmark --frames 60|240 --warmup 5`; 11 configs per run).
