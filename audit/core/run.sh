#!/usr/bin/env bash
# Usage: audit/core/run.sh churn 10000 100000 | fuzz_rows 0 60 | fuzz_motion | readers 100000 | neighbours
# churn:   CASE="pair" one case, FRAMES=1500 length, LOG=1 adds the variant that never repairs the order.
# accept:  camera and spawn+despawn frames of both engines, interleaved: the acceptance numbers.
# readers: RESTING=1 makes the casters movable, so static shadow pages bake them.
set -euo pipefail
cd "$(dirname "$0")"
base=target/base
if [ ! -d "$base" ]; then
    mkdir -p "$base"
    git -C ../.. archive "${BASE:-7ee3d55}" | tar x -C "$base"
    # Two versions of one package can only share a lockfile under different numbers.
    sed -i '0,/^version = "0.1.11"/s//version = "0.1.10"/; s#path = "crates/#path = "../../../../crates/#' "$base/Cargo.toml"
fi
cargo build --release -j 6 --bin "$1"
exec "./target/release/$1" "${@:2}"
