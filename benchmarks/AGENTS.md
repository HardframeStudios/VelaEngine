# AGENTS.md — Benchmarks & Performance Gates

> Extends root [`AGENTS.md`](../AGENTS.md) — all root rules still apply.

## No-Regression Gate (`vela-compare`)

- **No commit makes the engine slower.** Before committing engine code or shaders, run:
  `cargo run -p vela-compare -- <example>` (defaults to `garden`, `--features all`, `--seconds 90`, `--base` = `HEAD` if dirty / `HEAD~1` if clean; pass touched examples).
- Builds base and working copy, runs them in turns (≤90 s/example by default; `--base REV`, `--seconds N`), and answers `no difference`, `no difference above X %`, `faster`, `SLOWER` (exit 1), or `too noisy to tell`.
- An example without a `gpu` time is judged by the time of its whole frames, CPU and waits included: the tool says so, and it is no statement about the GPU. `--metric NAME` judges another time it prints (`--metric ai_ms swarm` for the worker pool), `--args "--benchmark"` passes arguments on to examples that print times only then.
- Everything is built before the first run, the base in a target folder of its own. Both follow `CARGO_TARGET_DIR`; working copies that share one do not mix their crates. `--build-only` builds both and stops: build first, then run the same command without it on a quiet machine.

## Recording Benchmarks (`--benchmark --save`)

- **Commit before benchmarking.** Commit code first so the clean commit hash (not `-dirty`) is recorded, then run `cargo run --release --example <name> -- --benchmark --save` on supporting examples → `benchmarks/<date>_<commit>_<hardware>.{json,md}` (`*-audio.{json,md}` for `audio`), then commit the results.
- Show live performance stats in visual examples for performance work, and report measured changes when finishing.
