# AGENTS.md — Tests, Lint & Browser Checks

> Extends root [`AGENTS.md`](../AGENTS.md) — all root rules still apply.

## Test Layout

- **Essential, fast checks only:** libraries set `[lib] test = false`; minimize unit tests; no long-running tests.
- **New test = module, not a new top-level file in `tests/`** (each top-level file relinks the engine):
  - `tests/cpu/` — pure CPU checks.
  - `tests/gpu/` — GPU checks (device & read-back via `support` → `tests/shared/gpu.rs`).
  - `tests/threads/` — exclusive access to the global worker pool.
  - `crates/*/tests/suite` — crate integration tests (`vela-physics`: add under `suite/` and mount in `tests/queries.rs`).

## Commands

- **Tests:** `cargo test --workspace --all-features --tests --no-fail-fast -j 6` (`--tests` skips linking examples; `--no-fail-fast` runs the remaining suites after one fails).
- **Doctests:** `cargo test --doc -p vela-audio -p vela-ui` (only crates with runnable doctests).
- **Lint (before finishing, <1 min):** `cargo run -p vela-lint` (`fmt`, `default`, `all`, `reduced`). Add any reduced feature set that broke to `REDUCED` in `tests/lint/src/main.rs`.
- **Feature-isolation lint (only after moving code between features, ~10–15 min):** `cargo run -p vela-lint -- each` (checks every `vela-lighting` feature w/ `gpu` and every `vela-engine` feature solo; bare `--no-default-features` is not checked by `vela-lint`).
- **Browser gate (after changing browser-run engine code; slow: wasm + Chrome):** `cargo run -p vela-web-tests` — steps: `lint` (`tests/web/clippy/clippy.toml` bans wasm-panicking `std` clocks/sleeps/threads), `cpu` (Node), `shaders` (every engine WGSL compiled by Chrome), `chrome` (one read-back frame), `host` (`examples/web` on `vela-web`). Pass step names after `--` to run a subset. Requires `rustup target add wasm32-unknown-unknown`, `wasm-bindgen-cli` matching `Cargo.lock`, Node, and Chrome.
