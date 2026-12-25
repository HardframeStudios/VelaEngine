# AGENTS.md

Vela (Rust 2024): core `vela-engine` (`src/`, lib `vela`), subsystems `crates/vela-*`, demos `examples/`, tests & runners `tests/`.

## Linked Guides (read before acting)

- **Tests, lint & browser checks:** [`tests/AGENTS.md`](tests/AGENTS.md) — read before adding tests, running suites, moving code between features, or changing browser-run code.
- **Benchmarks & perf gates:** [`benchmarks/AGENTS.md`](benchmarks/AGENTS.md) — read before committing engine/shader code (`vela-compare`) or recording benchmarks (`--benchmark --save`).
- **Skills:** [`skills/AGENTS.md`](skills/AGENTS.md) — read before loading or updating `skills/vela/` (load only relevant references; update alongside code).

## Core Rules

- **Speed first:** benchmark hot paths before/after; measured opts (custom allocators, SIMD, asm, `unsafe`) allowed with safety invariants & portable fallbacks; keep builds fast. No commit makes the engine slower.
- **Preallocate:** `with_capacity`, reuse buffers, never grow `Vec::new()` by pushing; benchmark it.
- **One tech = one crate:** gate optional capabilities & dependencies behind additive Cargo features; preserve `--no-default-features` (not checked by `vela-lint`).
- **Open Three.js-style API:** scene graphs, composable objects, fluent methods; `pub` everywhere (incl. fields; no private/`pub(crate)`/`pub(super)` APIs); expose native handles & hooks.
- **Idiomatic Rust:** slices, iterators, pattern matching, `Option`/`Result` combinators, stdlib (`chunks`, `as_chunks`, `zip`, `retain`, `fill`, `copy_from_slice`, `div_ceil`, `saturating_*`) over index loops, sentinels, raw pointers unless benchmarked faster.
- **No `unwrap()`/`expect()`** (incl. tests, examples, `build.rs`; `?` or explicit handling). **No `#[allow(...)]`/`#[expect(...)]`**—fix design (typed structs; `[workspace.lints.clippy]` + `clippy.toml` ≤7 args; `#[expect]` banned by policy).
- **No magic numbers in configurable APIs:** public typed options/fields with `Default`. **≤1,000 lines/production file** (split by responsibility).
- **Shaders:** authored GLSL `#version 450` & TSL (Rust arena) → `vela-shader` `ShaderContract` → WGSL → `wgpu` (build-time engine; build-time/runtime custom).
- **wasm32:** `cargo check` passes on panicking `std` clocks/sleeps/threads—use `vela_time::Instant`, never block.
- **Visual examples first:** runnable demos in `examples/` with live stats; keep `"devtools"` in `default` & every `[[example]]` `required-features`, wired into every app/example.

## Before Finishing

- Run `cargo run -p vela-lint` (<1 min) and affected examples (`cargo run --release --example <name>`, `devtools` on; add `--all-features`/required features if not in `default`).
- Report check results and measured performance changes.
