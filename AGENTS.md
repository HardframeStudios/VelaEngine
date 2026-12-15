# Vela — mandatory rules

- **Speed comes first.** Benchmark hot paths before and after changes. Use any measured optimization, including custom allocators, SIMD, assembly or `unsafe`. Document safety invariants and provide portable fallbacks. Keep builds fast.
- **Preallocate.** Reserve known sizes (`with_capacity`), reuse buffers instead of reallocating, and never grow `Vec::new()` by pushing. Benchmark it.
- **Commit before benchmarking.** Commit code first, then run `--benchmark --save` so the tested commit hash enters `benchmarks/<date>_<commit>_<hardware>.{json,md}`, then commit the results.
- **One technology = one Rust crate.** Keep the core in one crate. Gate optional capabilities and dependencies behind additive Cargo features. Preserve `--no-default-features`.
- **Open, Three.js-style API.** Favor scene graphs, composable objects and fluent methods. Make every engine type, field, function and method publicly reachable. No private or crate-only APIs. Expose native handles and hooks directly.
- **Idiomatic Rust, not C in Rust.** Prefer slices, iterators, pattern matching, `Option`/`Result` combinators, and native stdlib methods (`chunks`, `as_chunks`, `zip`, `retain`, `fill`, `copy_from_slice`, `div_ceil`, `saturating_*`) over C-style index loops, sentinel values, and raw pointers unless a benchmark proves the low-level form faster.
- **No `unwrap()` or `expect()`**, including in tests, examples and build scripts. Propagate errors with `?` or handle them explicitly.
- **No `#[allow(...)]` or `#[expect(...)]` lint suppressions**, including `#[allow(clippy::too_many_arguments)]`, `#[allow(dead_code)]`, and `#[allow(unsafe_code)]`. Fix the design instead (for example, group parameters into typed structs). Enforced by workspace `[workspace.lints.clippy]` and `clippy.toml`.
- **1,000 lines maximum per production file.** Split by responsibility before exceeding the limit.
- **GLSL (`#version 450`) and TSL (Rust arena)** for authored GPU shaders, compiled through `vela-shader`'s common `ShaderContract` → WGSL → `wgpu` (build-time for engine shaders, build-time or runtime for custom materials).
- **Visual examples first.** Put runnable demos in root `examples/`. Show live statistics for performance work. Minimize unit tests; keep essential, fast automated checks in separate integration crates under `tests/` (no long-running tests).
- **Always enable `devtools` in all applications and examples by default.** Keep `"devtools"` in `default` features and in every `[[example]]` `required-features`, and wire DevTools into every runnable application/example so `cargo run --release --example <name>` (as well as `--features="devtools"`) always runs with `devtools` enabled.
- Before finishing, run formatting, Clippy, affected feature combinations and relevant examples (with `devtools` enabled). Report results and measured performance changes.
