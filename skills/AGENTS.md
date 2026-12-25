# AGENTS.md — Vela Skills (`skills/`)

> Extends root [`AGENTS.md`](../AGENTS.md). Lives in `skills/` (outside `skills/vela/`) so `npx skills add --skill vela` does not bundle engine-contributor rules.

## Content Rules (Minimal, Zero Fluff)

- **Audience:** agents building an application on Vela (not engine contributors).
- **Facts, code, and math only:** exact signatures, types, import paths, feature gates, units, defaults, limits, formulas, edge cases, and what breaks. No prose filler, marketing adjectives, changelog commentary, or generic knowledge the model already knows.
- **Imperative + brief why:** state non-obvious footguns with a short reason instead of bare ALL-CAPS `ALWAYS`/`NEVER`/`MUST`.
- **Single source of truth:** never duplicate facts across `SKILL.md` and `references/`. Rewrite existing lines before adding new ones; leave untouched if a change alters nothing for an application.
- **Omit:** benchmark timings, test hardware, engine internals, ISA names, demo controls, test coverage, and history (`benchmarks/`, doc comments, `CHANGELOG.md`, or commits).

## Agent Skills Spec (`agentskills.io` & `skill-creator`)

- **Layout:** `skills/<name>/SKILL.md` (required) + optional `references/`, `scripts/`, `assets/`. Never put agent-needed docs in `README.md`, `metadata.json`, or `_`-prefixed files inside `skills/<name>/` (`npx skills add` strips them). Keep any `evals/` at the skill root (excluded on packaging).
- **Frontmatter (`SKILL.md`):** Unix LF (`\n`, no BOM), `---` on line 1. Strict top-level keys: `name`, `description` (required); optional `license`, `compatibility` (≤500 chars), `metadata` (`map<string, string>`). Omit non-portable `allowed-tools` and vendor-specific keys.
  - `name`: 1–64 chars ASCII `[a-z0-9-]`, no leading/trailing `-` or `--`, must match parent dir (never rename an existing skill).
  - `description`: 1–1,024 chars (target ~80–140 words; never exceed 1,024 chars), quoted or YAML block scalar, **no `<` or `>`**. All triggering belongs here: state **what it does + when to use it** (slightly pushy so models don't undertrigger on quick lookups/fixes) plus **skip boundaries** for unrelated engines/crates.
- **Progressive disclosure:** keep `SKILL.md` minimal (<500 lines: cross-cutting invariants + 1-hop index of *which* `references/*.md` to read and *when*); load only relevant `references/*.md` using forward-slash relative paths; keep references **1-hop from `SKILL.md`** (avoid multi-hop lateral link chains); add a top TOC (`## Contents`) if >100 lines; avoid packing unrelated facts into >400-char lines.
- **Bundled scripts (if added):** run with `--help` first as black-box tools rather than reading source into context.
