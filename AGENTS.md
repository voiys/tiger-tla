# AGENTS.md

## Toolchain

This repo locks Zig `0.17.1` via [`mise.toml`](mise.toml) and has **zero external dependencies**.

```sh
mise install        # installs Zig 0.17.1
mise run check      # style-check + tests + ReleaseSafe build
```

## Coding Standard

All Zig code follows **TigerStyle** (`.agents/skills/tigerstyle/SKILL.md`), mechanically gated by `.githooks/pre-commit`, `zig build lint`, and `zig build style-check`:
- New files are capped at `<= 1,000` lines (split warning at `750`); legacy monoliths may only shrink — extract new logic into focused `<= 1,000`-line sibling modules.
- **Zero memory leaks** (`std.testing.allocator` + ASan on C-ABI) and **zero spec-name hacks** (general Java TLC semantics only).

## Design Specs (`proofs/tla/`)

Before implementing nontrivial concurrent, recovery, persistence, symmetry, or stateful protocol changes, model the protocol first in `proofs/tla/` (`<Name>.tla` + `<Name>.cfg`), verify invariants are non-vacuous (`ttla quality` / negative mutant or `ttla mutate --oracle-only`), and register it in [`proofs/tla/suite.json`](proofs/tla/suite.json) with exact `min_distinct` / `max_distinct` bounds:

```sh
mise run verify-specs    # runs ./zig-out/bin/ttla suite proofs/tla/suite.json (~0.6s)
```

## Verification Gates

Fast inner loop:
```sh
mise run test-parser                                        # ~8s debug (parser/lexer/AST/PlusCal)
zig build test-gpu -Doptimize=debug -Dtest-filter="pattern" # ~9s debug filtered (or test-core/eval/bfs/jit)
mise run test-cli                                           # core engine + ttla CLI (skips SDK/WASM/leaf tools)
zig build lint                                              # pre-commit guardrails (ast-grep, zlinter, zwanzig, jscpd)
```

Full gate before handoff / release:
```sh
zig build style-check
zig build test --summary all   # or mise run test-extras for leaf tools/C-API/WASM
```

## Performance & Scaling Gate

Target base environment is **1 core / <= 1 GB RAM** (`500 MiB` 1w jail in `scale`, `--max-rss-mb 512` on `canary` & `wild`), with multicore scaling enforced per workload class (`wide_bfs >= 0.75/0.70/0.65`, `giant_init >= 0.65/0.55/0.45`, `liveness_action >= 0.65/0.55/0.45`, `deep_narrow >= 0.55/0.45/0.35` at `2/4/8+` workers) and anchored against `origin/main` 1w COST (`<= 1.15x` wall, `<= max(1.25x, +16 MB)` RSS).

Before claiming perf/compiler/runtime work is green, run ABABAB `--base` duels (never `--no-baseline`):
```sh
zig build perf-gate -- --tier canary --workers 1 --max-rss-mb 512 --base /path/to/base-ttla --rounds 3
zig build perf-gate -- --tier canary --workers 8 --max-rss-mb 512 --base /path/to/base-ttla --rounds 3
zig build perf-gate -- --tier wild --workers 1 --max-rss-mb 512 --base /path/to/base-ttla --rounds 2
zig build perf-gate -- --tier scale --workers-list 1,2,4,8 --base /path/to/base-ttla --enforce-scale
```
- When `workers > 1`, `canary`/`wild` compare `wall_ms` (and fail CPU inflation `> 1.35x` without wall speedup).
- Promote a tiny `<50 ms` synthetic repro into `bench/holdout/` for every real-world cliff caught.

## Release

See [`docs/RELEASING.md`](docs/RELEASING.md) for the full release checklist. Keep `origin` on GitHub (TanStack Source mirrors via GitHub sync at `https://source.tanstack.com/@voiys/tiger-tla`). After releasing, sync the TanStack Source profile skill (`https://source.tanstack.com/skills/voiys/tiger-tla`):

```sh
mise run publish-skill-dry   # preview via src skill publish ./skills/tiger-tla --dry-run
mise run publish-skill       # publish changed files from skills/tiger-tla
```
