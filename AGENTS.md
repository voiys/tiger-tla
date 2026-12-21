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

## Release

See [`docs/RELEASING.md`](docs/RELEASING.md) for the full release checklist. Keep `origin` on GitHub (TanStack Source mirrors via GitHub sync at `https://source.tanstack.com/@voiys/tiger-tla`). After releasing, sync the TanStack Source profile skill (`https://source.tanstack.com/skills/voiys/tiger-tla`):

```sh
mise run publish-skill-dry   # preview via src skill publish ./skills/tiger-tla --dry-run
mise run publish-skill       # publish changed files from skills/tiger-tla
```
