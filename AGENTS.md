# AGENTS.md

## Toolchain

This repo locks Zig `0.16.0` via [`mise.toml`](mise.toml) and has **zero external dependencies**.

```sh
mise install        # installs Zig 0.16.0
mise run check      # style-check + tests + ReleaseSafe build
```

## Coding Standard

All Zig code in this repo follows **TigerStyle** (`.agents/skills/tigerstyle/SKILL.md`):
- `<= 100` columns, `<= 70` lines per function, `>= 2` non-tautological `assert()` per function.
- **Zero runtime recursion** — use explicit bounded worklists/stacks.
- **Zero memory leaks** — verified under `std.testing.allocator` and ASan on the C-ABI.
- **Zero spec-name hacks** — all behavior must match Java TLC semantics generally.

## Verification Gates

Run before every commit:

```sh
zig fmt --check src/ tools/ build.zig
zig build style-check
zig build test --summary all
```
