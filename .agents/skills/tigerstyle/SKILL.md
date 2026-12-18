---
name: tigerstyle
description: Enforce TigerBeetle TigerStyle engineering standards in Zig code — safety, performance, developer experience, zero runtime recursion, bounded loops, explicit allocators, and high assertion density. Use whenever writing, reviewing, or refactoring Zig code in this repository.
metadata:
  internal: true
---

# TigerStyle (`tiger-tla`)

Read the vendored upstream spec verbatim before writing or reviewing Zig code:
- [`TIGER_STYLE.md`](TIGER_STYLE.md) — vendored unmodified from `tigerbeetle/tigerbeetle@45b27bacd72db46881371549109d09e43a7057f1` (Apache-2.0).

## Repo-Specific Deltas vs. Upstream TigerBeetle

Everything in `TIGER_STYLE.md` applies verbatim except these concrete `tiger-tla` realities:

1. **Dynamic allocation:** State spaces are unbounded at startup, so `ttla` passes explicit `gpa: std.mem.Allocator`, pairs fallible mutations with `errdefer` for OOM atomicity, keeps hot-path temporaries in per-step scratch arenas, and verifies zero leaks under `std.testing.allocator` + C-ABI ASan.
2. **Toolchain & zero-dep core:** Zig `0.17.1` stdlib only; root `build.zig.zon` stays at `.dependencies = .{}`.
3. **32-bit portability (`wasm32`):** Use explicit widths (`u32`, `u64`, `i64`) in structs, file formats, and protocol boundaries (`@intCast` cleanly at slice-indexing edges).
4. **General TLC parity:** Zero spec-name shortcuts or semantic hacks — all behavior must match Java TLC generally (verified via `--tier compare`, VOPR fuzzer, and FuzzTLA).
5. **Mechanical gates (do not rely on prose):** Line length (`<= 100`), function length (`<= 70`), new file length (`<= 1,000`, split warning at `750`), assertion density/tautologies, recursion ratchets, and clone ratchets are enforced mechanically by `.githooks/pre-commit`, `zig build lint`, and `zig build style-check`.

## Verification Commands

```sh
zig build lint                 # fast staged guardrails
zig build style-check          # zig fmt --check + assertion density
mise run test-parser           # or test-eval / test-jit / test-gpu / test-bfs (~8–40s debug)
zig build test --summary all   # full ReleaseSafe gate
```
