---
name: tigerstyle
description: Enforce TigerBeetle TigerStyle engineering standards in Zig code — safety, performance, developer experience, zero runtime recursion, bounded loops, explicit allocators, and high assertion density. Use whenever writing, reviewing, or refactoring Zig code in this repository.
metadata:
  internal: true
---

# TigerStyle (Zig)

This repository follows [TigerBeetle's TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md), mechanically enforced in CI by `zig build style-check` (`tools/style_check.zig`) and `zig fmt --check`.

## Priority Order

Optimize strictly in order: **Safety → Performance → Developer Experience**.

## Hard Mechanical Rules (CI-Enforced)

1. **Line length:** Hard limit of **100 columns** across `src/`, `tools/`, and `build.zig`.
2. **Function length:** Hard limit of **70 lines** per function. Push `if`s up and `for`s down; split helpers along natural state/phase boundaries instead of stuffing logic into monoliths.
3. **Assertion density:** Global minimum **≥ 2 assertions per function** (`std.debug.assert`), and every file should maintain ≥ 1/fn.
   - **No tautologies:** Never pad counts with `assert(true)`, `assert(x == x)`, `assert(slice.len >= 0)` on unsigned types, or checks already guaranteed by the type system.
   - **Pair assertions:** Assert preconditions on entry, postconditions on exit, and invariants across state transitions and data-structure boundaries (producer + consumer).
   - **Split compound assertions:** Prefer `assert(a); assert(b);` over `assert(a and b);` so failures pinpoint the exact violated invariant.
4. **Formatting:** Always run `zig fmt src/ tools/ build.zig` and pass `zig fmt --check`.

## Safety & Control Flow

- **Zero runtime recursion:** Every parser, evaluator, lowerer, walker, and translator uses an explicit heap/stack worklist with a hard bound. Never recurse at runtime (comptime recursion is fine).
- **Explicit bounds on every loop:** Every `while` loop must have a clear, statically-reasoned upper bound or monotonic progress invariant.
- **Explicit allocator ownership & zero leaks:** Pass `gpa: std.mem.Allocator` explicitly; keep hot-path temporaries in scratch arenas reset per step; verify zero leaks with `std.testing.allocator`.
- **OOM atomicity:** Pair every fallible allocation with `errdefer` so partial mutations roll back cleanly on `error.OutOfMemory`.
- **Zero external dependencies:** Use only the Zig standard library (Zig `0.17.1`). Root `build.zig.zon` stays at `.dependencies = .{}`.
- **Handle all errors explicitly:** Never swallow errors silently with `catch {}` unless explicitly justified and documented; distinguish programmer bugs (`assert`) from operational/input errors (`error.*`).
- **Explicitly sized integers:** Prefer `u32`, `u64`, `i64` over `usize` in structs, file formats, and protocol boundaries (`@intCast` cleanly at slice-indexing edges so 32-bit targets like `wasm32` compile cleanly).
- **Initialize in place for large structs:** Avoid copying multi-KB structs on the stack; pass `out: *T` or use `init_in_place`.

## Performance

- **Design for throughput up front:** Think about memory layout (SoA / flat CSR / bit-packed words), cache locality, batching, and zero-allocation inner loops before micro-optimizing.
- **Keep hot paths allocation-free:** Reuse scratch buffers/arenas across BFS expansions and simulation steps.
- **Measure before claiming:** Benchmark against real specs and keep differential parity (`--tier compare` / Java TLC oracle) at 100% — never add spec-name shortcuts or semantic hacks.

## Naming & Style

- Use `snake_case` for functions, variables, and fields; `PascalCase` for types; units/qualifiers last (`state_count_max`, `elapsed_ms`, `buf_len`).
- Put positive conditions first (`if (ok) ... else ...`).
- Keep comments concise and explain *why* (invariants, subtle TLC parity rules), not *what*.

## Verification Checklist Before Finishing

```sh
zig build lint                 # fast staged guardrails (ast-grep, zlinter, zwanzig, jscpd)
zig build style-check          # zig fmt --check + TigerStyle assertion density
mise run test-cli              # fast debug core + CLI loop (or test-parser/eval/bfs/gpu/jit)
zig build test --summary all   # full ReleaseSafe gate (core + CLI + leaf tools/C-API/WASM)
```
