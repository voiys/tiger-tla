# Lean 4 Abstract Certificates (`Std`-only)

Pinned toolchain: `leanprover/lean4:v4.37.1` (see [`lean-toolchain`](lean-toolchain)).

## Verification Status

Run from the repository root with the pinned mise toolchain. Check that the audit
reports only standard axioms and no `sorryAx`.

```sh
(
  set -e
  mkdir -p .zig-cache/lean
  export LEAN_PATH="$PWD/.zig-cache/lean"
  cd proofs/lean
  lean -o "$LEAN_PATH/FieldBijection.olean" FieldBijection.lean
  lean -o "$LEAN_PATH/PorSoundness.olean" PorSoundness.lean
  lean Audit.lean
)
```

## Files

- [`FieldBijection.lean`](FieldBijection.lean): Abstract round-trip and injectivity theorems
  for unsigned and signed-offset packed fields (`encode`/`decode`).
- [`PorSoundness.lean`](PorSoundness.lean): Abstract Peled C0–C3 ample-set commutation and
  invisibility lemmas on finite labeled transition systems.
- [`Audit.lean`](Audit.lean): `#print axioms` audit list for all exported theorems.

## Explicit Non-Claims

These certificates prove **abstract mathematical formulas only**. They do **NOT** prove:

1. Zig compiler or machine-code codegen correctness of `src/bitpack_ir.zig` or `src/por.zig`.
2. Completeness or soundness of AST/CoreIR static read/write mask extraction.
3. 128-bit fingerprint collision freedom in the BFS visited state set.
4. Concurrency, atomic memory ordering, or lock-free progress guarantees (covered separately
   by the TLC models in `proofs/tla/`).
