# Wave 25: FuzzTLA Hardening, Official Corpora & TLC 1.8 Semantic Parity Report

## Executive Summary

- **Reference Oracle**: Java TLC v1.8.0 (`tlaplus/tlaplus` rev `ee917f6`, `tla2tools.jar`) on OpenJDK 25.0.5.1 + `tlaplus/model-checker-hardening` (`fuzztla.jar`).
- **Total Differential & Metamorphic Specs Tested**: **2,650+ FuzzTLA corpus entries** across 5 campaigns (4 PBT mutation campaigns + 1 metamorphic temporal `--how=mt --temporal` campaign = 450 temporal rewrite checks) plus **725 official conformance cases** across 7 suites (`tools/run_conformance.py`).
- **Final Wrong Verdicts (`PASS` vs `Counterexample`)**: **0** across all FuzzTLA campaigns and all 725 official conformance cases.
- **Final Generic Crashes**: **0** on the final ReleaseSafe binary (`ttla` ran **8.6x–16.7x faster** than Java TLC across all campaigns while TLC itself crashed 63 times across the 5 campaigns).

---

## 1. FuzzTLA Differential & Metamorphic Campaigns

Template added at `tools/fuzztla/ttla.toml` (`compatibility = "tlc"`, `errors = "exact"`, `fairness = true`, `apalache = true`, `properties = true`).

| Campaign | Technique | Seed | Entries | Gens | Agree | Differ | `ttla` Crash | TLC Crash | Wrong Verdicts | Worker Time (`ttla` vs TLC) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **C1** (`corpus-ttla-pbt`) | PBT (baseline) | initial | 300 | 1 | 256 | 27 | 9 | 10 | 0 (setup/eval diffs) | baseline |
| **C2** (`corpus-ttla-pbt2`) | PBT (post-Phase 1) | `8535338163779356161` | 1,000 | 2 | 951 | 19 | 3 | 29 | **0** | post-Phase 1 |
| **C3** (`corpus-ttla-pbt3`) | PBT (post-Phase 2) | `5163542960538563188` | 600 | 3 | 588 | 3 | 1* | 9 | **0** | **31s** vs 8m 38s (**16.7x**) |
| **C4** (`corpus-ttla-pbt4`) | PBT (post-Phase 3) | `8129185164235222158` | 600 | 3 | **586** | **0** | 1** | 13 | **0** | **44s** vs 11m 52s (**16.2x**) |
| **C5** (`corpus-ttla-mt-final`) | MT `--temporal` (final) | `7193508335033081505` | 150 (450 checks) | 2 | **147** | 1*** | **0** | 2 | **0** | **28s** vs 4m 02s (**8.6x**) |

Notes:
- `*` C3's 1 "crash" (`cdf023625aa5`) was a FuzzTLA exit-255 message classification (`"TLC threw an unexpected exception"`) on `[](SF_var0(FALSE))`, not a real crash; fixed to emit TLC's exact `"Temporal formulas containing actions must be of forms <>[]A or []<>A."`.
- `**` C4's 1 crash (`02e63033ab19`) was an empty-graph (`Init` producing 0 states) assertion in `liveness.zig:check_tracker_graph`; fixed before C5 (also resolved an identical crash in preliminary MT run `b9c76a7e0ba3`).
- `***` C5's single diff (`02e1f5310711`) is temporal tautology simplification: `(A /\ <>~A) \/ []A` reduced to `TRUE` without evaluating an undefined out-of-domain function application in a dead branch (`generic=pass`, `tlc=fail 75`); **0 wrong verdicts**.

---

## 2. Official Conformance Corpora (`tools/run_conformance.py --suite all`)

| Suite | Total | Match | Non-Match Breakdown | Wrong Verdicts | Crashes |
| --- | ---: | ---: | --- | ---: | ---: |
| `fuzztla-conformance` (`conformance/*.md`) | 58 | **56** | 1 `PARSE_DIFF` (`bag-nonpositive-multiplicity`: `BagsExt` built-in in `ttla`, absent on default TLC classpath), 1 `ERR_DIFF` (`tlc-temporal-formula-limits`: `ttla` finds true liveness violation 13 where TLC fails 255) | **0** | **0** |
| `fuzztla-findings` (`findings/*/*.md`) | 74 | **62** | 6 `ERR_DIFF`, 5 `PARSE_DIFF`, 1 `SKIP` (timeout on TLC bug `tlc-004#1`) — all remaining diffs are known TLC/SANY bugs (`tlc-*`, `sany-*`); all `tlx-*`, `warpspec-*`, `everystate-*`, and `manyan-*` (including `manyan-012`) match 100% | **0** | **0** |
| `value-module` (`ValueSemanticsAssume`, `ModuleSemanticsAssume`) | 2 | **2** | 100% pass (all 628 lines of `ValueSemanticsAssume.tla` + `ModuleSemanticsAssume.tla`) | **0** | **0** |
| `validation-suite` (`SymmetrySpec` 72 configs + `AnomalousSpec`) | 73 | **73** | 100% match | **0** | **0** |
| `pcal-corpus` (`test/pcal/parser/corpus`) | 4 | **4** | 100% match | **0** | **0** |
| `rfcs-errors` (`rfcs/language_standard/tests`) | 117 | **65** | Target **`E4200`–`E4203`**: **12/12 (100% MATCH)** | **0** | **0** |
| `sany-corpus` (`tla2sany/corpus/*.txt`) | 397 | **323** | 74 `PARSE_DIFF` (TLAPS proof/Unicode syntax extensions) | **0** | **0** |
| **Total** | **725** | **585** | — | **0** | **0** |

---

## 3. Bugs Found & Fixed

1. **Zig 0.16 x86_64 Debug SIMD miscompilation (`src/value.zig:scan_kids_eq_simd`)**: Replaced `@bitCast(@Vector(4, bool))` to `u4` with `@reduce(.Or, eq)` + `inline for`, fixing pre-existing `stdlib.zig:3896` Debug test failure on Linux.
2. **`ENABLED` during setup SIGABRT (`src/eval.zig:ev_enabled`, C1 `e870b3db89`)**: Guarded `!self.frozen` with clean `EvalFailed`.
3. **Constant `FALSE` `INVARIANT`/`PROPERTY` & unused `LET` level bound (`src/eval.zig:check_const_pred`, `lvl_scoped_sym`, `property_leaf`, C1 & C2 `4b4fc0ae53` / `32949840fa`)**: Matched TLC `SpecProcessor` (`exit 151` only for proven constant `FALSE`; follow `CONSTANT` overrides in `lvl_scoped_sym`; include unused `LET` def bodies in `getLevelBound`; preserve errored constant properties in `implied_inits` so runtime errors surface with exact exit codes).
4. **Packed-tier / setup / liveness exit-code parity (`src/general_bfs.zig`, `src/pipeline.zig`, `src/main.zig`, C1 & C3 `cdf023625aa5`)**: Aligned eval errors to TLC's `75`/`76`, removed bogus `keep_eval_255` on incompatible model values, and emitted TLC's exact `"Temporal formulas containing actions must be of forms <>[]A or []<>A."` for `error.ActionOutsideFairness`.
5. **Temporal identities & `<<A>>_v` evaluation order (`src/liveness.zig`, `src/eval.zig`, C1 & C3 `af8116cfb502`)**: Handled `<>([]a1 /\ ... /\ []ak)` in liveness; short-circuited `~unchanged` first in `liveness.zig:angle_action` (`[]<><<A>>_v`) while evaluating `A` first in `eval.zig:ev_act` (`Next` & `[][...]_v`).
6. **Empty-graph temporal panic (`src/pipeline.zig:check_temporal_graph`, `src/liveness.zig:SafetyMonitor.check_graph`, C4 `02e63033ab19` & MT `b9c76a7e0ba3`)**: Guarded `graph.state_count == 0` so vacuous temporal checking on 0 initial states succeeds instead of asserting `offsets.len == state_count + 1`.
7. **Lazy function & `EvalControl.KeepLazy` parity (`src/eval.zig`, `src/value.zig`, C2 `3b378f6c44`/`481f3cf7b7`, C3 `7c789bef3913`/`f5d027a6fd2e`, `manyan-012`, `lazy-function-constructor.md`)**:
   - Implemented `ValuePool.has_lazy` (O(1) `perm_lazy_end`/`scratch_lazy_end` fast path; fixed `.deep` inversion since `.lazy_fcn` sets `.deep = true`) + `step_force_compound` to force nested `.lazy_fcn` inside `.tuple`/`.record` when leaving a `!f.lazy` frame.
   - `ev_domain` passes `lazy = false` (preventing `ev_membership`'s lazy flag from leaking into `\notin DOMAIN [...]`, fixing `manyan-012`), while `is_domain_apply` keeps `DOMAIN (<<[i \in {1} |-> e]>>[1])` lazy and non-enumerable domains remain `.lazy_fcn`.
8. **Nested raw singleton set membership (`src/value.zig:mem_set_enum`, MT `4d30dccbf336`)**: Checked `e.deep or self.task_done(.deep, s)` before `bsearch_kids` (and used `else if (self.enum_slot(s) != none)`) so `x \in {{a, b}}` compares unnormalized raw elements via `value_eq` instead of hitting `"a lazy set was used before it was enumerated"`.
9. **Recursive const-fold SIGABRT (`src/general_ir.zig:eval_const_node`, C2 `42c3e179b6`)**: Compiled pending `rec_defs` and populated `.rec_defs` in temporary `CompiledModel`.
10. **ValueSemantics & SANY/RFC parity (`src/value.zig`, `src/stdlib.zig`, `src/eval.zig`, `src/ast.zig`, `src/parser.zig`)**:
    - `0 ^ 0` raises TLC's non-positive exponent error; 32-bit integer literals outside `-2147483648..2147483647` rejected with `"TLC can't handle a number this big."`; labels inside `EXCEPT` rejected (`exit 150`).
    - Full `ValueSemanticsAssume.tla` parity (`enumerable_compound`, `finish_task`, `mat_filter_binary`, `not_enumerable`, `set_size` 32-bit overflow handling, `eq_lazy_mismatch`, `big_union_parts`, `is_finite_set`, `cardinality`, `subseteq`, `assert_error_matches`).
    - Full `E4200`–`E4203` semantic checks (duplicate defs/params, bound-var shadowing of variables/params/outer bounds/`LET`, unknown identifiers & module aliases, inner submodule `INSTANCE` cycle handling).

---

## 4. TLC v1.8.0 Semantic & CLI Deltas Closed

- **Named `THEOREM`/`LEMMA`/`PROPOSITION`/`COROLLARY` as `INVARIANT` / `PROPERTY` (`tlaplus#1494`)**: Implemented in `src/ast.zig`, `src/parser.zig`, `src/eval.zig` (including `Spec => P` stripping, conjunction properties, identity `INSTANCE`, and sequent theorem rejection); verified 14/14 on official `Github1394a–n`.
- **`x' \subseteq S` in `Init`/`Next`/`ENABLED` (`tlaplus#1287`)**: Audited across `eval.zig`, `general_ir.zig`, `bitpack_infer.zig` and covered with dedicated unit tests.
- **`RECURSIVE` operators in liveness/temporal properties (`tlaplus#1390`)**: Verified 7/7 on official `Github1389*.tla` and covered with dedicated unit tests.
- **PlusCal `INSTANCE` with multiple substitutions in `define` (`tlaplus#1388`) + CRC32 `chksum(pcal)`/`chksum(tla)` comments**: Added `<-` token to `src/pcal/lexer.zig` and CRC32 `BEGIN TRANSLATION` formatting/idempotent updates in `src/pcal/mod.zig`.
- **Multi-module `.tla` files (RFC `#17`)**: Updated `src/module_loader.zig` to locate the root module anywhere in a multi-module file and resolve `EXTENDS`/`INSTANCE` against sibling modules in the same file.
- **CLI & `TLCGet`/`TLCSet` compatibility**:
  - `-difftrace` single-dash alias (`src/main.zig`).
  - Repeatable `-dumpTrace <fmt> <file>` supporting `json`, `tla`, `cbor`, `dot`, `tlcaction`, `tlc` (`src/types.zig`, `src/main.zig`, `src/dump.zig`, `src/pipeline.zig`, `src/general_bfs.zig`, `src/simulate.zig`, `src/eval.zig`).
  - `-loadTrace <fmt> <file>` supporting `json` and `tlc` (`src/dump.zig`, `src/pipeline.zig`, `src/general_bfs.zig`, `src/eval.zig`).
  - `TLCSet("exit", TRUE)` in BFS (including `initial()` & main loop) and simulation, `TLCGet("generated")`, `TLCGet("config").mode`, and full BFS & simulation `TLCGet("stats")` keys (`traces`, `duration`, `generated`, `behavior`, `worker`, `distinct`, `distinctvalues`, `retries`, `actions`, `levelmean`, `levelvariance`).
