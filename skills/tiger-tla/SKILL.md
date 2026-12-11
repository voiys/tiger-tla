---
name: tiger-tla
description: Use `ttla` to find subtle edge cases, races, and broken state transitions in real
  code (async flows, optimistic UI, auth/session lifecycles, retries, webhooks, cancellations,
  caches, queues, locks, partial failures, distributed protocols) or to write, check, debug,
  mutate, and validate TLA+ / PlusCal specs and execution traces without Java.
version: 0.11.1
---

# tiger-tla (`ttla`)

Fast single-binary TLA+ model checker for finding real-code edge cases before they ship.
Model any stateful flow with interleavings, retries, timeouts, stale callbacks, or partial
failures, search its state space without Java, and read minimal counterexample traces.

## 1. Fast edge-case workflow

1. **Write a tiny throwaway spec in `/tmp`.** Model one concrete promise from the code with
   2-3 actors, keys, or queue slots (`/tmp/Flow.tla`). Keep specs ephemeral in `/tmp` by
   default so they do not drift from the codebase.
2. **Repair, configure, and typecheck.** Run `ttla fix --auto-cfg --write /tmp/Flow.tla` to
   normalize Unicode/syntax and scaffold `/tmp/Flow.cfg`, then **explicitly inspect and
   edit `/tmp/Flow.cfg` to list every `CONSTANT`, `INVARIANT`, and `PROPERTY` you want
   checked** — never blindly trust `--auto-cfg` alone, because it only infers
   conventional operator names (`TypeOK`, `Inv`, `Safety`, etc.) and can leave custom
   invariants unchecked (causing silent zero-invariant passes). Then run
   `ttla typecheck /tmp/Flow.tla` to catch structural or `@type:` issues before searching.
3. **Hunt bugs fast.** Run `ttla -workers auto --portfolio --diff-trace /tmp/Flow.tla`.
   `--portfolio` races guided bug-hunters (`--hunters N`) against exhaustive BFS;
   `--diff-trace` prints State 1 in full, then only changed variables per step. Pass `-json`
   when parsing verdicts programmatically.
4. **Kill verification theater.** An exit 0 check proves nothing if `.cfg` omits your
   `INVARIANT` / `PROPERTY` entries, the invariant is vacuous, or an action never fires.
   Verify `.cfg` checks your properties, then run:
   - `ttla quality --observation <InterestingState> /tmp/Flow.tla` (or `--vacuity
     --observation <Op>`) to catch dead `Init`, vacuous invariants, and dead/stutter-only
     `Next` actions, and to produce witness traces proving key states are reachable (exit 24
     if any gate fails).
   - `ttla mutate --min-score 80 /tmp/Flow.tla` to automatically mutate guards, updates, and
     fairness clauses and confirm your invariants catch injected bugs (exit 24 below score).
5. **Verify against code and clean up.** Retell any counterexample in the code's own terms,
   then inspect the source to confirm whether it is a real bug or an over-permissive model.
   Report bounds, assumptions, and omissions. Delete `/tmp/Flow.*` unless the user wants to
   keep the spec checked in with a rerun command and `ttla conform` / `--trace`.

## 2. Code-to-model discipline

- **Pick one concrete promise.** Model one invariant ("a canceled request never overwrites
  newer UI state", "webhook retries never double-credit") rather than an entire subsystem.
- **Model interleaving steps, not lines of code.** Split non-atomic work: a read followed by
  a write without a lock or transaction is two separate actions.
- **Model failures explicitly.** Add actions for timeouts, duplicate deliveries, stale or
  out-of-order responses, user cancellations, retries, and crashes between steps.
- **Map actions to source.** Put `\* path/file.ts:fnName` comments on actions so every step
  in a counterexample points back to real code.
- **Keep bounds tiny.** Start with 2-3 actors/items; most real races appear at small depth.
- **Never weaken an invariant to get exit 0.** Either the code has a real bug or the model
  omits a guard that actually exists in the code. Verify against the source before adding it.
- **Report bounds and omissions honestly.** A finite run covers only the checked constants
  (unless `--prove` passes or `symbolic_proved` is `true`).

## 3. Commands

```text
ttla [options] SPEC[.tla]                              model check (reads SPEC.cfg)
ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]     normalize Unicode, fix-its & .cfg
ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla] Snowcat TS 1.2 static typechecker
ttla quality [options] SPEC[.tla]                      vacuity, dead-action & witnesses
ttla mutate [options] SPEC[.tla]                       spec mutation (--min-score P)
ttla conform [options] SPEC[.tla] TRACE                trace conformance (NDJSON / Quint ITF)
ttla suite [options] SUITE.(json|toml|cfg)             multi-spec verification manifest
ttla explain <CODE|EXIT|--list> [-json]                explain RFC #15 or exit code
ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] F[.tla] translate PlusCal to TLA+
ttla debug [--stdio | --port 4712] [SPEC[.tla]]        time-travel DAP debugger
ttla mcp                                               headless stdio MCP server (7 tools)
ttla lsp                                               LSP 3.17 server on stdio
ttla skill [--json]                                    emit this SKILL.md
ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]  Java TLC command line, unchanged
```

## 4. Pick flags

| Need | Run |
|---|---|
| Fast bug hunt + compact trace | `ttla -workers auto --portfolio --diff-trace Spec.tla` |
| Tune portfolio bug-hunters | `--portfolio --hunters N` (default 2 if workers >= 2) |
| Check and parse JSON verdict | `ttla -workers auto -json Spec.tla` |
| Fix Unicode/syntax + `.cfg` | `ttla fix --auto-cfg --write Spec.tla` (`--unicode`) |
| Static typecheck before BFS | `ttla typecheck [-json] Spec.tla` |
| Vacuity / dead actions / witness | `ttla quality --observation Op Spec.tla` (`--vacuity`) |
| Auto-mutate spec | `ttla mutate --min-score 80 --max-mutants 64 Spec.tla` |
| Terminating flow | `-deadlock` (deadlock check OFF) or `CHECK_DEADLOCK FALSE` |
| Re-run after invariant edits | `--cache` |
| Unbounded / symbolic / IC3 | `--symbolic`, `--symbolic=ic3`, `--export-btor2`, `--prove` |
| Interchangeable actors | `--auto-symmetry` |
| Validate NDJSON / Quint ITF log | `--trace run.ndjson Spec.tla` (`--trace-format auto\|itf`; no native `.qnt` parser; Apalache stdlib ops supported) |
| Trace coverage gates | `--require-all-actions`, `--require-all-fields`, `--max-stutters N` |
| Export diagrams / traces | `--dump-mermaid`, `--dump-svg`, `--dump-itf`, `-dumpTrace cbor` |
| Disk spill / GPU / AOT | `-store /tmp/st -fpmem 64 -checkpoint 15`, `--gpu`, `--aot` |
| Random walks | `-simulate num=1000 -depth 100` |
| Extra module dirs | `-DTLA-Library=dirA:dirB` (`;` on Windows) |

## 5. Output contract, exit codes & RFC #15

`-json` emits one JSON object on stdout with `status`, `name?`, `message?`, `error_code?`,
`hints?`, `generated`, `distinct`, `queue`, `depth`, `init_generated`, `init_distinct`,
`outdegree`, and optional `loop_to`/`por_*`/`symbolic_*`/`auto_sym_*` fields. Check `$?`.
`-json` omits the trace; re-run with `--diff-trace` to inspect a counterexample.

| Exit | Code | Meaning |
|---:|---|---|
| 0 | `E0000` | Success: every invariant, property, assumption, and deadlock passed |
| 1 | `E5020` | Command-line usage error (or `typecheck` type error) |
| 10 | `E5001` | An `ASSUME` failed |
| 11 | `E5002` | Deadlock reached |
| 12 | `E5003` | Safety `INVARIANT` violated (or `--prove` CTI / `--trace` inv failure) |
| 13 | `E5004` | Temporal `PROPERTY` or `action_property` (`E5005`) violated |
| 14 | `E5006` | `Assert(...)` failed |
| 20 | `E5010` | Trace diverges from spec (`conform`, `--trace`) |
| 21 | `E5011` | Trace file parse or input error |
| 22 | `E5012` | `conform` state candidate limit exceeded |
| 23 | `E5013` | `--trace` coverage gate failed |
| 24 | `E5014` | `quality`, `mutate`, `--vacuity`, `--observation`, or `suite` gate failed |
| 75 | `E3001` | Evaluation error in spec/action/nested expression (TLC EC 2100) |
| 76 | `E3002` | Evaluation error in invariant (TLC EC 2111) |
| 77 | `E5007` | Temporal property is a tautology |
| 150 | `E1001` | Parse (`E1001`-`E1010`) or semantic/SANY (`E4200`-`E4205`) error |
| 151 | `E2002` | `.cfg` error (`E2001` missing, `E2004` unassigned const, `E2006` undef) |
| 255 | `E3099` | General runtime error or inconclusive `--prove` |

Key RFC #15 SANY semantic codes: `E4200` undefined symbol, `E4201` arity mismatch,
`E4202` level error (primed var in invariant or `f[k]' = v`), `E4203` missing `UNCHANGED`.
Run `ttla explain <CODE|EXIT>` or `ttla explain --list -json` for full details.

## 6. MCP server (`ttla mcp`)

Stdio JSON-RPC 2.0 (newline-delimited JSON and `Content-Length` framing):

```json
{ "mcpServers": { "tiger-tla": { "command": "ttla", "args": ["mcp"] } } }
```

Tools (`vscode-tlaplus` compatible):
- `sany_parse`: parse `.tla` file or inline `source` (`unicode`, `auto_fix`) -> RFC #15 diags
- `sany_symbol`: extract module symbols (variables, constants, operators, theorems, extends)
- `tlc_smoke`: fast bounded smoke check (`simulate` or `dfid`) -> JSON verdict & trace
- `tlc_explore`: depth-bounded state-graph & successor exploration from initial/indexed state
- `tlc_check`: full model check (file or inline `tla` + optional/auto-inferred `cfg`,
  `workers`, `deadlock`, `por`, `auto_symmetry`, `symbolic`, `prove`)
- `ttla_conform`: validate NDJSON execution traces (`trace` or `conform` mode)
- `ttla_explain`: explain any `E####` error code, slug, or numeric exit status

Resource: `ttla://skill` returns this full `SKILL.md`.

## 7. Install (cold start)

```sh
command -v ttla || \
  curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
ttla -version
```

- Windows (PowerShell):
  `irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex`
- Nix: `nix run github:voiys/tiger-tla -- -workers auto Spec.tla`
- mise: `mise use github:voiys/tiger-tla`
- GitHub Actions: `uses: voiys/tiger-tla@v0.11.1`

## 8. Minimal verified example & TLA+ pitfalls

```tla
---- MODULE Counter ----
EXTENDS Naturals
CONSTANT Max
VARIABLES x, done
vars == <<x, done>>
Init == x = 0 /\ done = FALSE
Step == x < Max /\ x' = x + 1 /\ UNCHANGED done          \* counter.ts:increment
Finish == x = Max /\ ~done /\ done' = TRUE /\ UNCHANGED x \* counter.ts:finalize
Next == Step \/ Finish
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TypeOK == x \in 0..Max /\ done \in BOOLEAN
ReachedDone == done
EventuallyDone == <>done
====
```

```text
CONSTANT Max = 3
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY EventuallyDone
CHECK_DEADLOCK FALSE
```

Authoring pitfalls:
1. **ASCII operators:** Use `/\`, `\/`, `/=`, `=`, `\in`, `==`, `<<>>`, never `&&`, `||`,
   `!=`, `:=`, or `==` for equality. For Unicode ops, use `--unicode` or `ttla fix`.
2. **Module framing:** Start with `---- MODULE Name ----` and end with `====` (no fences).
3. **Align bullet lists:** Every `/\` or `\/` in a junction list needs the exact column.
4. **All variables constrained:** Each `Next` disjunct primes or `UNCHANGED`s every var.
5. **Updating functions:** Write `f' = [f EXCEPT ![k] = v]`, never `f[k]' = v` (`E4202`).
6. **1-indexed sequences:** `seq[1]`..`seq[Len(seq)]`; guard `Head`/`Tail` (`Len > 0`).
7. **Definition order & EXTENDS:** Define helpers before callers; add `EXTENDS Naturals`,
   `Sequences`, `FiniteSets`, `TLC` as needed (`E4200`).
8. **Fairness & deadlocks:** Add `WF_vars`/`SF_vars` for liveness (`E5004`); pass `-deadlock`
   or `CHECK_DEADLOCK FALSE` for terminating specs (`E5002`).
9. **Bind every CONSTANT** in `.cfg` (`E2004`) and keep sets finite (or use `--symbolic`).

