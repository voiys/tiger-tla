---
name: tiger-tla
description: Use ttla to find races, stale-state bugs, and broken transitions in real code or to write, optimize, check, prove, mutate, and trace-validate TLA+ and PlusCal specs without Java.
metadata:
  version: "0.20.0"
---

# tiger-tla

The fastest TLA+ model checker. One binary, no Java. Model stateful flows with interleavings, retries, and partial failures, check or prove TLA+ and PlusCal specs, and inspect minimal counterexamples.

## 1. Edge-case workflow

Split **2-minute bug hunting** from **safety or speedup claims**:

1. **Bug hunt in `/tmp`.** Model one concrete promise from code with 2-3 actors, keys, or slots (`/tmp/Flow.tla`). Keep specs ephemeral in `/tmp` unless checked in with a rerun command.
2. **Repair, review `.cfg`, and typecheck.** Run `ttla fix --auto-cfg --write /tmp/Flow.tla`, then **inspect `/tmp/Flow.cfg`** so every `CONSTANT`, `INVARIANT`, and `PROPERTY` is listed (`--auto-cfg` guesses only conventional names like `TypeOK`/`Inv`/`Safety` and can silently omit custom invariants). Run `ttla typecheck /tmp/Flow.tla`.
3. **Hunt bugs fast.** Run `ttla -workers auto --portfolio --diff-trace /tmp/Flow.tla` (`--hunters N` tunes guided hunters alongside BFS; `--diff-trace` shows changed vars per step; `-json` emits one JSON verdict line).
4. **Verify against code.** Retell any counterexample in the code's terms and check the source to distinguish a real bug from an over-permissive model. **Never weaken an invariant to get exit 0.**
5. **Kill verification theater before any safety or speedup claim.** Run `ttla quality --observation <InterestingState> /tmp/Flow.tla` (or `--vacuity --observation <Op>`) to catch empty `Init`, vacuous invariants, dead actions, and unreachable goals, plus `ttla mutate --oracle-only --min-score 80 /tmp/Flow.tla` so deadlock kills cannot hide weak invariants. Report bounds, assumptions, and omissions honestly; delete `/tmp/Flow.*` when finished.

## 2. Deep guides

Load one focused guide on demand (`ttla skill --guide <slug>`, MCP `ttla://skill/references/<slug>.md`, or relative link):

| Need | First probe | Guide |
|---|---|---|
| Code/PlusCal to `.tla` + `.cfg` | `ttla fix --auto-cfg --write` + `ttla typecheck` | [references/model.md](references/model.md) |
| Vacuous pass / weak oracle | `ttla quality --observation <Op>` + `ttla mutate --oracle-only --min-score 80` | [references/evidence.md](references/evidence.md) |
| Slow check / high RAM | `ttla -workers auto --perf-report -json` + cheap-clause contrast | [references/diagnose.md](references/diagnose.md) |
| High fanout / joins / `SUBSET` | Check candidate fanout and partial-op guard order | [references/rewrite.md](references/rewrite.md) |
| Exploding distinct states | `--auto-symmetry`, `VIEW`, `--por`, quotients, refinement | [references/reduce.md](references/reduce.md) |
| Unbounded proof / infinite ints | `ttla --prove`, `--symbolic`, `--symbolic=ic3`, `--export-btor2` | [references/prove.md](references/prove.md) |
| Stability / liveness / leads-to | Shape menu (`[]P`, `<>P`, `[]<>P`, `<>[]P`, `[](P => []Q)`, `P ~> Q`, `[][A]_vars`) | [references/progress.md](references/progress.md) |
| Real NDJSON or ITF log replay | `ttla --trace run.ndjson --require-all-fields` or `ttla observe` | [references/trace.md](references/trace.md) |
| Deep bug hunt / release audit | `modeling-brief.md` + `MC_hunt_*.cfg` + `ttla conform` + repro | [references/hunt.md](references/hunt.md) |

## 3. Commands

```text
ttla [options] SPEC[.tla]                                  check (reads SPEC.cfg)
ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]         mechanical fixes + .cfg
ttla typecheck [-json] SPEC[.tla]                          Snowcat TS 1.2 typechecker
ttla quality [options] SPEC[.tla]                          vacuity, dead-action & witnesses
ttla mutate [options] SPEC[.tla]                           spec mutation (--oracle-only --min-score P)
ttla conform [options] SPEC[.tla] TRACE                    trace conformance (NDJSON / ITF)
ttla observe [options] SPEC[.tla]                          log-schema observability sufficiency
ttla suite [options] SUITE.(json|toml|cfg)                 multi-spec manifest runner
ttla explain <CODE|EXIT|SLUG|--list> [-json]               explain RFC #15 code, exit or slug
ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]  translate PlusCal
ttla debug [--stdio | --port 4712] [SPEC[.tla]]            time-travel DAP debugger
ttla mcp                                                   stdio MCP server (8 tools)
ttla lsp                                                   LSP 3.17 on stdio
ttla skill [--list | --guide <slug>] [--json]              emit root skill or guide
ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]      Java TLC CLI, unchanged
```

## 4. Pick flags

- Bug hunt / JSON: `-workers auto --portfolio --hunters 2 --diff-trace`, `-json`, `--perf-report -json`
- Terminating / config: `-deadlock` (or `CHECK_DEADLOCK FALSE`), `-config Other.cfg`, `--unicode`, `--auto-cfg`, `-DTLA-Library=dirA:dirB`
- Scale / proofs: `--cache`, `--auto-symmetry`, `--por`, `--prove`, `--symbolic`, `--symbolic=ic3`, `--export-btor2`, `--gpu`, `-store /tmp/st -fpmem 64 -checkpoint 15`, `-simulate num=1000 -depth 100`
- Evidence / traces: `--vacuity --observation Op`, `--oracle-only --min-score 80`, `--trace run.ndjson --trace-format auto|itf --require-all-actions --require-all-fields --max-stutters 0`, `--dump-itf`, `--dump-mermaid`, `--dump-svg`

## 5. Output contract, exit codes & RFC #15

`-json` emits one JSON object: `status`, `name?`, `message?`, `error_code?`, `hints?`, `generated`, `distinct`, `queue`, `depth`, `init_generated`, `init_distinct`, `outdegree`, plus optional `loop_to`/`por_*`/`symbolic_*`/`auto_sym_*`/`perf`. Check `$?`; re-run with `--diff-trace` for traces. Mode-specific JSON: `--prove` (`triage`, `cti`), `--trace` (`diffs`, `missing_actions`), `conform` (`kind`, `matched`).

| Exit | Meaning |
|---:|---|
| 0 | every check passed (`E0000`) |
| 1 | command-line usage error (or `typecheck` type error) |
| 10 | an `ASSUME` failed (`E5001`) |
| 11 | deadlock reached (`E5002`) |
| 12 | `invariant` violated (also failed `--prove` or trace inv; `E5003`) |
| 13 | `property` or `action_property` violated (`E5004`/`E5005`) |
| 14 | `assertion`: an `Assert(...)` failed (`E5006`) |
| 20 | trace diverges from spec (`conform`, `--trace`; `E5010`) |
| 21 | trace file parse or input error (`E5011`) |
| 22 | `conform` candidate state limit (`E5012`) or `observe` ambiguous log schema (`E5015`) |
| 23 | trace coverage gate failed (`E5013`) |
| 24 | `quality`, `mutate`, `--vacuity`, `--observation`, or `suite` gate failed (`E5014`) |
| 75 | `runtime_error` evaluating spec or nested expression (`E3001`) |
| 76 | `runtime_error` evaluating an invariant directly (`E3002`) |
| 77 | `tautology`: temporal property can never fail (`E5007`) |
| 150 | TLA+ or PlusCal parse / semantic error (`E1001`, `E4200`-`E4205`) |
| 151 | `.cfg` error (`E2001`-`E2006`, e.g. unassigned `CONSTANT`) |
| 255 | other `runtime_error` or inconclusive `--prove` (`E3099`) |

SANY codes: `E4200` undefined symbol, `E4201` arity, `E4202` level (`f[k]' = v`), `E4203` missing `UNCHANGED`.

## 6. MCP server (`ttla mcp`)

```json
{ "mcpServers": { "tiger-tla": { "command": "ttla", "args": ["mcp"] } } }
```

Tools: `sany_parse`, `sany_symbol`, `tlc_smoke`, `tlc_explore`, `tlc_check`, `ttla_conform`, `ttla_observe`, `ttla_explain`.
Resources: `ttla://skill` and `ttla://skill/references/<slug>.md` (`model`, `evidence`, `diagnose`, `rewrite`, `reduce`, `prove`, `progress`, `trace`, `hunt`).

## 7. Install (cold start)

```sh
command -v ttla || curl -fsSL https://tiger-tla.dev/install.sh | sh
ttla -version
```

PowerShell: `irm https://tiger-tla.dev/install.ps1 | iex` | Brew: `brew install voiys/tap/tiger-tla` | npx: `npx -y tiger-tla -workers auto Spec.tla` | SDK: `npm i @tiger-tla/core` | Nix: `nix run github:voiys/tiger-tla -- -workers auto Spec.tla` | Skill: `npx skills add voiys/tiger-tla`

## 8. Minimal verified example & pitfalls

```tla
---- MODULE Counter ----
EXTENDS Naturals
CONSTANT Max
VARIABLES x, done
vars == <<x, done>>
Init == x = 0 /\ done = FALSE
Step == x < Max /\ x' = x + 1 /\ UNCHANGED done            \* counter.ts:increment
Finish == x = Max /\ ~done /\ done' = TRUE /\ UNCHANGED x  \* counter.ts:finalize
Next == Step \/ Finish
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TypeOK == x \in 0..Max /\ done \in BOOLEAN /\ (done => x = Max)
NoStepAfterDone == [][done => UNCHANGED x]_vars
ReachedDone == done
EventuallyDone == <>done
====
```

```text
CONSTANT Max = 3
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY EventuallyDone
PROPERTY NoStepAfterDone
CHECK_DEADLOCK FALSE
```

Pitfalls: use ASCII ops (`/\`, `\/`, `/=`, `=`, `==`, `<<>>`); align junction bullets; prime or `UNCHANGED` every var; write `[f EXCEPT ![k] = v]`; sequences are 1-indexed (`Len(s) > 0` before `Head`/`Tail`); bind every `CONSTANT` in `.cfg`; put invariants under `INVARIANT` (bare `PROPERTY P` checks `Init` only).

## 9. More

- `/llms.txt` | `/docs/reference/cli.md` | `/learn/01-states.md`
- Benchmarks: Don't take our word for it. Check the benchmarks at `/docs/explanation/benchmarks`
