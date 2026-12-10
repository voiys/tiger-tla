/**
 * /skill.md: the cold-start skill for coding agents (DESIGN_SPEC §4.5,
 * refs/skills-and-docs-playbook.md §3). Hard ceiling 3,500 tokens; aim for
 * ~2,500-3,100. Mirrors `src/skill.zig` (`ttla skill` / `ttla://skill`).
 * Every flag, field and exit code was checked against src/main.zig,
 * src/mutate.zig, src/vacuity.zig, and src/types.zig, and the example
 * spec's verdicts were reproduced with tiger-tla.wasm:
 *   Counter as written            -> ok, exit 0, 5 distinct states
 *   CHECK_DEADLOCK line removed   -> deadlock, exit 11
 *   `x < Max` mutated to `<=`     -> invariant TypeOK, exit 12
 *   `/\ WF_vars(Next)` removed    -> property EventuallyDone, exit 13
 * Exit codes: CheckStatus.exit_code / CheckResult.exit_code (src/types.zig),
 * ConformKind.exit_code (src/conform.zig), prove_exit_code (src/main.zig),
 * exit_gate_failed (src/mutate.zig).
 * JSON fields named here are the CLI `-json` keys, never the WASM ones.
 */
import { SITE_VERSION } from "../../contracts.ts";

export const SKILL_MD = `---
name: tiger-tla
description: Use ttla to find subtle edge cases, races, and broken state transitions in real code (async flows, optimistic UI, auth/session lifecycles, retries, webhooks, cancellations, caches, queues, locks, partial failures, distributed protocols) or to write, check, debug, mutate, and validate TLA+ / PlusCal specs and execution traces without Java.
version: ${SITE_VERSION}
---

# tiger-tla

Fast single-binary TLA+ model checker for finding real-code edge cases before they ship. Model any stateful flow with interleavings, retries, timeouts, stale callbacks, or partial failures, search its state space without Java, and read minimal counterexample traces. Also ships a PlusCal translator, MCP server, DAP time-travel debugger, Snowcat typechecker, mutation/vacuity checks, trace validation (NDJSON + ITF), symbolic k-induction / BTOR2 IC3 bridge, Apple Silicon Metal GPU BFS, and an LSP 3.17 server.

## 1. Fast edge-case workflow

1. **Write a tiny throwaway spec in \`/tmp\`.** Model one concrete promise from the code with 2-3 actors, keys, or queue slots (\`/tmp/Flow.tla\`). Keep specs ephemeral in \`/tmp\` by default so they do not drift from the codebase.
2. **Repair and typecheck.** Run \`ttla fix --auto-cfg --write /tmp/Flow.tla\` to normalize Unicode/syntax and generate \`/tmp/Flow.cfg\`, then \`ttla typecheck /tmp/Flow.tla\` to catch structural or \`@type:\` issues before searching.
3. **Hunt bugs fast.** Run \`ttla -workers auto --portfolio --diff-trace /tmp/Flow.tla\`. \`--portfolio\` races guided bug-hunters (\`--hunters N\`) against exhaustive BFS; \`--diff-trace\` prints State 1 in full, then only changed variables per step. Pass \`-json\` when parsing verdicts programmatically.
4. **Kill verification theater.** An exit 0 check proves nothing if the invariant is vacuous or an action never fires:
   - \`ttla quality --observation <Op> /tmp/Flow.tla\` (or \`--vacuity --observation <Op>\`) catches dead \`Init\`, vacuous invariants, and dead/stutter-only \`Next\` actions, and produces witness traces proving key states are reachable (exit 24 on failure).
   - \`ttla mutate --min-score 80 /tmp/Flow.tla\` mutates guards, primed updates, and fairness clauses automatically and verifies your invariants catch injected bugs (exit 24 below threshold).
5. **Verify against code and clean up.** Retell any counterexample in the code's own terms and inspect the source to confirm whether it is a real bug or an over-permissive model. Report bounds, assumptions, and omissions. Delete \`/tmp/Flow.*\` unless keeping the spec checked in with a rerun command and \`ttla conform\` / \`--trace\`.

## 2. Code-to-model discipline

- **Pick one concrete promise.** Model one invariant ("a canceled request never overwrites newer UI state", "webhook retries never double-credit") instead of an entire subsystem.
- **Model interleaving steps, not lines of code.** Split non-atomic work: a read followed by a write without a lock or transaction is two separate actions.
- **Model failures explicitly.** Add actions for timeouts, duplicate deliveries, stale or out-of-order responses, user cancellations, retries, and crashes between steps.
- **Map actions to source.** Comment \`\\* path/file.ts:fnName\` on actions so every counterexample step maps back to real code.
- **Keep bounds tiny.** Start with 2-3 actors/items; most real races show up at small depth.
- **Never weaken an invariant to get exit 0.** Either the code has a real bug or the model omits a guard that actually exists in the code. Verify against the source first.
- **Report bounds and omissions honestly.** A finite run proves only that model size unless \`--prove\` passes or \`symbolic_proved\` is \`true\`.

## 3. Install (cold start)

\`\`\`sh
command -v ttla || curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
ttla -version
\`\`\`

- Windows (PowerShell): \`irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex\`
- Nix, no install: \`nix run github:voiys/tiger-tla -- -workers auto Spec.tla\`
- mise: \`mise use github:voiys/tiger-tla\`
- GitHub Actions: \`uses: voiys/tiger-tla@v${SITE_VERSION}\`

## 4. Commands

\`\`\`text
ttla [options] SPEC[.tla]                                  check (reads SPEC.cfg)
ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]         mechanical fixes + auto-cfg
ttla typecheck [-json] SPEC[.tla]                          Snowcat TS 1.2 typechecker
ttla quality [options] SPEC[.tla]                          vacuity, dead-action & observation gates
ttla mutate [options] SPEC[.tla]                           spec mutation testing (--min-score P)
ttla conform [options] SPEC[.tla] TRACE                    trace conformance
ttla suite [options] SUITE.(json|toml|cfg)                 multi-spec test manifest
ttla explain <CODE|EXIT|--list> [-json]                    explain RFC #15 / exit code
ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]  translate PlusCal
ttla debug [--stdio | --port 4712] [SPEC[.tla]]            time-travel DAP debugger
ttla mcp                                                   MCP server on stdio (7 tools)
ttla lsp                                                   LSP 3.17 on stdio
ttla skill [--json]                                        emit built-in agent skill
ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]      Java TLC command line, unchanged
\`\`\`

## 5. Pick flags

| Need | Run |
|---|---|
| Fast bug hunt + compact trace | \`ttla -workers auto --portfolio --diff-trace Spec.tla\` (\`--hunters N\`) |
| Check and parse JSON verdict | \`ttla -workers auto -json Spec.tla\` |
| System meant to stop | \`-deadlock\` (turns deadlock check OFF) or \`CHECK_DEADLOCK FALSE\` in \`.cfg\` |
| Alternate config / Unicode / auto-cfg | \`-config Other.cfg\`, \`--unicode\`, \`--auto-cfg\`, \`-DTLA-Library=dirA:dirB\` |
| Re-run after editing invariants | \`--cache\` |
| Unbounded integers / proof | \`--symbolic\` (BMC + k-induction), \`--symbolic=ic3\` / \`--export-btor2\`, or \`--prove\` |
| Interchangeable actors | \`--auto-symmetry\` |
| State space larger than RAM / GPU / AOT | \`-store /tmp/st -fpmem 64 -checkpoint 15\` (\`-recover\`), \`--gpu\`, \`--aot\`, \`-simulate num=1000 -depth 100\` |
| Check a real NDJSON or ITF log | \`--trace trace.ndjson Spec.tla\` (\`--trace-format auto|ndjson|itf\`, \`--require-all-actions\`, \`--require-all-fields\`, \`--max-stutters N\`) |
| Catch vacuous specs / test witnesses | \`ttla quality --observation Op Spec.tla\`, \`--vacuity --observation Op\`, or \`ttla mutate Spec.tla\` |
| Export diagrams / traces | \`--dump-itf\`, \`--dump-mermaid\`, \`--dump-svg\`, \`-dumpTrace cbor\` |

## 6. Output contract & exit codes

\`-json\` prints one JSON object on stdout. Always check \`$?\`:

- \`status\`: \`ok\`, \`invariant\`, \`deadlock\`, \`property\`, \`action_property\`, \`assumption\`, \`assertion\`, \`tautology\`, \`parse_error\`, \`config_error\`, \`runtime_error\`
- \`name\`: violated invariant or property; \`message\`: failure detail; \`loop_to\`: liveness lasso loop state
- \`generated\`, \`distinct\`, \`depth\`, \`queue\`, \`init_generated\`, \`init_distinct\`, \`outdegree\`: search size
- \`symbolic_active\`, \`symbolic_proved\`, \`symbolic_k\`: \`--symbolic\` results

JSON carries no trace; re-run with \`--diff-trace\` to read a counterexample. \`--prove\`, \`--trace\` and \`conform\` print their own JSON shapes (\`triage\`/\`cti\`, \`diffs\`/\`missing_actions\`, \`kind\`/\`matched\`): see \`/docs/reference/cli.md\`.

| Exit | Meaning |
|---:|---|
| 0 | every check passed |
| 1 | command-line usage error (or \`typecheck\` type error) |
| 10 | an \`ASSUME\` failed |
| 11 | deadlock reached |
| 12 | \`invariant\` violated (also failed \`--prove\` or trace invariant violation) |
| 13 | \`property\` or \`action_property\` violated (check mode and \`conform\`) |
| 14 | \`assertion\`: an \`Assert(...)\` failed |
| 20 | trace diverges from the spec (\`conform\`, \`--trace\`) |
| 21 | trace file parse or input error |
| 22 | \`conform\` state or depth limit exceeded |
| 23 | trace coverage gate failed |
| 24 | \`quality\`, \`mutate\`, \`--vacuity\`, \`--observation\`, or \`suite\` gate failed |
| 75 | \`runtime_error\` evaluating spec or nested expression |
| 76 | \`runtime_error\` evaluating an invariant directly |
| 77 | \`tautology\`: a temporal property can never fail |
| 150 | TLA+ or PlusCal parse / semantic error |
| 151 | \`.cfg\` error (e.g. unassigned \`CONSTANT\`) |
| 255 | other \`runtime_error\` (also inconclusive \`--prove\`) |

## 7. Cheat sheet & pitfalls

\`\`\`tla
---- MODULE Counter ----
EXTENDS Naturals
CONSTANT Max
VARIABLES x, done
vars == <<x, done>>
Init == x = 0 /\\ done = FALSE
Step == x < Max /\\ x' = x + 1 /\\ UNCHANGED done          \\* counter.ts:increment
Finish == x = Max /\\ ~done /\\ done' = TRUE /\\ UNCHANGED x \\* counter.ts:finalize
Next == Step \\/ Finish
Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)
TypeOK == x \\in 0..Max /\\ done \\in BOOLEAN
EventuallyDone == <>done
====
\`\`\`

\`\`\`text
CONSTANT Max = 3
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY EventuallyDone
CHECK_DEADLOCK FALSE
\`\`\`

- Logic: \`/\\\` and, \`\\/\` or, \`~\` not, \`=>\` implies, \`#\` or \`/=\` not equal, \`==\` defines, \`=\` compares
- Steps & state: \`x'\`, \`UNCHANGED <<a, b>>\`, \`[f EXCEPT ![k] = @ + 1]\` (never \`f[k]' = v\`), \`<<1, 2>>\` (1-indexed)
- Quantifiers & sets: \`\\E x \\in S : P\`, \`\\A x \\in S : P\`, \`CHOOSE x \\in S : P\`, \`1..N\`, \`Cardinality(S)\` (\`FiniteSets\`)
- Temporal: \`[]P\`, \`<>P\`, \`P ~> Q\`, \`WF_vars(A)\`, \`SF_vars(A)\`; step properties use \`PROPERTY [][X]_vars\`
- Pitfalls: every \`Next\` disjunct must prime or \`UNCHANGED\` every variable; pass \`-deadlock\` / \`CHECK_DEADLOCK FALSE\` for terminating flows; add \`WF_vars\`/\`SF_vars\` for liveness; bind every \`CONSTANT\` in \`.cfg\`; guard empty-set \`\\A x \\in {} : P\` (vacuous \`TRUE\`) with \`ttla quality\` / \`ttla mutate\`.

## 8. More

- \`/llms.txt\`: index of every page as Markdown; \`/llms-full.txt\`: all of it in one file
- \`/docs/reference/cli.md\`: every flag, exit code and JSON field
- \`/learn/01-states.md\`: the interactive course, chapter 1 of 8
`;
