/**
 * /skill.md: the cold-start skill for coding agents (DESIGN_SPEC §4.5,
 * refs/skills-and-docs-playbook.md §3). Hard ceiling 3,500 tokens; aim for
 * ~2,200-2,600. Every flag, field and exit code was checked against
 * src/main.zig (usage text, write_json) and src/types.zig, and the example
 * spec's verdicts were reproduced with tiger-tla.wasm:
 *   Counter as written            -> ok, exit 0, 5 distinct states
 *   CHECK_DEADLOCK line removed   -> deadlock, exit 11
 *   `x < Max` mutated to `<=`     -> invariant TypeOK, exit 12
 *   `/\ WF_vars(Next)` removed    -> property EventuallyDone, exit 13
 * Exit codes: CheckStatus.exit_code / CheckResult.exit_code (src/types.zig),
 * ConformKind.exit_code (src/conform.zig), prove_exit_code (src/main.zig).
 * JSON fields named here are the CLI `-json` keys, never the WASM ones.
 */
import { SITE_VERSION } from "../../contracts.ts";

export const SKILL_MD = `---
name: tiger-tla
description: Use when writing, model checking, debugging or proving TLA+ or PlusCal specs (.tla, .cfg), validating execution traces against a spec, or running TLC-style checks locally or in CI without Java.
version: ${SITE_VERSION}
---

# tiger-tla

Single-binary TLA+ model checker. Reads the same \`.tla\` + \`.cfg\` files as Java TLC and accepts TLC's command line, with no JVM. Also ships a PlusCal translator, MCP server, DAP time-travel debugger, Snowcat typechecker, mutation/vacuity checks, trace validation (NDJSON + ITF), symbolic k-induction / BTOR2 IC3 bridge, Apple Silicon Metal GPU BFS, and an LSP 3.17 server.

## 1. Install (cold start)

\`\`\`sh
command -v ttla || curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
ttla -version
\`\`\`

- Windows (PowerShell): \`irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex\`
- Nix, no install: \`nix run github:voiys/tiger-tla -- -workers auto Spec.tla\`
- mise: \`mise use github:voiys/tiger-tla\`
- GitHub Actions: \`uses: voiys/tiger-tla@v${SITE_VERSION}\`

## 2. Commands

\`\`\`text
ttla [options] SPEC[.tla]                                  check (reads SPEC.cfg)
ttla mcp                                                   MCP server on stdio (7 tools)
ttla skill [--json]                                        emit built-in agent skill
ttla explain <CODE|EXIT|--list> [-json]                    explain RFC #15 / exit code
ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]         mechanical fixes + auto-cfg
ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]  translate PlusCal
ttla conform [options] SPEC[.tla] TRACE                    trace conformance
ttla mutate|quality [options] SPEC[.tla]                   spec mutation & quality gates
ttla suite [options] SUITE.(json|toml|cfg)                 multi-spec test manifest
ttla typecheck [-json] SPEC[.tla]                          Snowcat TS 1.2 typechecker
ttla lsp                                                   LSP 3.17 on stdio
ttla debug [--stdio | --port 4712] [SPEC[.tla]]            time-travel DAP debugger
ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]      Java TLC command line, unchanged
\`\`\`

## 3. Pick flags

| Need | Run |
|---|---|
| Check and parse the result | \`ttla -workers auto -json Spec.tla\` |
| Read a counterexample | \`ttla -workers auto --diff-trace Spec.tla\` |
| System that is meant to stop | add \`-deadlock\` (TLC naming: it turns deadlock checking OFF) or \`CHECK_DEADLOCK FALSE\` in the \`.cfg\` |
| Another config file | \`-config Other.cfg\` |
| Re-run after editing only invariants | \`--cache\` |
| Unbounded integers, prove an invariant | \`--symbolic\` (BMC + k-induction) or \`--prove\` |
| Interchangeable processes | \`--auto-symmetry\` |
| State space larger than RAM | \`-store /tmp/st -fpmem 64 -checkpoint 15\`, resume with \`-recover /tmp/st\` |
| Random walks of a huge space | \`-simulate num=1000 -depth 100\` |
| Check a real NDJSON or ITF log | \`--trace trace.ndjson Spec.tla\` (\`--trace-format auto|ndjson|itf\`, \`--require-all-actions\`, \`--require-all-fields\`, \`--max-stutters N\`) |
| Catch vacuous specs / check witnesses | \`--vacuity\`, \`--observation Op\`, or \`ttla mutate Spec.tla\` |
| Export counterexample diagrams / traces | \`--dump-itf\`, \`--dump-mermaid\`, \`--dump-svg\`, \`-dumpTrace cbor\` |
| Export BTOR2 / race bug-hunters / Metal GPU | \`--export-btor2\`, \`--symbolic=ic3\`, \`--portfolio\`, \`--gpu\` (Apple Silicon) |
| Modules in other folders / Unicode TLA+ | \`-DTLA-Library=dirA:dirB\` (\`;\` on Windows), \`--unicode\`, \`--auto-cfg\` |

## 4. Output contract

\`-json\` prints one JSON object on stdout. The verdict is the process exit code: always read \`$?\`.

- \`status\`: \`ok\`, \`invariant\`, \`deadlock\`, \`property\`, \`action_property\`, \`assumption\`, \`assertion\`, \`tautology\`, \`parse_error\`, \`config_error\`, \`runtime_error\`
- \`name\`: the violated invariant or property; \`message\`: what went wrong
- \`generated\`, \`distinct\`, \`depth\`, \`queue\`, \`init_generated\`, \`init_distinct\`, \`outdegree\`: search size
- \`loop_to\`: loop-back state of a liveness (lasso) counterexample
- \`symbolic_active\`, \`symbolic_proved\`, \`symbolic_k\`: \`--symbolic\` results

The JSON carries no trace. To read the counterexample, re-run without \`-json\`, with \`--diff-trace\` (prints State 1 in full, then only changed variables per step). \`--prove\`, \`--trace\` and \`conform\` print their own JSON shapes (\`triage\`/\`cti\`, \`diffs\`/\`missing_actions\`, \`kind\`/\`matched\`): see \`/docs/reference/cli.md\`.

| Exit | Meaning |
|---:|---|
| 0 | every check passed |
| 1 | command-line usage error |
| 10 | an \`ASSUME\` failed |
| 11 | deadlock reached |
| 12 | \`invariant\` violated (also a failed \`--prove\` or a trace invariant violation) |
| 13 | \`property\` or \`action_property\` violated (check mode and \`conform\`) |
| 14 | \`assertion\`: an \`Assert(...)\` failed |
| 20 | trace diverges from the spec (\`conform\`, \`--trace\`) |
| 21 | trace file parse or input error |
| 22 | \`conform\` state or depth limit exceeded |
| 23 | trace coverage gate failed |
| 24 | quality, mutation, vacuity, observation or suite gate failed |
| 75 | \`runtime_error\` evaluating the spec or a nested expression |
| 76 | \`runtime_error\` evaluating an invariant directly |
| 77 | \`tautology\`: a temporal property can never fail |
| 150 | TLA+ or PlusCal parse / semantic error |
| 151 | \`.cfg\` error (e.g. an unassigned \`CONSTANT\`) |
| 255 | other \`runtime_error\` (also an inconclusive \`--prove\`) |

## 5. The loop

1. **Scope.** Name the variables, the actions, one safety invariant ("never X") and any liveness goal ("eventually Y"). Keep constants tiny (2-3 processes).
2. **Skeleton.** \`Init\` assigns every variable; each action is guard + primed updates + \`UNCHANGED\` for the rest; \`Next\` is their disjunction; \`TypeOK\` plus one real invariant in the \`.cfg\`.
3. **Check.** \`ttla -workers auto -json Spec.tla; echo $?\`. Exit 0 means pass. 150/151: fix syntax or config first. 11: a real stuck state, or a system meant to stop.
4. **Make it fail.** Break it on purpose: drop a guard, revert a fix, shrink a bound. Re-run and expect 12 or 13 with the \`name\` you predicted. Then undo the mutation. If the mutant still exits 0, the invariant is too weak or the action never fires: fix the spec, not the code.
5. **Liveness last.** After safety passes, add \`Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\`, \`SPECIFICATION Spec\` and \`PROPERTY\` to the \`.cfg\`.
6. **Report with bounds.** State the constants, what was checked, \`status\`, \`distinct\`, \`depth\` and the exit code. A finite run proves that model size only, unless \`--prove\` passed or \`symbolic_proved\` is \`true\`.

## 6. Cheat sheet

\`\`\`tla
---- MODULE Counter ----
EXTENDS Naturals
CONSTANT Max
VARIABLES x, done
vars == <<x, done>>

Init == x = 0 /\\ done = FALSE
Step == x < Max /\\ x' = x + 1 /\\ UNCHANGED done
Finish == x = Max /\\ ~done /\\ done' = TRUE /\\ UNCHANGED x
Next == Step \\/ Finish
Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)

TypeOK == x \\in 0..Max /\\ done \\in BOOLEAN
EventuallyDone == <>done
====
\`\`\`

\`\`\`text
\\* Counter.cfg
CONSTANT Max = 3
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY EventuallyDone
CHECK_DEADLOCK FALSE
\`\`\`

Verified: exit 0 with 5 distinct states. Without \`CHECK_DEADLOCK FALSE\`: 11. Mutating \`x < Max\` to \`x <= Max\`: 12 (\`TypeOK\`). Dropping \`WF_vars(Next)\`: 13 (\`EventuallyDone\`).

- Logic: \`/\\\` and, \`\\/\` or, \`~\` not, \`=>\` implies, \`#\` not equal, \`==\` defines, \`=\` compares
- Steps: \`x'\` next value, \`UNCHANGED <<a, b>>\`, \`[][Next]_vars\`
- Sets: \`x \\in S\`, \`\\cup\`, \`\\cap\`, \`S \\ T\`, \`SUBSET S\`, \`1..N\`, \`Cardinality(S)\` (\`EXTENDS FiniteSets\`)
- Functions and records: \`[k \\in S |-> e]\`, \`[f EXCEPT ![k] = @ + 1]\`, \`[a |-> 1]\`, \`r.a\`
- Sequences: \`<<1, 2>>\`, \`Len\`, \`Append\`, \`Head\`, \`Tail\` (\`EXTENDS Sequences\`)
- Quantifiers: \`\\E x \\in S : P\`, \`\\A x \\in S : P\`, \`CHOOSE x \\in S : P\`
- Temporal: \`[]P\` always, \`<>P\` eventually, \`P ~> Q\` leads to, \`WF_vars(A)\`, \`SF_vars(A)\`
- \`.cfg\`: \`INIT\` + \`NEXT\` or \`SPECIFICATION\`, \`CONSTANT\`, \`INVARIANT\`, \`PROPERTY\`, \`CONSTRAINT\`, \`ACTION_CONSTRAINT\`, \`SYMMETRY\`, \`VIEW\`, \`CHECK_DEADLOCK FALSE\`; model values: \`CONSTANT Procs = {p1, p2}\`
- PlusCal: write \`(* --algorithm Name ... end algorithm; *)\` inside the module, run \`ttla pcal Spec.tla\` (rewrites the file with the translation and creates \`Spec.cfg\` if missing; \`-stdout\` to preview), then check.

## 7. Pitfalls

1. **Missing \`UNCHANGED\`.** An action must prime or \`UNCHANGED\` every variable. Leaving one out stops the checker with an error, not a verdict.
2. **\`-deadlock\` disables the check.** A system that is meant to stop reports deadlock (exit 11) unless you pass \`-deadlock\` or set \`CHECK_DEADLOCK FALSE\`.
3. **Liveness without fairness.** Without \`WF_vars\` / \`SF_vars\` in \`Spec\`, the system may stutter forever and every \`<>P\` fails (exit 13). \`WF\` for steps that stay enabled, \`SF\` for ones that flicker.
4. **Step properties as invariants.** \`INVARIANT\` takes state predicates only. Check "every step does X" as \`PROPERTY [][X]_vars\`.
5. **Updating one entry.** \`f[k]' = v\` is wrong; write \`f' = [f EXCEPT ![k] = v]\`.
6. **Vacuous truth.** \`\\A x \\in {} : P\` is \`TRUE\`, so an invariant over an empty set always passes. That is what step 4 catches.
7. **Unassigned constants.** Every \`CONSTANT\` needs a value in the \`.cfg\`, or the run fails with exit 151.
8. **Unbounded state.** \`Nat\`-valued counters or queues without a bound never finish. Bound them with a \`CONSTANT\`, a \`CONSTRAINT\`, or use \`--symbolic\`.

## 8. More

- \`/llms.txt\`: index of every page as Markdown; \`/llms-full.txt\`: all of it in one file
- \`/docs/reference/cli.md\`: every flag, exit code and JSON field
- \`/learn/01-states.md\`: the interactive course, chapter 1 of 8
`;
