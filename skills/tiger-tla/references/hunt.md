# Autonomous bug hunting & release audits (`hunt`)

Parent skill: [../SKILL.md](../SKILL.md). Use this guide to hunt deep concurrency, crash-recovery, protocol, or release-diff bugs in real codebases using only `ttla` and your coding agent (zero Java, zero separate harness).

## Workspace layout

Keep every audit self-contained in one directory (`.audit/<scope>/` for checked-in release audits, or `/tmp/ttla-hunt-<scope>/` for ephemeral hunts):
- `modeling-brief.md` - source-line map, atomicity boundaries, fault model, candidate properties, exclusions
- `base.tla` - implementation-faithful state machine (`file:line` comments on every action)
- `MC.tla`, `MC.cfg`, `MC_hunt_<family>.cfg` - bounded harness, fault-injection knobs, targeted bug hunts
- `suite.json` - reproducible `ttla suite` manifest covering baseline + hunt configs + optional trace cases
- `traces/*.ndjson` - optional real-code execution logs for `ttla conform` cross-checking
- `report.md` - evidence-backed verdict ledger with exact commands, bounds, and reproduction results

Never modify target production code in place while hunting; use a separate copy or `git worktree` for reproduction tests or instrumentation.

## Phase 1: Code analysis & `modeling-brief.md`

1. **Pick a coherent scope.** Target one stateful subsystem (locking, work stealing, rollback, replication, caching, recovery) or a release diff (`git diff <old>..<new>`).
2. **Bug archaeology.** Scan recent commits, issues, and error-handling branches for recurring hazards: split non-atomic sequences, rollback/cleanup gaps, stale generations/epochs, partial I/O, retry/cancel races, or missing memory-order fences.
3. **Map atomicity boundaries.** Break every multi-step implementation path into separate TLA+ transitions where interleaving or failure can actually occur (e.g., `Reserve -> WritePayload -> Publish -> Flush`, never collapse them into one atomic step unless guarded by the same lock).
4. **Write `modeling-brief.md`.** Record:
   - Exact `file:line` references for each state variable and transition.
   - Fault & scheduling model (crash/restart, message reorder/drop/duplicate, cancellation, abort, resize/evict).
   - Safety invariants, action properties (`[][A]_vars`), and deadlock/liveness goals.
   - Explicit exclusions (what the model deliberately omits).

## Phase 2: Model, `MC_hunt_*.cfg` matrix & anti-theater gates

Model what the **implementation actually does**, including its real guards, flags, and fallback branches, not the textbook algorithm.

1. Split `base.tla` (core transitions) from `MC.tla` (bounded constants, fault counters, symmetry/view if safe) and targeted hunt configs (`MC_hunt_<family>.cfg` enabling one fault/interleaving family at a time).
2. Typecheck and run baseline `MC.cfg`:
   ```sh
   ttla typecheck MC.tla
   ttla -workers auto --diff-trace -config MC.cfg MC.tla
   ```
3. Kill verification theater immediately (see [evidence.md](evidence.md)):
   ```sh
   ttla quality --observation <KeyState> -config MC.cfg MC.tla
   ttla mutate --oracle-only --min-score 80 -config MC.cfg MC.tla
   ```
   Every `Next` disjunct must fire, every `P => Q` antecedent must be reachable, and invariants must catch real guard mutations (not just rely on deadlock).
4. Register all configs in `suite.json` (`ttla suite suite.json`) so the audit is repeatable in one command.

## Phase 3: Cross-check against real code (`ttla conform`)

Prevent model drift with dual checks and balances: loosening `base.tla` to hide a bug triggers `MC_hunt_*.cfg`, while over-constraining `base.tla` gets caught by real execution traces.

When instrumentation is feasible, emit NDJSON or ITF state snapshots from real tests and validate them strictly (see [trace.md](trace.md)):

```sh
ttla --trace traces/run.ndjson \
  --require-all-fields \
  --require-all-actions \
  --max-hidden 0 \
  --max-stutters 0 \
  base.tla
```

Exit `20` reports the exact `diverged_line`, variable `diffs`, and `candidate_actions`. Fix genuine model omissions before trusting hunt verdicts.

## Phase 4: Hunt & counterexample triage

Run each `MC_hunt_*.cfg` with portfolio bug hunting and compact diff traces:

```sh
ttla -workers auto --portfolio --diff-trace -config MC_hunt_<family>.cfg MC.tla
```

**Implementation is ground truth.** Walk every counterexample step-by-step against the actual source lines and classify it into exactly one bucket:
1. **Model artifact:** the model took a step forbidden by an actual lock, guard, or fence in code. Tighten `base.tla` citing `file:line`, re-run `ttla quality` / `ttla conform`, and re-check.
2. **Property mismatch:** the invariant asserted something stronger than the contract. Refine only with documented justification; **never weaken an invariant just to get exit 0**.
3. **Candidate implementation defect:** every step in the counterexample is legally executable in real code and reaches an invalid state. Promote to Phase 5.

For complex traces, export visual artifacts (`--dump-mermaid out.mmd`, `--dump-svg out.svg`, `--dump-itf out.itf.json`) or step interactively with `ttla debug`.

## Phase 5: Code-level reproduction & verdict ledger (`report.md`)

Attempt a concrete, deterministic reproduction in an isolated copy or worktree for every candidate defect (including code-review leads found during Phase 1). Keep all test commands and outputs under outer timeouts.

Assign each candidate one strict disposition in `report.md`:
- **`REPRODUCED`:** executable test/run triggered the failure in real code (attach exact command and output).
- **`MASKED`:** defect exists in the modeled component, currently prevented from manifesting only by an unrelated outer check or limit.
- **`ENV_LIMITED`:** every trace step is verified reachable in source, but reproduction needs fault injection or hardware unavailable in the local test environment.
- **`PENDING_REPAIR`:** reproduction exposed a model, fault-model, or property artifact; record the needed fix and re-run Phase 4.
- **`FALSE_POSITIVE` / `DROPPED`:** ruled out by an explicit `file:line` invariant or guard in the real implementation.

Rate severity (`Critical`, `High`, `Medium`, `Low`) by real-world impact, independently of reproduction status. Always end `report.md` with checked constants/bounds, state counts, assumptions, and unchecked scope.

## SDLC cadence: pre-implementation & release-diff audits

- **Before implementing:** add a compact design spec to `proofs/tla/` (or `specs/`), verify non-vacuity (`ttla quality` + negative mutant / `ttla mutate --oracle-only`), and lock `min_distinct` / `max_distinct` in `suite.json` (`ttla suite`).
- **After a release or major PR:** run Phases 1-5 scoped to `git diff <prev-tag>..<new-tag>`, focusing `MC_hunt_*.cfg` on newly added state transitions, concurrency boundaries, rollback paths, and error handlers.
