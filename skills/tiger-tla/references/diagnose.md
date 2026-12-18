# Diagnosing slow checks and high RAM (`diagnose`)

Parent skill: [../SKILL.md](../SKILL.md). Never guess why a model check is slow. Measure tier, candidate fanout, and per-check cost first so you pick the right optimization (or skip optimizing entirely).

## Break-even check first

Before spending time rewriting a spec:
- If the check finishes in under a few seconds and fits comfortably in RAM, stop optimizing and ship.
- If you are only hunting for a bug (not proving exhaustive safety), try `--portfolio --hunters 2`, `-simulate num=2000 -depth 100`, or bounded `--dfid` before engineering a complex state reduction.

## Step 1: Collect structured perf metrics (`--perf-report -json`)

Run a single clean measurement:

```sh
ttla -workers auto --perf-report -json Spec.tla
```

Read these fields from the JSON object and its `perf` block:
- `distinct`, `generated`, `init_generated`, `depth`, `outdegree` (`min`, `avg`, `p95`, `max`).
- `perf.tier` and `perf.subtier`: `jit` / `bitpack` / `gpu` / `general` / `symbolic`.
- `perf.jit_decline`: why the fast packed/JIT tier declined (e.g. `> 64` variables, `>= 512` packed bits, non-finite or dynamic shape, unsupported operator).
- `perf.elapsed_ms`: wall time in milliseconds (in text `--perf-report`, `elapsed_ms=0` prints `states_per_sec=n/a (<1ms)`).
- `perf.candidate_fanout`: `(generated - init_generated) / distinct`.
  - Distinguish **candidate fanout** (average transition evaluations emitted per distinct state, including duplicates and self-loops) from **`outdegree`** (unique distinct successors per state).
  - High `candidate_fanout` with moderate `distinct` means your `Next` or quantifiers are doing redundant work on the SAME state graph -> go to [rewrite.md](rewrite.md).
  - High `distinct` with low `candidate_fanout` means the state space itself is huge -> go to [reduce.md](reduce.md) or [prove.md](prove.md).
- `perf.eval_fallbacks`, `perf.vm_interp_steps`, `perf.peak_table_bytes`: reveals whether individual actions/invariants are falling out of compiled IR back into the general evaluator, or whether hash-table memory dominates.

## Step 2: Controlled `cheap-clause` contrast (isolate cost without distortion)

Do NOT strip an invariant completely to measure its cost when a spec has liveness or state constraints, and remember that removing a violating invariant changes early-exit work. Instead, run a **controlled contrast** in `/tmp`:

1. Keep the exact same `.tla` and `.cfg`, but swap ONLY the suspect `INVARIANT` (or `PROPERTY`) for a structurally cheap constant-time predicate (e.g. `CheapInv == TRUE` or a single-variable check) in a `/tmp/Diag.cfg`.
2. Confirm `distinct` and `generated` match the baseline exactly.
3. Compare `elapsed_ms`:
   - **Big drop (> 2x) with identical `distinct`:** the bottleneck is evaluating that invariant or property (often nested quantifiers, set intersections, or `SUBSET` inside the invariant/property) -> optimize the expression in [rewrite.md](rewrite.md) or turn `[](P => []Q)` into a 1-bit latch / `[][A]_vars` action property in [progress.md](progress.md).
   - **Small drop:** the bottleneck is successor generation (`Next`) or state-space size (`distinct`).

Similarly, to isolate temporal/liveness overhead vs safety BFS:
- Swap `PROPERTY` out in `/tmp/Diag.cfg` and compare `elapsed_ms`. Note that many "temporal" runs spend most of their time in plain safety predicates or `Next` generation rather than SCC search!

## Step 3: Check tier & engine levers before rewriting TLA+

| Diagnostic signal | Fast engine lever |
|---|---|
| Re-running after editing only `INVARIANT`s (`<= 4M` states, `<= 256 MiB`) | `--cache` (Stage-2 caches reachable states and skips BFS) |
| `perf.jit_decline` says `> 64 vars` or `>= 512 bits` | Pack closely related per-node flags/records or trim unused debug variables (use `ALIAS` instead of extra state vars) |
| `perf.tier == "general"` because of huge sets/sequences | Bound set/sequence domains or replace `SUBSET` / string keys with small integer/model domains ([rewrite.md](rewrite.md)) |
| Interchangeable processes / nodes / keys | Try `--auto-symmetry` ([reduce.md](reduce.md)) |
| Memory exceeds RAM on multi-million-state run | `-store /tmp/st -fpmem 64 -checkpoint 15` (disk spill + checkpoint recovery) |
| Large pure-safety bitpacked model on Apple Silicon | Try `--gpu` (Metal GPU BFS) |
| Unbounded integer counters or huge `CONSTANT` values | Try `--prove`, `--symbolic`, or `--symbolic=ic3` ([prove.md](prove.md)) |

## Decision router

- Same `distinct`, slow per state or high `candidate_fanout` -> [rewrite.md](rewrite.md).
- Huge `distinct` (millions+ states) -> [reduce.md](reduce.md).
- Infinite or parameterized constants -> [prove.md](prove.md).
- Liveness / temporal bottleneck -> [progress.md](progress.md).
