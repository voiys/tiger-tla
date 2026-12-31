# Trace validation & counterexample triage (`trace`)

Parent skill: [../SKILL.md](../SKILL.md). Use this guide to read compact counterexamples and to validate real execution logs (NDJSON or Quint ITF) against a TLA+ spec.

## 1. Reading counterexamples cleanly (`--diff-trace`)

Always pass `--diff-trace` when inspecting a counterexample on the CLI:

```sh
ttla -workers auto --diff-trace Spec.tla
```

- Prints **State 1** in full, then only the variables that changed on each subsequent step (plus action names).
- For `-json` workflows: `-json` omits the trace body; re-run with `--diff-trace`, `--dump-itf out.itf.json`, `--dump-mermaid out.mmd`, or `--dump-svg out.svg` to inspect or share the failure path.
- In MCP (`tlc_check`), `diff_trace` defaults to `true` and returns `trace_text` directly.

## 2. Validating real traces (`--trace` vs `conform`)

`ttla` provides two trace-validation entry points accepting **NDJSON** (one JSON object per line) or **Quint ITF** (`--trace-format auto|ndjson|itf`; note `ttla` validates ITF traces against a `.tla` spec, there is no native `.qnt` parser):

```sh
# Recommended CLI mode with strict coverage gates:
ttla --trace run.ndjson \
  --require-all-actions \
  --require-all-fields \
  --max-stutters 0 \
  --max-hidden 0 \
  Spec.tla

# Subcommand form (also supports -limit N candidate cap):
ttla conform Spec.tla run.ndjson
```

JSON exit codes & keys:
- **0:** trace conforms (`status: "ok"`).
- **12 / 13:** trace matches transitions, but an `INVARIANT` or `PROPERTY` failed along the matched path.
- **20 (`E5010`):** trace diverges at a concrete 1-based `diverged_line` with variable `diffs` and `candidate_actions`.
- **21 (`E5011`):** malformed JSON or unknown state variable name.
- **22 (`E5012` / `E5015`):** `conform` candidate state limit exceeded (`-limit N`), or `observe` log schema is observationally ambiguous.
- **23 (`E5013`):** coverage gate failed (`missing_actions`, `missing_fields`, or `stutter_count > max_stutters`).

## 3. Observation formats & typed JSON values

Each NDJSON line is either a flat state object or an envelope with optional `action` / `args`:

```json
{"x": 0, "y": 0}
{"action": "IncX", "state": {"x": 1, "y": 0}}
{"action": "Put", "args": {"p": 2, "v": 20}, "state": {"bag": {"$set": [1, 2]}}}
```

Special JSON encodings supported by `ttla`:
- **Sets:** `{"$set": [1, 2]}` or `{"$type": "set", "value": ["m1", "m2"]}`
- **Model values:** `{"$model": "m1"}`
- **Partial records / functions:** include `"...": true` inside an object (`{"a": 1, "...": true}`) to match only logged fields when deliberately using partial observations.

## 4. Preventing trace-validation theater

A permissive trace check can silently pass even when logs omit fields or skip broken steps. Lock down four knobs whenever validating implementation conformance or spec equivalence:

1. **Per-row `--require-all-fields`:** enforces that **every spec variable appears on every observation row** (not just once across the whole file, so alternating `{"x": 0}` and `{"y": 0}` rows fail with exit 23).
2. **Exact replay with `--max-hidden 0`:** by default, hidden intermediate steps may bridge gaps between logged snapshots. Set `--max-hidden 0` when every spec step must be explicitly logged (and always use `--max-hidden 0` when checking equivalence between two spec versions in [rewrite.md](rewrite.md)).
3. **Explicit stutter policy (`--max-stutters 0`):** disallow unlogged or no-op stutter lines unless your logger intentionally emits unchanged heartbeats.
4. **Action coverage (`--require-all-actions`):** ensures the trace (or suite of traces) actually exercises every `Next` action disjunct rather than only a trivial happy path.

## 5. Observability sufficiency (`ttla observe`)

Before trusting a production log schema to catch protocol bugs, check whether buggy executions can masquerade as legal behaviors under the logged fields and synthesize the smallest loggable field additions:

```sh
ttla observe \
  --schema dbWrites,dbOwner \
  --loggable-fields dbWrites,dbOwner,dbEpoch,owner,leasePhase \
  --bad-trace stale.ndjson \
  --fault-cfg no_fence.cfg \
  --legal-trace retry.ndjson \
  --on-change dbWrites \
  --max-hidden-steps 4 \
  -json Spec.tla
```

- Exits **0** (`status: "sufficient"`) if every bad trace is rejected under `--schema` while all `--legal-trace` histories remain accepted.
- Exits **22** (`E5015`, `ambiguous_fixable` or `ambiguous_unfixable`) if a bad trace masquerades as legal, returning the matched legal explanation plus all minimum-cardinality `minimal_field_sets` drawn strictly from `--loggable-fields` (`recommended_schemas`).
- Also available via MCP (`ttla_observe`) and WASM/JS SDK (`ttla.observe(...)` / `model.observe(...)`).

## 6. Epistemic limits of finite traces

Passing `ttla --trace` proves ONLY that the **recorded execution paths** are legal behaviors of the TLA+ model and satisfied invariants along those paths.
- A failing trace **refutes** implementation conformance (or exposes a spec bug).
- A passing trace **never proves** absence of safety bugs on unobserved interleavings, and **never proves** liveness (`<>P`, `P ~> Q`). Combine trace validation with exhaustive model checking, `ttla quality`, and `ttla mutate --oracle-only` ([evidence.md](evidence.md)).
