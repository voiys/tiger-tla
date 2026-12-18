# Ideas & Engineering Backlog

Concrete ideas worth borrowing once the zero-exception lint burndown lands. No confidential or
host-specific details here; keep entries short and actionable.

## 1. Lean 4 Certified Codegen + Byte-Drift Gate

Add an optional `proofs/` Lean 4 package covering the highest-leverage core invariants:

- Bitpack masking, shift, and row-layout bijection properties.
- Packed-row hashing and canonicalization / symmetry-quotient soundness.
- GPU / JIT opcode semantics against the reference evaluator.

Include an `Audit.lean` module running `#print axioms` with zero `sorry`, `admit`, or
`native_decide`, plus a `zig build proofs` step that verifies emitted Zig/Metal constants are
byte-identical to the proved definitions (zero drift).

## 2. Pure-Zig Process-Group RSS / VM-Pressure / Timeout Watchdog

Add a ~90-line pure-Zig watchdog helper inside `tools/perf_gate/` to guard benchmark and local
differential-fuzz runs:

- Spawn each workload in its own process group.
- Monitor process-group RSS, macOS VM pressure, and hard wall-clock timeouts.
- Fail loud and kill the process group cleanly before the machine starts swapping or thrashing.

## 3. Interleaved A/B + Quality-Diversity Benchmark Archive (`docs/QD.md`)

Upgrade performance exploration from one-off runs to a repeatable archive:

- Maintain an append-only `trials.jsonl` logging every optimization hypothesis, including rejected
  and losing experiments (prevents re-trying dead ends).
- Gate performance wins with interleaved `>= 3`-round A/B runs requiring improvements above
  `max(1%, 2 * spread)`.

## 4. Upstream FuzzTLA Differential Campaign Recipe

The 4 generic-checker contract probes (exit codes `0` / `12` / `11` / `13` and TLC's exact
statistics line regex) now run locally inside `src/cli_fuzztla_tests.zig` via `zig build test-cli`.
The standalone shell wrapper `tools/fuzztla/run_upstream_check.sh` was deleted to zero out
`tools/lint/runner/zigmax.zig`'s `legacy_burndown` table.

To run a full differential campaign manually against an upstream FuzzTLA checkout using
`tools/fuzztla/ttla.toml` (requires JDK 25 and Maven):

```sh
# inside the upstream FuzzTLA checkout
make ttla-build  # or copy zig-out/bin/ttla to target/checkers/ttla-<ver>
cp /path/to/tiger-tla/tools/fuzztla/ttla.toml generic/ttla.toml
./bin/fuzztla init --how=pbt --corpus corpus-ttla --generic generic/ttla.toml
# edit corpus-ttla/config.toml: checkers = ["tlc", "generic"], set max_entries / timeout_sec
./bin/fuzztla run --corpus corpus-ttla
./bin/fuzztla export-db --corpus corpus-ttla --force
```

## 5. Post-Burndown Queue

- Promote `tools/ast-grep/rules/sweep/zig-no-oom-swallow-catch-return-false.yml` (`warning`) to
  `tools/ast-grep/rules/precommit/` (`error`) once Mega-Swarm B clears the remaining sites.
- Sync `site/` facts, benchmarks, and docs after the lint burndown settles.
