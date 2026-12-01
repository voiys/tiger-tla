# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)

**Find the state that breaks everything. Fast.** A native TLA+ model checker in Zig, built to tear through state spaces.

Catch race conditions, deadlocks, and protocol bugs before they ship. `tiger-tla` runs supported [TLA+](https://lamport.azurewebsites.net/tla/tla.html) `.tla` and `.cfg` files natively: no JVM, no external dependencies, and no patience for slow model checking.

- **47.2 ms vs 13.5 seconds:** On the five-model Apple M4 Max benchmark, `tiger-tla` (`-workers auto`) ran 286× faster than single-worker Java TLC. [See the measurements and methodology](#performance-at-a-glance).
- **Drop-in CLI + C library:** Uses the same flags, exit codes, and counterexample traces as TLC, plus `-json` output and a static C API ([`include/tiger_tla.h`](include/tiger_tla.h)).
- **Audited correctness:** **0 wrong answers and 0 crashes** across all `206` official `tlaplus/Examples` specs compared against Java TLC v1.8.0.
- **Built with [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md):** Zero runtime recursion, explicit bounded stacks, explicit allocators, and CI-enforced invariants (`zig build style-check`).

---

## Quickstart

Requires **Zig 0.16.0** (zero external dependencies):

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
```

Run it on any TLA+ spec and `.cfg` file:

```sh
./zig-out/bin/tiger-tla -workers auto Spec.tla
```

Common flags (TLC-compatible):

```sh
# Explicit config file & single-threaded mode
./zig-out/bin/tiger-tla -workers 1 -config MyModel.cfg MySpec.tla

# Machine-readable JSON output
./zig-out/bin/tiger-tla -json MySpec.tla

# Drop-in wrapper for scripts that invoke `java ... tlc2.TLC`
./zig-out/bin/tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto MySpec.tla
```

---

## Performance at a Glance

Across the standard 5-model benchmark suite (`Pipeline36`, `Commit`, `GameOfLife`, `Philosophers`, `Queue`) on Apple M4 Max (`100%` exact state/depth/violation parity with Java TLC):

| Engine | Single-Core (`-workers 1`) | Multi-Core (`-workers auto`) | Peak Memory | vs Java TLC (`w=1`) |
|---|---:|---:|---:|---:|
| **`tiger-tla` (Zig)** | **65.0 ms** | **47.2 ms** | **16.1 MB** | **208×** (`286×` auto) |
| `fasttlc 0.5.0` (Rust) | 99.9 ms | 70.2 ms | 28.5 MB | 135× (`192×` auto) |
| Java `TLC v1.8.0` | 13,506.5 ms | — | 3,245.0 MB | 1× |

On Linux x86_64 (`4 vCPU`), `tiger-tla` finishes the same 5 models in **86.2 ms** (`w=1`) / **67.6 ms** (`w=auto`) vs **21,419.5 ms** for Java TLC (**249×–317× faster** overall; up to **1,886×** on `GameOfLife`).

<details>
<summary>Full per-model benchmarks (M4 Max &amp; Linux x86_64)</summary>

Measured on audited commit `23469f4` (`ReleaseSafe`, back-to-back 9-run medians on Apple M4 Max for `tiger-tla` and `fasttlc 0.5.0`; 1-run baseline for Java `TLC v1.8.0`):

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | 11.56 / 7.34 | **10.91** / 7.47 | **10.98** / 10.99 | 888.86 / 388.25 |
| `Commit` | **22.62** / 15.22 | **13.34** / 16.13 | 42.41 / 23.37 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **6.72** / 4.61 | **6.91** / 4.61 | 9.12 / 7.36 | 6,718.93 / 3,245.02 |
| `Philosophers` | **16.37** / 7.31 | **9.40** / 7.86 | 27.97 / 18.40 | 1,290.55 / 559.66 |
| `Queue` | **7.73** / 4.63 | **6.61** / 5.44 | 9.43 / 10.12 | 351.78 / 219.45 |
| `Store` *(violates `NoLostUpdates`)* | **4.42** / 3.70 | **4.65** / 3.70 | 5.43 / 5.53 | 255.69 / 127.44 |
| **5-Perf Total** | **65.00 ms** | **47.17 ms** | 99.91 / 70.24 ms | 13,506.49 ms |

*Notes:*
- Peak RSS across all models on M4 Max: **16.13 MB** (`tiger-tla w=auto`) vs **28.50 MB** (`fasttlc w=auto`, `1.77×` less) vs **3,245.02 MB** (Java TLC). On `Commit -workers 1`, `tiger-tla`'s paged visited set uses **15.22 MB** vs `fasttlc`'s **14.80 MB** (`+0.42 MB`) while running `1.88×` faster (`22.62 ms` vs `42.41 ms`).
- Linux x86_64 (`4 vCPU`, 5-run median vs 1-run Java TLC): `Pipeline36` `14.37`/`14.76 ms` vs `1,787.92 ms` (`124×`), `Commit` `37.26`/`26.94 ms` vs `6,226.03 ms` (`231×`), `GameOfLife` `5.62`/`5.74 ms` vs `10,600.95 ms` (`1,886×`), `Philosophers` `21.49`/`13.55 ms` vs `1,997.21 ms` (`147×`), `Queue` `7.44`/`6.60 ms` vs `807.42 ms` (`122×`), `Store` `2.10`/`1.61 ms` vs `460.88 ms` (`286×`).

</details>

---

## Compatibility with Java TLC

Tested against classic Java `TLC v1.8.0` across all **206** `.tla`/`.cfg` pairs in [`tlaplus/Examples`](https://github.com/tlaplus/Examples) (5-second per-spec timeout):

- **152 exact matches** (identical status, exit code, state counts, depth, and violations) + **4 specs solved where Java TLC timed out**.
- **0 wrong answers, 0 crashes.**
- **What's not supported yet:** `15` specs depend on external Java `CommunityModules` / TLAPS files (like `SVG` animations or `Graphs`), and `2` hit huge-set enumeration limits. When `tiger-tla` hits an unsupported feature, it exits cleanly with an error instead of silently returning wrong results.

<details>
<summary>Full conformance breakdown &amp; fuzzing verification</summary>

#### `tlaplus/Examples` (`206` pairs vs Java TLC v1.8.0, 5s timeout, commit `23469f4`)

| Outcome | Count | Details |
|---|---:|---|
| `EXACT_MATCH` | **152** | Identical status, exit code, generated/distinct counts, depth, and violations |
| `TLC_TIMEOUT_CAND_OK` | **4** | `FlashProtocol/MCFlashWithMutexLive`, `GameOfLife/GameOfLife`, `MisraReachability/MCParReach`, `SingleLaneBridge/MC` |
| `BOTH_TIMEOUT` | **30** | Both timed out at 5s |
| `CAND_TIMEOUT_ONLY` | **3** | `Disruptor/MCDisruptor_MPMC`, `SimplifiedFastPaxos/Paxos`, `SpanningTree/SpanTreeRandom` |
| `CAND_UNSUPPORTED` | **17** | 15 missing external `CommunityModules`/TLAPS modules; 2 runtime limits (`CarTalkPuzzle Model_3`, `MCDistributedReplicatedLog`) |
| `REAL_MISMATCH` / crashes | **0** | Zero semantic disagreements and zero crashes |

#### Additional Verification Gates (`23469f4`)

- **Unit tests (`zig build test`):** `153/153` passed (`0` memory leaks).
- **TigerStyle checker (`zig build style-check`):** `1,611` functions, `3,388` assertions (`2.10` asserts/fn), `<= 100` cols, `<= 70` lines/fn, zero runtime recursion.
- **Adversarial & differential parity:** `32/32` (`audit-adversarial.mjs`), `14/14` (`diff-fuzz.mjs`, `72.5×` faster vs Java TLC).
- **Built-in VOPR differential fuzzer (`--seed 99 --iters 150`):** `150/150` passed (`0` mismatches, `0` leaks, up to `478`-bit packed layouts, `14/14` exact Java TLC matches).
- **STITCH++ C-ABI fuzzing (ASan + `ReleaseSafe`):** `94.0k` executions at `3.1k/s`, `495/2267` edges, `0` crashes or timeouts.

</details>

---

## How It Works

`tiger-tla` uses a **two-tier execution architecture** so simple specs run at near-hardware speed while complex specs still work cleanly:

1. **Fast Path — Bit-Pack SIMD + Bytecode (`--tier auto`):** Inspects your spec's variables and types, packs fixed-width states into compact bit-vectors (including `>127`-bit layouts), compiles transitions into SIMD bit-rules or tight bytecode, and runs parallel BFS over a shared paged visited set.
2. **General Path — Arena Evaluator:** If a spec uses unbounded sets, dynamic types, `INSTANCE` chains, or complex TLA+ operators, `tiger-tla` falls back automatically to an iterative arena-backed interpreter supporting `EXTENDS`, named/parameterized `INSTANCE`, lazy sets & functions, `CHOOSE`, `EXCEPT` with `@`, `ENABLED`, `SYMMETRY`, `VIEW`, `CONSTRAINT`, `Json`, and `SequencesExt`.
3. **Liveness & Fairness:** Compiles temporal properties (`<>`, `[]`, `~>`, `WF`, `SF`, bounded temporal quantifiers, and `INSTANCE` refinements) into an LTL tableau and checks strongly connected components directly over the state graph.

<details>
<summary>Project layout &amp; developer commands</summary>

- `src/lexer.zig`, `src/parser.zig`, `src/cfg_parser.zig`, `src/module_loader.zig` — iterative TLA+ / `.cfg` frontend
- `src/value.zig`, `src/stdlib.zig`, `src/eval.zig`, `src/general_bfs.zig` — general arena evaluator & BFS
- `src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig` — bit-pack inference, SIMD/bytecode lowering & parallel BFS
- `src/liveness.zig`, `src/pipeline.zig` — temporal lowering, tableau SCC liveness checker & tier orchestration
- `src/main.zig`, `src/c_api.zig`, `include/tiger_tla.h` — TLC-compatible CLI & C static library (`libtiger_tla`)
- `src/fuzzer.zig`, `tools/style_check.zig`, `stitch/` — VOPR differential fuzzer, TigerStyle linter & STITCH++ harness

```sh
zig fmt --check src/ build.zig tools/   # Formatting
zig build style-check                   # TigerStyle rules (line/fn limits + assertion density)
zig build test --summary all            # Full unit test suite (external corpus tests auto-skip)
zig build fuzz -- --seed 99 --iters 150 # Randomized tier-comparison fuzzer (add --tlc /path/to/tlc)
```

</details>

---

## License

MIT — see [LICENSE](LICENSE).
