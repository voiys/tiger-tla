# tiger-tla

A zero-dependency, TLC-compatible **TLA+ model checker** written in **Zig 0.16.0** following [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md) engineering constraints (zero runtime recursion, explicit bounded stacks, explicit arena/allocator ownership, and enforced assertion density via `zig build style-check`).

## Architecture

- **General Arena Evaluator & BFS (`src/eval.zig`, `src/general_bfs.zig`, `src/value.zig`, `src/stdlib.zig`):** Handles general TLA+ modules, lazy sets/functions (including nested lazy set-filter membership), recursive operators, `CHOOSE`, nested `EXCEPT` with `@`, `ENABLED` (including `INSTANCE` variable substitution barriers), `EXTENDS`, named/chained/parameterized/`LOCAL` `INSTANCE`, `.cfg` operator and stdlib overrides (`Nat <- ...`, `Seq <- ...`), `SYMMETRY` group closure, `VIEW`, `CONSTRAINT`, `ACTION_CONSTRAINT`, `POSTCONDITION`, `ASSUME`/`ASSUMPTION`/`AXIOM`, `Json` (`ToJson` / `ToJsonArray` / `ToJsonObject`), `SequencesExt` (`LongestCommonPrefix`, `BoundedSeq`, `SeqOf`), and `TLCGet("config")` / `TLCGet("-D...")`.
- **Bit-Pack SIMD + Bytecode Tier (`src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig`):** Automatically infers fixed-width packed state layouts (including `>127`-bit specs), compiles `Init`/`Next` transitions into SIMD bit-rules, bounded delta updates, or bytecode actions, and shares a single paged visited set with persistent worker threads. Any out-of-domain or dynamic-type transition falls back cleanly to the general tier.
- **Liveness & Fairness (`src/liveness.zig`, `src/pipeline.zig`):** Lowers `WF_vars(A)`, `SF_vars(A)`, bounded quantifiers (`\A`/`\E`, including tuple patterns), `IF`/`LET`, parameterized temporal operators, and `INSTANCE` refinement properties into LTL tableau/SCC checks over packed graphs or decoded rows, producing TLC-compatible lassos and stuttering traces.
- **TLC CLI & C-ABI (`src/main.zig`, `src/c_api.zig`, `include/tiger_tla.h`):** Drop-in TLC flags (`-workers`, `-config`, `-deadlock`, `-cleanup`, `-noGenerateSpecTE`, `-metadir`, `-seed`, `-fp`), TLC exit codes (`0`, `10`, `11`, `12`, `13`, `75`, `76`, `150`, `151`, `255`), `-json` output, and a C static library (`libtiger_tla`).
- **Built-in VOPR Differential Fuzzer (`src/fuzzer.zig`) & STITCH++ Harness (`stitch/`):** Generates randomized safety/liveness/bitpack specs (up to 500 bits) and cross-checks `--tier auto` vs `--tier general` vs classic Java TLC.

## Quickstart

Requires **Zig 0.16.0**:

```sh
zig build -Doptimize=ReleaseSafe
./zig-out/bin/tiger-tla -workers auto -config Spec.cfg Spec.tla
```

Run verification gates:

```sh
zig fmt --check src/ build.zig tools/
zig build style-check
zig build test --summary all
zig build fuzz -- --seed 99 --iters 150
```

Passing `--tlc /path/to/tlc` to `zig build fuzz` cross-checks randomized specs against classic Java TLC. Note that tests referencing external corpus files outside this repository automatically skip (`SkipZigTest`) on standalone clones.

## Benchmarks & Oracle Conformance

Measured on audited commit `23469f4` (`ReleaseSafe`, 100% exact state/depth/violation parity against classic Java `TLC v1.8.0` and `fasttlc 0.5.0`):

### Apple M4 Max (Back-to-Back 9-run median for `tiger-tla` and `fasttlc 0.5.0`; 1-run Java `TLC v1.8.0`)

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | 11.56 / 7.34 | **10.91** / 7.47 | **10.98** / 10.99 | 888.86 / 388.25 |
| `Commit` | **22.62** / 15.22 | **13.34** / 16.13 | 42.41 / 23.37 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **6.72** / 4.61 | **6.91** / 4.61 | 9.12 / 7.36 | 6,718.93 / 3,245.02 |
| `Philosophers` | **16.37** / 7.31 | **9.40** / 7.86 | 27.97 / 18.40 | 1,290.55 / 559.66 |
| `Queue` | **7.73** / 4.63 | **6.61** / 5.44 | 9.43 / 10.12 | 351.78 / 219.45 |
| `Store` (`NoLostUpdates`) | **4.42** / 3.70 | **4.65** / 3.70 | 5.43 / 5.53 | 255.69 / 127.44 |
| **5-Perf Total** | **65.00 ms** | **47.17 ms** | 99.91 / 70.24 ms | 13,506.49 ms |

- Peak RSS across all models on M4 Max: **16.13 MB** (`tiger-tla w=auto`) vs **28.50 MB** (`fasttlc w=auto`, `1.77x` less) vs **3,245.02 MB** (Java `TLC v1.8.0`). On `Commit -workers 1`, `tiger-tla`'s paged visited set uses **15.22 MB** vs `fasttlc`'s **14.80 MB** (`+0.42 MB`) while running `1.88x` faster (`22.62 ms` vs `42.41 ms`).
- On Linux x86_64 (`4 vCPU`, 5-run median vs 1-run Java `TLC v1.8.0`), 5-perf totals on `23469f4` are **86.18 ms** (`w=1`) and **67.59 ms** (`w=auto`) vs **21,419.53 ms** for Java `TLC v1.8.0` (**248.5x** / **316.9x** faster; `122.3x–1,886.3x` per model).

### `tlaplus/Examples` Corpus Conformance (`206` `.tla`/`.cfg` pairs vs Java `TLC v1.8.0`, 5s timeout)

| Outcome | Count | Notes |
|---|---:|---|
| `EXACT_MATCH` | **152** | Identical status, exit code, generated/distinct counts, depth, and violations |
| `TLC_TIMEOUT_CAND_OK` | **4** | `FlashProtocol/MCFlashWithMutexLive`, `GameOfLife/GameOfLife`, `MisraReachability/MCParReach`, `SingleLaneBridge/MC` |
| `BOTH_TIMEOUT` | **30** | Both timed out at 5s |
| `CAND_TIMEOUT_ONLY` | **3** | `Disruptor/MCDisruptor_MPMC`, `SimplifiedFastPaxos/Paxos`, `SpanningTree/SpanTreeRandom` |
| `CAND_UNSUPPORTED` | **17** | 15 missing external `CommunityModules`/TLAPS files (`*_anim`, `Graphs`, etc.); 2 runtime limits (`CarTalkPuzzle Model_3`, `MCDistributedReplicatedLog`) |
| `REAL_MISMATCH` / crashes | **0** | Zero semantic mismatches and zero crashes across all 206 specs |

### Verification Gates (`23469f4`)

- **Unit tests (`zig build test`):** `153/153` passed (`zig build style-check`: `1611` functions, `3388` assertions, `2.10` assertions/fn, zero runtime recursion).
- **Adversarial & differential parity:** `32/32` (`audit-adversarial.mjs`), `14/14` (`diff-fuzz.mjs`, `72.47x` faster vs Java `TLC v1.8.0`).
- **VOPR differential fuzzer (`--seed 99 --iters 150`):** `150/150` passed (`0` mismatches, `0` leaks, up to `478`-bit packed layouts, `14/14` Java TLC exact matches).
- **STITCH++ C-ABI ASan + ReleaseSafe fuzz (`wave6-audited`):** `94.0k` executions at `3.1k/s`, `495/2267` edges, corpus `317`, `0` crashes/timeouts.

## License

MIT — see [LICENSE](LICENSE).
