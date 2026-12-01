# tiger-tla

A zero-dependency, TLC-compatible **TLA+ model checker** written in **Zig 0.16.0** following [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md) engineering constraints (zero runtime recursion, explicit bounded stacks, explicit arena/allocator ownership, and enforced assertion density via `zig build style-check`).

## Architecture

- **General Arena Evaluator & BFS (`src/eval.zig`, `src/general_bfs.zig`, `src/value.zig`, `src/stdlib.zig`):** Handles general TLA+ modules, lazy sets/functions, recursive operators, `CHOOSE`, nested `EXCEPT` with `@`, `ENABLED`, `EXTENDS`, `INSTANCE`, `SYMMETRY` group closure, `VIEW`, `CONSTRAINT`, `ACTION_CONSTRAINT`, `POSTCONDITION`, `ASSUME`, and `Json` (`ToJson` / `ToJsonArray` / `ToJsonObject`).
- **Bit-Pack SIMD + Bytecode Tier (`src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig`):** Automatically infers fixed-width packed state layouts (including `>127`-bit specs), compiles `Init`/`Next` transitions into SIMD bit-rules, bounded delta updates, or bytecode actions, and shares a single paged visited set with persistent worker threads. Any out-of-domain or dynamic-type transition falls back cleanly to the general tier.
- **Liveness & Fairness (`src/liveness.zig`):** Builds LTL tableau/SCC checks under `WF_vars(A)` and `SF_vars(A)` directly over packed state graphs or decoded value rows, producing TLC-compatible counterexample lassos and stuttering traces.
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
zig build fuzz -- --seed 42 --iters 150
```

Passing `--tlc /path/to/tlc` to `zig build fuzz` cross-checks randomized specs against classic Java TLC.

## Benchmarks & Oracle Conformance

Measured on commit `015eee6` (`ReleaseSafe`, 100% exact state/depth/violation parity against classic Java `TLC v1.8.0` and `fasttlc 0.5.0`):

### Apple M4 Max (9-run median for `tiger-tla` and `fasttlc 0.5.0`; 1-run baseline for Java `TLC v1.8.0`)

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | **10.13** / 7.36 | **9.96** / 7.47 | 11.05 / 10.42 | 888.86 / 388.25 |
| `Commit` | **21.16** / 15.27 | **12.88** / 16.19 | 41.35 / 23.52 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **5.73** / 4.61 | **5.85** / 4.61 | 8.99 / 7.66 | 6,718.93 / 3,245.02 |
| `Philosophers` | **15.32** / 7.38 | **8.49** / 7.89 | 26.83 / 18.37 | 1,290.55 / 559.66 |
| `Queue` | **6.55** / 4.66 | **5.47** / 5.50 | 8.93 / 9.84 | 351.78 / 219.45 |
| `Store` (`NoLostUpdates`) | **3.71** / 3.69 | **4.05** / 3.69 | 4.75 / 4.87 | 255.69 / 127.44 |
| **5-Perf Total** | **58.89 ms** | **42.65 ms** | 97.15 / 69.81 ms | 13,506.49 ms |

- Peak RSS across all models on M4 Max: **16.19 MB** (`tiger-tla w=auto`) vs **28.39 MB** (`fasttlc w=auto`) vs **3,245.02 MB** (Java `TLC v1.8.0`). Note that on `Commit -workers 1`, `tiger-tla`'s paged visited set uses **15.27 MB** vs `fasttlc`'s **14.80 MB** (`+0.47 MB`) while running `1.95x` faster (`21.16 ms` vs `41.35 ms`).
- On Linux x86_64 (`4 vCPU`), 5-perf totals on `015eee6` are **104.45 ms** (`w=1`) and **79.33 ms** (`w=auto`) vs **23,540.00 ms** for Java `TLC v1.8.0` (**225.4x** / **296.7x** faster).

### `tlaplus/Examples` Corpus Conformance (`206` `.tla`/`.cfg` pairs vs Java `TLC v1.8.0`, 5s timeout)

- `EXACT_MATCH`: **113**
- `TLC_TIMEOUT_CAND_OK`: **1** (`GameOfLife`)
- `BOTH_TIMEOUT`: **17**
- `CAND_TIMEOUT_ONLY`: **1** (`SimplifiedFastPaxos/Paxos`)
- `CAND_UNSUPPORTED` (clean `150`/`151`/`255` exit): **74**
- `REAL_MISMATCH` / crashes: **0**

Additional verification on commit `015eee6`: `32/32` adversarial audit tests, `14/14` differential fuzz tests, `150/150` VOPR differential fuzz specs (`--seed 42`), and `85.0k` ASan+ReleaseSafe STITCH++ C-ABI executions (`0` crashes/timeouts).

## License

MIT — see [LICENSE](LICENSE).
