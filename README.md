# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)

**Find the state that breaks everything. Fast.** A native TLA+ model checker in Zig, built to tear through state spaces.

Catch race conditions, deadlocks, and protocol bugs before they ship. `tiger-tla` runs supported [TLA+](https://lamport.azurewebsites.net/tla/tla.html) `.tla` and `.cfg` files natively: no JVM, no external dependencies, and no patience for slow model checking.

- **40.7 ms vs 13.5 seconds:** On the five-model Apple M4 Max benchmark (`ReleaseSafe`), `tiger-tla` (`-workers auto`) ran **332× faster** than Java TLC (**235×** single-core) and **1.72× faster** than Rust `fasttlc 0.5.0` using **1.70× less peak RAM** (`16.8 MB` vs `28.5 MB` vs `3.25 GB`). [See the measurements and methodology](#performance-at-a-glance).
- **Drop-in CLI + C library + WASM + PlusCal:** Uses TLC-compatible flags, exit codes, and traces, plus `-json`, `-simulate`, `--por` (certified partial-order reduction), a pure-Zig PlusCal translator, 48 bundled MIT `CommunityModules`/TLAPS modules, a static C API ([`include/tiger_tla.h`](include/tiger_tla.h)), and a zero-import `wasm32-freestanding` build.
- **Audited correctness:** **549 / 573 (95.8%)** official TLC `test-model` return-code parity (**18.1×** faster than Java TLC; ahead of Rust `everystate v0.4.6` at **89.4%**), **789 / 790 (99.87%)** non-CBOR `CommunityModules` assertions, and **0 semantic mismatches / 0 crashes** across all `206` `tlaplus/Examples` specs.
- **Built with [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md):** `2,768` functions, `5,719` assertions (`2.06`/fn), zero runtime recursion, explicit bounded stacks & allocators, CI-enforced `zig build style-check`, and STITCH++ ASan/UBSan fuzzing (**0** crashes/leaks).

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

Common flags (TLC-compatible + Wave 11 extensions):

```sh
# Explicit config file & single-threaded mode
./zig-out/bin/tiger-tla -workers 1 -config MyModel.cfg MySpec.tla

# Machine-readable JSON output
./zig-out/bin/tiger-tla -json MySpec.tla

# Certified safety+deadlock Partial-Order Reduction (opt-in Mode B)
./zig-out/bin/tiger-tla --por -workers auto MyConcurrentSpec.tla

# Trace simulation mode & zero-import WebAssembly target
./zig-out/bin/tiger-tla -simulate MySpec.tla
zig build wasm

# Drop-in wrapper for scripts that invoke `java ... tlc2.TLC`
./zig-out/bin/tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto MySpec.tla
```

---

## Performance at a Glance

Across the standard 5-model benchmark suite (`Pipeline36`, `Commit`, `GameOfLife`, `Philosophers`, `Queue`) on Apple M4 Max (`100%` exact state/depth/violation parity with Java TLC):

| Engine | Single-Core (`-workers 1`) | Multi-Core (`-workers auto`) | Peak Memory | vs Java TLC (`w=1`) |
|---|---:|---:|---:|---:|
| **`tiger-tla` (Zig)** | **57.4 ms** | **40.7 ms** | **16.8 MB** | **235×** (`332×` auto) |
| `fasttlc 0.5.0` (Rust) | 99.9 ms | 70.2 ms | 28.5 MB | 135× (`192×` auto) |
| Java `TLC v1.8.0` | 13,506.5 ms | — | 3,245.0 MB | 1× |

On Linux x86_64 (`4 vCPU`, `ReleaseFast`, `15s` cap), widened Tier-1 bitpack, the slot-bytecode VM, ordered parallel general BFS, and `--por` extend those gains to dynamic and concurrent protocol specs:

| Spec (4-core Linux x86_64) | `tiger-tla` (`w=auto` / opt-in `--por`) | `everystate v0.4.6` (`w=auto`) | Java `TLC` (`w=auto`) | Highlights |
|---|---:|---:|---:|---|
| `SetSndRcv_NoFullDrop_8` | **0.174 s** (`0.206 s` `w=1`) | 0.688 s | 7.520 s | **3.95×** vs `everystate`, **43.2×** vs TLC (`384,065` states, widened bitpack) |
| `CarTalk_Model2` | **0.086 s** | 0.212 s | 1.198 s | **2.47×** vs `everystate`, **13.9×** vs TLC |
| `MCReachable` | **0.027 s** | 0.038 s | >15 s (TO) | **1.41×** vs `everystate`, **>555×** vs TLC |
| `PullRaft` | **6.06 s** (`11.00 s` `w=1`) | 2.281 s | 9.093 s | **1.50×** vs TLC (`SYMMETRY` + ordered parallel general BFS) |
| `PartitionedShards5` (`--por`) | **0.002 s** (`46` states) | 0.213 s (`100k`) | 1.509 s (`100k`) | **2,174×** state reduction (`0.444 s` Mode A → **0.002 s** Mode B) |

<details>
<summary>Full per-model benchmarks (M4 Max 9-run median)</summary>

Measured on audited Wave 11 (`e4e47fb`, `ReleaseSafe`, 9-run medians on Apple M4 Max for `tiger-tla`; existing 9-run `fasttlc 0.5.0` and 1-run Java `TLC v1.8.0` baselines):

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | **10.49** / 8.03 | **10.01** / 8.41 | 10.98 / 10.99 | 888.86 / 388.25 |
| `Commit` | **20.22** / 15.91 | **11.57** / 16.80 | 42.41 / 23.37 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **5.59** / 5.34 | **5.77** / 5.34 | 9.12 / 7.36 | 6,718.93 / 3,245.02 |
| `Philosophers` | **14.72** / 8.06 | **8.16** / 8.58 | 27.97 / 18.40 | 1,290.55 / 559.66 |
| `Queue` | **6.41** / 5.28 | **5.23** / 6.08 | 9.43 / 10.12 | 351.78 / 219.45 |
| `Store` *(violates `NoLostUpdates`)* | **3.72** / 4.64 | **3.93** / 4.64 | 5.43 / 5.53 | 255.69 / 127.44 |
| **5-Perf Total** | **57.43 ms** | **40.74 ms** | 99.91 / 70.24 ms | 13,506.49 ms |

*Notes:*
- Peak RSS across all models on M4 Max: **15.91 MB** (`tiger-tla w=1`) / **16.80 MB** (`tiger-tla w=auto`) vs **28.50 MB** (`fasttlc w=auto`, `1.70×` less) vs **3,245.02 MB** (Java TLC, `193×` less).

</details>

---

## Compatibility with Java TLC

Tested against classic Java `TLC v1.8.0` and Rust `everystate v0.4.6` across the official TLC `test-model` suite, `tlaplus/Examples`, and `CommunityModules`:

- **Official `test-model` (`573` TLC-finished configs):** **549 / 573 (95.8%)** return-code parity (**517** exact state/depth/count matches), beating Rust `everystate v0.4.6` (`512 / 573 = 89.4%`) and completing the 568-spec common subset in **78.47 s** vs Java TLC's **1,419.47 s** (**18.1×** faster).
- **`tlaplus/Examples` (`206` pairs):** **150** completed within `5s` (`w=1`: **143** exact matches + **7** specs solved where Java TLC timed out), **+5** additional completions in the `15s` `w=auto` sweep (`Disruptor_MPMC`, `MCVoting`, `SlidingPuzzles_anim`, `DijkstraMutex/LSpec`, `APtcp`), and **0 genuine semantic mismatches / 0 crashes**.
- **`CommunityModules` (`909` split `ASSUME`s):** **789 / 790 (99.87%)** non-CBOR assertions passing (with bundled MIT modules and WASM-safe TLC VOS/gzip `IOSerialize`/`IODeserialize`).

<details>
<summary>Full conformance breakdown &amp; Wave 11 verification gates</summary>

#### Additional Verification Gates (Audited Wave 11)

- **Unit tests (`zig build test --summary all`):** `252/252` passed (`0` memory leaks, incl. forced `fp=0` hash collision, `w=1` vs `w=2,4,8` parallel parity, and `--tier compare` tests).
- **TigerStyle checker (`zig build style-check`):** `2,768` functions, `5,719` assertions (`2.06` asserts/fn), `<= 100` cols, `<= 70` lines/fn, zero runtime recursion.
- **WebAssembly (`zig build wasm`):** `wasm32-freestanding` build with **0** host imports.
- **Adversarial audit (`audit-adversarial.mjs`):** `32/32` passed (`w=1` and `w=auto` vs Java TLC).
- **Built-in VOPR differential fuzzers (`--seed 777`):**
  - Mode A (`--iters 200 --tlc`): `200/200` passed (`0` mismatches, `0` leaks, `15/15` exact Java TLC matches).
  - Mode B `--por` (`--por-iters 10000`): `10,000` cases (`29,853` invariant + deadlock checks), `0` mismatches, `0` false positives, `0` leaks, verified `w=1 == w=4` parity, up to `10.80×` VOPR state reduction.
- **STITCH++ C-ABI fuzzing (`wave11-audited`, 30s ASan + UBSan):** `44.2k` executions at `1.5k/s`, `495/2267` edges, `corpus 285`, `0` crashes, `0` leaks, `0` timeouts.

</details>

---

## How It Works

`tiger-tla` pairs a strict two-tier execution engine (**Mode A**, 100% TLC-exact by default) with certified safety/deadlock partial-order reduction (**Mode B**, opt-in `--por`):

1. **Tier 1 — Widened Bit-Pack SIMD + Bytecode (`--tier auto`):** Packs fixed-width variables, records, fixed-domain scalar maps, and `SUBSET` set updates into compact bit-vectors (`>127`-bit layouts supported), lowers `INSTANCE` / `<-` overrides, `VIEW`, `SYMMETRY`, and `implied_actions` into tight SIMD/bytecode kernels, and runs parallel BFS over a shared paged visited set.
2. **Tier 2 — Slot-Bytecode VM, `Fp128` & Ordered Parallel BFS:** Lowers general specs at freeze time into compact 8-byte bytecode ([`src/general_ir.zig`](src/general_ir.zig)) with PlusCal `pc`/phase action dispatch, PINS invariant skipping, epoch-stamped `O(1)`-reset hash maps, streaming `ProductCursor`/`PrefixPruner`, lazy prefix-pruning `SYMMETRY` (+ stabilizer-chain canonicalizer), collision-safe SIMD-tagged `u128` state deduplication with incremental delta hashing, level-synchronous ordered parallel BFS, and two-frontier low-RAM mode ([`src/general_bfs.zig`](src/general_bfs.zig)).
3. **Opt-In `--por` Mode B & Liveness:** [`src/por.zig`](src/por.zig) builds conservative dependency components (with constant-key map slot refinement), enforces Peled C0–C3 + the strict BFS depth proviso in serial and parallel runs, and independently replays counterexamples against unreduced semantics before reporting. Temporal properties (`<>`, `[]`, `~>`, `WF`, `SF`) use an LTL tableau + 2-bit-packed atom caches ([`src/liveness.zig`](src/liveness.zig)).

<details>
<summary>Project layout &amp; developer commands</summary>

- `src/lexer.zig`, `src/parser.zig`, `src/cfg_parser.zig`, `src/module_loader.zig`, `src/pcal/` — iterative TLA+ / `.cfg` / PlusCal frontend
- `src/bundled.zig`, `src/bundled/`, `src/community.zig` — 48 bundled `CommunityModules`/TLAPS modules & native stdlib/extension operators
- `src/value.zig`, `src/stdlib.zig`, `src/eval.zig`, `src/general_ir.zig`, `src/general_bfs.zig` — general arena/epoch evaluator, slot-bytecode VM, `FpSet128` & ordered parallel BFS
- `src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig` — bit-pack inference, SIMD/bytecode lowering & parallel BFS
- `src/por.zig`, `src/liveness.zig`, `src/simulate.zig`, `src/conform.zig`, `src/dump.zig`, `src/pipeline.zig` — `--por` ample sets, LTL tableau liveness, simulation/conformance/dump & tier orchestration
- `src/main.zig`, `src/c_api.zig`, `src/wasm.zig`, `include/tiger_tla.h` — TLC-compatible CLI, C static library (`libtiger_tla`) & zero-import WASM module
- `src/fuzzer.zig`, `tools/style_check.zig`, `stitch/` — VOPR Mode A + Mode B differential fuzzers, TigerStyle linter & STITCH++ ASan harness

```sh
zig fmt --check src/ build.zig tools/        # Formatting
zig build style-check                        # TigerStyle rules (line/fn limits, zero recursion, assert density)
zig build test --summary all                 # Full unit test suite (0 leaks)
zig build wasm                               # Zero-import wasm32-freestanding build
zig build fuzz -- --seed 777 --iters 200     # VOPR Mode A differential fuzzer (add --por-iters 10000 for Mode B)
```

</details>

---

## License

MIT — see [LICENSE](LICENSE).
