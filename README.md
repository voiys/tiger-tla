# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)

**Find the state that breaks everything. Fast.** A standalone native TLA+ model checker in Zig, built for the hardware every laptop, CI runner, server, and coding agent actually has: **CPU, RAM, and disk**.

Catch race conditions, deadlocks, and protocol bugs before they ship. `tiger-tla` runs [TLA+](https://lamport.azurewebsites.net/tla/tla.html) `.tla` and `.cfg` files straight out of one zero-dependency binary — **no JVM, no Rust compiler toolchain, no GPU required**, and **~4 ms startup** so humans and autonomous agents can edit, check, and iterate in a tight loop.

- **Built for real CPU-only servers & coding agents:** Starts in `~4 ms`, fits in a single static binary (`curl | sh`), supports machine-readable `-json` output, and offers `--diff-trace` so counterexamples print only the variables that changed at each step instead of flooding terminals or agent context windows.
- **45.9 ms vs 13.5 seconds:** On the five-model Apple M4 Max benchmark (`ReleaseSafe`, all `6,961` runtime assertions ON), `tiger-tla` (`-workers auto`) ran **294× faster** than Java TLC (**204×** single-core) and **1.53× faster** than Rust `fasttlc 0.5.0` using **1.68× less peak RAM** (`17.0 MB` vs `28.5 MB` vs `3.25 GB`). On 4-core Linux x86_64 distributed-protocol specs, it sweeps **8 for 8** against Rust `everystate v0.4.6` across 8 complex Tier-2 specs (`PullRaft`, `Disruptor_MPMC`, `Barriers`, `MCBinarySearch`, `MCVoting`, `qrwlock`, `ticketlock`, `MCLamportMutex`) — averaging **2.30× geomean speedup** (`3.98s` vs `7.89s` total, **1.98×**) in `ReleaseFast`, and **1.64× geomean** (`5.31s` vs `7.89s`, **1.49×**) even in default `ReleaseSafe`. [See measurements](#performance-at-a-glance).
- **Squeezes every drop out of CPU, RAM, disk, and SMT:** Pure-Zig partitioned `TGRD0001`-checksummed disk-backed `FpSet128` spill (`-store DIR -fpmem MB`), multi-core parallel disk BFS & atomic checkpoints (`-workers auto`, `-checkpoint M`, `--checkpoint-levels N`, `-recover DIR`) — cutting RAM by **19–23×** (`818.9 MiB → 35.8–42.9 MiB` flat) with **2.96×** 8-core speedup on a `4.51M`-state `MCLamportMutex` run — plus iterative deepening (`-dfid DEPTH`), opt-in certified partial-order reduction (`--por`), and an opt-in pure-Zig `QF_LIA` + Boolean CDCL(T) symbolic BMC + k-induction backend (`--symbolic --symbolic-depth N`) for huge integer ranges (`1..10^9`) and unbounded `Nat`/`Int` proofs.
- **Drop-in CLI + C library + 0-Import WASM + PlusCal + CBOR:** TLC-compatible flags, exit codes, and traces, plus `-json`, `-simulate`, `-fp <0..130>` (all `131` TLC `FP64` polynomials), `--por` (certified partial-order reduction), `--symbolic` (`QF_LIA` + Boolean BMC & k-induction, 100% WASM-compatible), a pure-Zig PlusCal translator, pure-Zig RFC 8949 `CBOR` (`116/116` `CBORTests` passing), 48 bundled MIT `CommunityModules`/TLAPS modules, a static C API ([`include/tiger_tla.h`](include/tiger_tla.h)), and 5 verified cross-hardware targets (`aarch64-macos`, `x86_64-linux-musl`, `aarch64-linux-musl`, `x86_64-windows-gnu`, `wasm32-freestanding` with **0 host imports**).
- **Audited correctness:** **563 / 573 (98.3%)** official TLC `test-model` return-code parity (**547 / 573** strict exact state/depth/count matches, ahead of Rust `everystate v0.4.6` at **512 / 573**; **568 / 573** RC excluding `5` upstream `tla2tools` `#1515` oracle bugs), **`CommunityModules` `AllTests.tla` (`19/19` suites) passing 100%** (**18 / 20** standalone, remaining 2 fail identically in Java TLC), and **0 semantic mismatches / 0 crashes** across all `206` `tlaplus/Examples` configs (**13** solved where Java TLC timed out).
- **Built with [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md):** `3,479` functions, `6,961` assertions (`2.00`/fn), zero runtime recursion, explicit bounded stacks & allocators, CI-enforced `zig build style-check`, VOPR fuzzing (`0` mismatches/leaks across `200` TLC, `2,000` `--por`, `200` `--disk-fuzz`, and `500` `--symbolic-fuzz` cases), and STITCH++ ASan fuzzing (`123k` execs, `0` crashes/leaks/timeouts).

---

## Quickstart

### Install pre-built binary (recommended — no Zig required)

Pre-built **ReleaseSafe** binaries (with SHA-256 verification) are published on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest) for macOS (Apple Silicon & Intel), Linux (static x86_64 & ARM64), Windows (x86_64), and zero-import WebAssembly:

```sh
# macOS & Linux
curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex
```

Run it on any TLA+ spec and `.cfg` file:

```sh
tiger-tla -workers auto Spec.tla
```

### Build from source

Requires **Zig 0.16.0** (zero external dependencies):

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
./zig-out/bin/tiger-tla -workers auto Spec.tla
```

Common flags (TLC-compatible + Wave 12 extensions):

```sh
# Explicit config file & single-threaded mode
./zig-out/bin/tiger-tla -workers 1 -config MyModel.cfg MySpec.tla

# Diff-only counterexample trace (prints only changed variables after State 1)
./zig-out/bin/tiger-tla --diff-trace -config MyModel.cfg MySpec.tla

# Multi-core disk-backed frontier + bounded RAM fingerprint spill (-fpmem) & checkpoint recovery
./zig-out/bin/tiger-tla -workers auto -store /tmp/tla-state -fpmem 64 -checkpoint 15 MySpec.tla
./zig-out/bin/tiger-tla -workers auto -recover /tmp/tla-state MySpec.tla

# Iterative deepening depth-first search & machine-readable JSON output
./zig-out/bin/tiger-tla -dfid 10 -json MySpec.tla

# Certified safety+deadlock Partial-Order Reduction (opt-in Mode B)
./zig-out/bin/tiger-tla --por -workers auto MyConcurrentSpec.tla

# Symbolic BMC + simple-path k-induction over pure-Zig QF_LIA + Booleans (opt-in Mode C)
./zig-out/bin/tiger-tla --symbolic --symbolic-depth 32 MyUnboundedSpec.tla

# Trace simulation mode & zero-import WebAssembly target
./zig-out/bin/tiger-tla -simulate MySpec.tla
zig build wasm

# Drop-in wrapper for scripts that invoke `java ... tlc2.TLC`
./zig-out/bin/tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto MySpec.tla
```

---

## Performance at a Glance

Across the standard 5-model benchmark suite (`Pipeline36`, `Commit`, `GameOfLife`, `Philosophers`, `Queue`) on Apple M4 Max (`100%` exact state/depth/violation parity with Java TLC, `ReleaseSafe` default):

| Engine | Single-Core (`-workers 1`) | Multi-Core (`-workers auto`) | Peak Memory | vs Java TLC (`w=1`) |
|---|---:|---:|---:|---:|
| **`tiger-tla` (Zig, `ReleaseSafe`)** | **66.3 ms** | **45.9 ms** | **17.0 MB** | **204×** (`294×` auto) |
| `fasttlc 0.5.0` (Rust) | 99.9 ms | 70.2 ms | 28.5 MB | 135× (`192×` auto) |
| Java `TLC v1.8.0` | 13,506.5 ms | — | 3,245.0 MB | 1× |

On Linux x86_64 (`4 vCPU`, 3-run median, `100%` exact state/depth/rc parity), double-buffered frontiers, epoch-stamped `StageSlot` arenas, adaptive delta fingerprinting, and a flat comptime VM jump table deliver **8 for 8 wins** over Rust `everystate v0.4.6` (`cargo --release`) in **both** `ReleaseFast` (**2.30× geomean**, **1.98×** total time) and default shipping `ReleaseSafe` (**1.64× geomean**, **1.49×** total time, all assertions ON) at `w=4`:

| Spec (4-core Linux x86_64, `w=4`) | `tiger-tla` (`ReleaseFast`) | `tiger-tla` (`ReleaseSafe`) | `everystate v0.4.6` | Speedup vs ES (`Fast` / `Safe`) |
|---|---:|---:|---:|---:|
| `MCBinarySearch` | **0.305 s** | **0.392 s** | 1.291 s | **4.24×** (`3.29×` Safe) |
| `qrwlock` *(safety + liveness)* | **0.101 s** | **0.163 s** | 0.280 s | **2.77×** (`1.72×` Safe) |
| `Disruptor_MPMC` | **0.294 s** | **0.435 s** | 0.810 s | **2.76×** (`1.86×` Safe) |
| `Barriers` | **0.262 s** | **0.362 s** | 0.703 s | **2.68×** (`1.94×` Safe) |
| `ticketlock` *(safety + liveness)* | **0.053 s** | **0.087 s** | 0.123 s | **2.31×** (`1.41×` Safe) |
| `MCVoting` | **0.177 s** | **0.232 s** | 0.311 s | **1.76×** (`1.34×` Safe) |
| `MCLamportMutex` | **1.866 s** | **2.454 s** | 3.142 s | **1.68×** (`1.28×` Safe) |
| `PullRaft` *(`SYMMETRY`)* | **0.924 s** | **1.180 s** | 1.231 s | **1.33×** (`1.04×` Safe) |
| **8-Spec Total / Geomean (`w=4`)** | **3.982 s** (**2.30×** gm) | **5.305 s** (**1.64×** gm) | 7.891 s | **1.98×** total (**8/8** wins in both) |

<details>
<summary>Full per-model benchmarks (M4 Max 9-run median &amp; Linux w=1 breakdown)</summary>

Measured in `ReleaseSafe` (9-run medians on Apple M4 Max for `tiger-tla`; existing 9-run `fasttlc 0.5.0` and 1-run Java `TLC v1.8.0` baselines):

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | **12.8** / 8.2 | **10.9** / 8.5 | 10.98 / 10.99 | 888.86 / 388.25 |
| `Commit` | **23.3** / 16.1 | **13.8** / 17.0 | 42.41 / 23.37 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **6.8** / 5.5 | **6.0** / 5.5 | 9.12 / 7.36 | 6,718.93 / 3,245.02 |
| `Philosophers` | **16.2** / 8.2 | **9.2** / 8.8 | 27.97 / 18.40 | 1,290.55 / 559.66 |
| `Queue` | **7.3** / 5.4 | **5.9** / 6.3 | 9.43 / 10.12 | 351.78 / 219.45 |
| `Store` *(violates `NoLostUpdates`)* | **4.2** / 5.0 | **4.4** / 5.0 | 5.43 / 5.53 | 255.69 / 127.44 |
| **5-Perf Total** | **66.3 ms** | **45.9 ms** | 99.91 / 70.24 ms | 13,506.49 ms |

Linux x86_64 single-core (`w=1`, `ReleaseFast` vs `everystate v0.4.6`, 3-run median):
- `Barriers`: **0.800 s** vs 1.982 s (**2.48×**) · `MCBinarySearch`: **0.339 s** vs 1.049 s (**3.09×**) · `Disruptor_MPMC`: **0.755 s** vs 2.525 s (**3.35×**) · `qrwlock`: **0.107 s** vs 0.333 s (**3.12×**) · `MCVoting`: **0.546 s** vs 0.894 s (**1.64×**) · `PullRaft`: **2.734 s** vs 4.339 s (**1.59×**) · `ticketlock`: **0.068 s** vs 0.122 s (**1.79×**) · `MCLamportMutex`: **5.921 s** vs 11.497 s (**1.94×**) — **`11.270 s` total vs `22.741 s` (`2.28×` geomean, `2.02×` total, `8/8` wins)**; default `ReleaseSafe`: **`15.080 s`** (`1.64×` geomean, `1.51×` total, **`8/8` wins**).

</details>

---

## Compatibility & Verification

Tested against classic Java `TLC v1.8.0` and Rust `everystate v0.4.6` across the official TLC `test-model` suite, `tlaplus/Examples`, and `CommunityModules`:

- **Official `test-model` (`573` TLC-finished configs):** **563 / 573 (98.3%)** return-code parity (**568 / 573** excluding `5` upstream `tla2tools` `#1515` oracle bugs), **547 / 573 (95.5%)** strict exact state/depth/count parity (**538 / 573** audit exact), ahead of Rust `everystate v0.4.6` (`512 / 573 = 89.4%`), with **0 crashes** and **0 regressions**.
- **`CommunityModules`:** **`AllTests.tla` (`-fp 1`, `19/19` suites) passing 100% in 8.56s** and **18 / 20** standalone upstream test suites passing `100%` (remaining 2 fail identically in Java TLC), including all `131` TLC `FP64` polynomials (`-fp <0..130>`), `GraphViz!DotDiGraph`, iterative `VectorClocks!IsCausalOrder`, **`116 / 116` `CBORTests.tla`** via our pure-Zig RFC 8949 `CBOR` implementation ([`src/cbor.zig`](src/cbor.zig)), lazy `KSubset` (`KSubsetAssume` `100%`), `ISO-8859-1` `IOUtils`, and WASM-safe TLC VOS/gzip `IOSerialize`/`IODeserialize`.
- **`tlaplus/Examples` (`206` pairs):** `145` exact + **13** specs solved where Java TLC timed out (`+2`: `MCEWD687a`, `APtcp`), and **0 semantic mismatches / 0 crashes**.

<details>
<summary>Full verification gates &amp; cross-hardware matrix</summary>

- **Cross-hardware compilation matrix (5/5 verified in Release):**
  - `aarch64-macos` (`ReleaseSafe`, `5.2 MB` Mach-O)
  - `x86_64-linux-musl` (`ReleaseSafe` & `ReleaseFast`, static ELF)
  - `aarch64-linux-musl` (`ReleaseSafe`, static ELF)
  - `x86_64-windows-gnu` (`ReleaseSafe`, PE32+ `.exe`)
  - `wasm32-freestanding` (`ReleaseSmall`, `2.0 MB` / `2,099,607 B`, **0 host imports**)
- **Unit tests (`zig build test --summary all`):** `290 / 290` passed (`0` skipped, `0` memory leaks, including pure-Zig `QF_LIA` + Boolean CDCL(T) SMT & symbolic BMC / k-induction / deadlock / trace-replay tests, partitioned disk `FpSet128` spill/compaction, 64 KiB checksummed disk frontier & parallel `-store`/`-recover`/corruption tests, `--diff-trace`, TLC `FP64` & lazy-fcn/liveness parity tests, forced `fp=0` collision, `w=1` vs `w=2,4,8` parallel parity, and `--tier compare`).
- **TigerStyle checker (`zig build style-check`):** `3,479` functions, `6,961` assertions (`2.00` asserts/fn), `<= 100` cols, `<= 70` lines/fn, zero runtime recursion.
- **Adversarial TLC parity audit (`audit-adversarial.mjs`):** `32 / 32` passed (`w=1` and `w=auto` vs Java TLC).
- **Built-in VOPR differential fuzzers (`--seed 1`):**
  - Mode A (`--iters 200 --tlc`): `200 / 200` passed (`0` mismatches, `0` leaks, `15/15` exact Java TLC matches, widest `500`-bit packed state).
  - Mode B `--por` (`--por-iters 2000`): `2,000 / 2,000` cases (`5,981` property checks, `0` mismatches, `0` false positives, `0` leaks).
  - Disk-spill parity (`--disk-fuzz --disk-iters 200`): `200 / 200` forced-spill `-store` (`w=1` & `w=4`) vs RAM parity passed (`0` mismatches, `0` leaks, exact traces).
  - Mode C `--symbolic-fuzz` (`--symbolic-iters 500`): `500 / 500` passed (`255` `proved-ok` up to `k=2`, `174` `invariant`, `71` `deadlock`, `0` mismatches, `0` false proofs, `0` leaks).
- **STITCH++ C-ABI ASan fuzzing (`bx_rpasj3qb`, 60s on Linux x86_64):** `123k` executions (`2.0k/s`), `495/2267` edges, `corpus 352`, `0` crashes, `0` leaks, `0` timeouts.

</details>

---

## How It Works

`tiger-tla` pairs a strict two-tier execution engine (**Mode A**, 100% TLC-exact by default) with certified safety/deadlock partial-order reduction (**Mode B**, opt-in `--por`), a symbolic SMT engine (**Mode C**, opt-in `--symbolic`), and a pure-Zig disk state store:

1. **Tier 1 — Widened Bit-Pack SIMD + Bytecode (`--tier auto`):** Packs fixed-width variables, records, fixed-domain scalar maps, and `SUBSET` set updates into compact bit-vectors (`>127`-bit layouts up to 512+ bits), lowers `INSTANCE` / `<-` overrides, `VIEW`, `SYMMETRY`, and `implied_actions` into tight SIMD/bytecode kernels, and runs parallel BFS over a shared paged visited set.
2. **Tier 2 — Full Nondeterministic Slot-Bytecode VM, `Fp128` (RAM + Disk Spill) & Parallel Disk BFS:** Compiles actions (`\E`, `\/`, `x' \in S`, `x' \subseteq S`, comprehensions, `CASE`, `CHOOSE`, per-subexpression `fallback_ast`) into flat 8-byte bytecode ([`src/general_ir.zig`](src/general_ir.zig)) with `pc`/phase dispatch, PINS invariant skipping, epoch-stamped `O(1)`-reset hash maps, streaming `ProductCursor`, lazy prefix-pruning `SYMMETRY`, collision-safe SIMD-tagged `u128` deduplication with incremental delta hashing, radix-partitioned `TGRD0001`-checksummed `FpSet128` disk spill (`-fpmem`), futex-synchronized bulk-merged parallel BFS, and streaming 64 KiB checksummed disk frontiers & parallel atomic checkpoint/recovery ([`src/disk_store.zig`](src/disk_store.zig), [`src/general_bfs.zig`](src/general_bfs.zig)).
3. **Opt-In `--por` Mode B & Compiled Liveness:** [`src/por.zig`](src/por.zig) builds conservative dependency components, enforces Peled C0–C3 + the strict BFS depth proviso in serial and parallel runs, and independently replays counterexamples against unreduced semantics before reporting. Temporal properties (`<>`, `[]`, `~>`, `WF`, `SF`) use an LTL tableau with compiled bytecode action/state atoms and 2-bit-packed atom caches ([`src/liveness.zig`](src/liveness.zig)).
4. **Opt-In `--symbolic` Mode C (`QF_LIA` + Boolean BMC & k-Induction):** [`src/smt.zig`](src/smt.zig) implements a pure-Zig iterative CDCL(T) solver (2-watched literals, 1-UIP conflict analysis, EVSIDS, Luby restarts, Dutertre-de Moura Simplex tableau over exact `i128` rationals, fixed-mod-1 Diophantine parity cuts, and bounded iterative integer branch-and-bound). [`src/symbolic.zig`](src/symbolic.zig) runs BMC + simple-path k-induction over huge integer ranges (`1..10^9`), unbounded `Nat`/`Int`, finite enums, records/tuples, and `[D -> R]` maps with exact deadlock encoding and independent `eval.ModelEnv` counterexample replay, zero recursion, and zero WASM host imports.

<details>
<summary>Project layout &amp; developer commands</summary>

- `src/lexer.zig`, `src/parser.zig`, `src/cfg_parser.zig`, `src/module_loader.zig`, `src/pcal/` — iterative TLA+ / `.cfg` / PlusCal frontend
- `src/bundled.zig`, `src/bundled/`, `src/community.zig`, `src/cbor.zig` — 48 bundled `CommunityModules`/TLAPS modules, pure-Zig RFC 8949 `CBOR`, & native stdlib/extension operators
- `src/value.zig`, `src/stdlib.zig`, `src/eval.zig`, `src/general_ir.zig`, `src/general_bfs.zig`, `src/disk_store.zig` — general arena/epoch evaluator, nondeterministic slot-bytecode VM, `FpSet128`, bulk-merged parallel BFS & checksummed disk store/checkpoints
- `src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig` — bit-pack inference, SIMD/bytecode lowering & parallel BFS
- `src/por.zig`, `src/smt.zig`, `src/symbolic.zig`, `src/liveness.zig`, `src/simulate.zig`, `src/conform.zig`, `src/dump.zig`, `src/pipeline.zig` — `--por` ample sets, `--symbolic` CDCL(T) SMT + BMC/k-induction, LTL tableau liveness, simulation/conformance/dump & tier orchestration
- `src/main.zig`, `src/c_api.zig`, `src/wasm.zig`, `include/tiger_tla.h` — TLC-compatible CLI, C static library (`libtiger_tla`) & zero-import WASM module
- `src/fuzzer.zig`, `tools/style_check.zig`, `stitch/` — VOPR Mode A + Mode B differential fuzzers, TigerStyle linter & STITCH++ ASan harness

```sh
zig fmt --check src/ build.zig tools/        # Formatting
zig build style-check                        # TigerStyle rules (line/fn limits, zero recursion, assert density)
zig build test --summary all                 # Full unit test suite (0 leaks)
zig build wasm                               # Zero-import wasm32-freestanding build
zig build fuzz -- --seed 1 --iters 200       # VOPR Mode A differential fuzzer (add --por-fuzz, --disk-fuzz, or --symbolic-fuzz)

# Manual-only GitHub Actions (never auto-run on push/tag)
gh workflow run ci.yml                       # Run full Linux/macOS/Windows/WASM CI on demand
gh workflow run release.yml -f tag=v0.2.0    # Build, verify & publish a new GitHub Release on demand
```

</details>

---

## License

MIT — see [LICENSE](LICENSE).
