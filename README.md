# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)

**Find the state that breaks everything. Fast.** A standalone native TLA+ model checker in Zig, built for the hardware every laptop, CI runner, server, and coding agent actually has: **CPU, RAM, and disk**.

Catch race conditions, deadlocks, and protocol bugs before they ship. `tiger-tla` runs [TLA+](https://lamport.azurewebsites.net/tla/tla.html) `.tla` and `.cfg` files straight out of one zero-dependency binary — **no JVM, no Rust compiler toolchain, no GPU required**, and **~4 ms startup** so humans and autonomous agents can edit, check, and iterate in a tight loop.

- **Built for real CPU-only servers & coding agents:** Starts in `~4 ms`, fits in a single static binary (`curl | sh`), supports machine-readable `-json` output, and offers `--diff-trace` so counterexamples print only the variables that changed at each step instead of flooding terminals or agent context windows.
- **46.5 ms vs 13.5 seconds:** On the five-model Apple M4 Max benchmark (`ReleaseSafe`, all `6,174` runtime assertions ON), `tiger-tla` (`-workers auto`) ran **290× faster** than Java TLC (**208×** single-core) and **1.51× faster** than Rust `fasttlc 0.5.0` using **1.70× less peak RAM** (`16.8 MB` vs `28.5 MB` vs `3.25 GB`). On 4-core Linux x86_64 distributed-protocol specs (`ReleaseFast`), it averages **1.58× faster** than Rust `everystate v0.4.6` across 8 complex Tier-2 specs (`PullRaft`, `Disruptor_MPMC`, `Barriers`, `MCBinarySearch`, `MCVoting`, `qrwlock`, `ticketlock`, `MCLamportMutex`). [See measurements](#performance-at-a-glance).
- **Squeezes every drop out of CPU, RAM, and disk:** Pure-Zig 64 KiB Wyhash64-checksummed disk frontiers (`-store DIR`), atomic checkpoint/resume (`-checkpoint M`, `--checkpoint-levels N`, `-recover DIR`), iterative deepening (`-dfid DEPTH`), and opt-in certified partial-order reduction (`--por`).
- **Drop-in CLI + C library + 0-Import WASM + PlusCal + CBOR:** TLC-compatible flags, exit codes, and traces, plus `-json`, `-simulate`, `--por` (certified partial-order reduction), a pure-Zig PlusCal translator, pure-Zig RFC 8949 `CBOR` (`116/116` `CBORTests` passing), 48 bundled MIT `CommunityModules`/TLAPS modules, a static C API ([`include/tiger_tla.h`](include/tiger_tla.h)), and 5 verified cross-hardware targets (`aarch64-macos`, `x86_64-linux-musl`, `aarch64-linux-musl`, `x86_64-windows-gnu`, `wasm32-freestanding` with **0 host imports**).
- **Audited correctness:** **554 / 573 (96.7%)** official TLC `test-model` return-code parity (**530 / 573** exact state/depth/count matches, ahead of Rust `everystate v0.4.6` at **512 / 573**), **16 / 20** full `CommunityModules` suites passing `100%` (including `116/116` `CBORTests` and `KSubsetAssume`), and **0 semantic mismatches / 0 crashes** across all `206` `tlaplus/Examples` configs.
- **Built with [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md):** `2,997` functions, `6,174` assertions (`2.06`/fn), zero runtime recursion, explicit bounded stacks & allocators, CI-enforced `zig build style-check`, VOPR fuzzing (`0` mismatches/leaks across `10,000` `--por` cases), and STITCH++ ASan fuzzing (`209k` executions, `0` crashes/leaks/timeouts).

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

# Disk-backed frontier + periodic atomic checkpoints & recovery (for beyond-RAM runs)
./zig-out/bin/tiger-tla -store /tmp/tla-state -checkpoint 15 MySpec.tla
./zig-out/bin/tiger-tla -recover /tmp/tla-state MySpec.tla

# Iterative deepening depth-first search & machine-readable JSON output
./zig-out/bin/tiger-tla -dfid 10 -json MySpec.tla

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

Across the standard 5-model benchmark suite (`Pipeline36`, `Commit`, `GameOfLife`, `Philosophers`, `Queue`) on Apple M4 Max (`100%` exact state/depth/violation parity with Java TLC, `ReleaseSafe` default):

| Engine | Single-Core (`-workers 1`) | Multi-Core (`-workers auto`) | Peak Memory | vs Java TLC (`w=1`) |
|---|---:|---:|---:|---:|
| **`tiger-tla` (Zig, `ReleaseSafe`)** | **65.0 ms** | **46.5 ms** | **16.8 MB** | **208×** (`290×` auto) |
| `fasttlc 0.5.0` (Rust) | 99.9 ms | 70.2 ms | 28.5 MB | 135× (`192×` auto) |
| Java `TLC v1.8.0` | 13,506.5 ms | — | 3,245.0 MB | 1× |

On Linux x86_64 (`4 vCPU`, 3-run median, `100%` exact state/depth/rc parity), Wave 12's nondeterministic slot-bytecode VM, bulk parallel arena merge, compiled liveness atoms, and fast `SYMMETRY` deliver **1.58× geomean speedup** at `w=4` (**1.54×** at `w=1`) vs Rust `everystate v0.4.6` (`cargo --release`) across 8 complex Tier-2 distributed-protocol specs:

| Spec (4-core Linux x86_64, `w=4`) | `tiger-tla` (`ReleaseFast`) | `tiger-tla` (`ReleaseSafe`) | `everystate v0.4.6` | Speedup (`ReleaseFast` vs ES) |
|---|---:|---:|---:|---:|
| `MCBinarySearch` | **0.560 s** | **0.697 s** | 1.445 s | **2.58×** |
| `qrwlock` *(safety + liveness)* | **0.135 s** | **0.247 s** | 0.279 s | **2.08×** |
| `Barriers` | **0.432 s** | **0.507 s** | 0.824 s | **1.91×** |
| `ticketlock` *(safety + liveness)* | **0.088 s** | **0.114 s** | 0.141 s | **1.60×** |
| `Disruptor_MPMC` | **0.615 s** | 0.904 s | 0.979 s | **1.59×** |
| `MCVoting` | **0.283 s** | 0.346 s | 0.402 s | **1.42×** |
| `PullRaft` *(`SYMMETRY`)* | **1.266 s** | 1.886 s | 1.502 s | **1.19×** |
| `MCLamportMutex` | 3.531 s *(3.076 s quiet)* | 4.854 s | 2.902 s | 0.82× *(w=1: **1.30×**)* |
| **8-Spec Total / Geomean (`w=4`)** | **6.910 s** (**1.58×** gm) | 9.555 s | 8.474 s | **1.58× geomean** (`7/8` wins) |

<details>
<summary>Full per-model benchmarks (M4 Max 9-run median &amp; Linux w=1 breakdown)</summary>

Measured on Wave 12 (`ReleaseSafe`, 9-run medians on Apple M4 Max for `tiger-tla`; existing 9-run `fasttlc 0.5.0` and 1-run Java `TLC v1.8.0` baselines):

| Model | `tiger-tla` `w=1` (ms / MB) | `tiger-tla` `w=auto` (ms / MB) | `fasttlc 0.5.0` `w=1` / `auto` (ms) | Java `TLC v1.8.0` `w=1` (ms / MB) |
|---|---:|---:|---:|---:|
| `Pipeline36` | **12.2** / 8.4 | **11.8** / 8.4 | 10.98 / 10.99 | 888.86 / 388.25 |
| `Commit` | **23.1** / 16.0 | **12.7** / 16.8 | 42.41 / 23.37 | 4,256.37 / 1,043.27 |
| `GameOfLife` | **6.3** / 5.4 | **6.3** / 5.4 | 9.12 / 7.36 | 6,718.93 / 3,245.02 |
| `Philosophers` | **16.0** / 8.2 | **9.6** / 8.7 | 27.97 / 18.40 | 1,290.55 / 559.66 |
| `Queue` | **7.3** / 5.4 | **6.2** / 6.2 | 9.43 / 10.12 | 351.78 / 219.45 |
| `Store` *(violates `NoLostUpdates`)* | **4.5** / 4.7 | **4.5** / 4.7 | 5.43 / 5.53 | 255.69 / 127.44 |
| **5-Perf Total** | **65.0 ms** | **46.5 ms** | 99.91 / 70.24 ms | 13,506.49 ms |

Linux x86_64 single-core (`w=1`, `ReleaseFast` vs `everystate v0.4.6`, 3-run median):
- `Barriers`: **1.217 s** vs 2.092 s (**1.72×**) · `MCBinarySearch`: **0.500 s** vs 1.118 s (**2.23×**) · `Disruptor_MPMC`: **1.435 s** vs 2.673 s (**1.86×**) · `qrwlock`: **0.154 s** vs 0.314 s (**2.04×**) · `MCVoting`: **0.770 s** vs 0.900 s (**1.17×**) · `PullRaft`: 4.162 s vs 3.956 s (0.95×) · `ticketlock`: **0.085 s** vs 0.124 s (**1.47×**) · `MCLamportMutex`: **8.328 s** vs 10.825 s (**1.30×**) — **16.65 s total vs 22.01 s (`1.54×` geomean, `7/8` wins)**.

</details>

---

## Compatibility & Verification

Tested against classic Java `TLC v1.8.0` and Rust `everystate v0.4.6` across the official TLC `test-model` suite, `tlaplus/Examples`, and `CommunityModules`:

- **Official `test-model` (`573` TLC-finished configs):** **554 / 573 (96.7%)** return-code parity and **530 / 573 (92.5%)** exact state/depth/count parity (`531 / 573` with `Github1445l` standalone), ahead of Rust `everystate v0.4.6` (`512 / 573 = 89.4%`), with **0 crashes** (`362.8 s` vs Java TLC's `2,056.1 s`).
- **`CommunityModules`:** **16 / 20** full upstream test suites passing `100%`, including **`116 / 116` `CBORTests.tla`** via our pure-Zig RFC 8949 `CBOR` implementation ([`src/cbor.zig`](src/cbor.zig)), lazy `KSubset` (`KSubsetAssume` `100%`), `ISO-8859-1` `IOUtils`, and WASM-safe TLC VOS/gzip `IOSerialize`/`IODeserialize`.
- **`tlaplus/Examples` (`206` pairs):** `CAND_UNSUPPORTED` reduced to `1`, **9** specs solved where Java TLC timed out, and **0 semantic mismatches / 0 crashes**.

<details>
<summary>Full Wave 12 verification gates &amp; cross-hardware matrix</summary>

- **Cross-hardware compilation matrix (5/5 verified):**
  - `aarch64-macos` (`ReleaseSafe`, `4.5 MB` Mach-O)
  - `x86_64-linux-musl` (`ReleaseSafe` & `ReleaseFast`, static ELF)
  - `aarch64-linux-musl` (`ReleaseSafe`, static ELF)
  - `x86_64-windows-gnu` (`ReleaseSafe`, `5.0 MB` PE32+ `.exe`)
  - `wasm32-freestanding` (`ReleaseSmall`, `1.7 MB`, **0 host imports**)
- **Unit tests (`zig build test --summary all`):** `262 / 262` passed (`0` memory leaks, including 64 KiB checksummed disk frontier & checkpoint/recover/corruption tests, `--diff-trace`, forced `fp=0` collision, `w=1` vs `w=2,4,8` parallel parity, and `--tier compare`).
- **TigerStyle checker (`zig build style-check`):** `2,997` functions, `6,174` assertions (`2.06` asserts/fn), `<= 100` cols, `<= 70` lines/fn, zero runtime recursion.
- **Adversarial TLC parity audit (`audit-adversarial.mjs`):** `32 / 32` passed (`w=1` and `w=auto` vs Java TLC).
- **Built-in VOPR differential fuzzers (`--seed 1`):**
  - Mode A (`--iters 200 --tlc`): `200 / 200` passed (`0` mismatches, `0` leaks, `15/15` exact Java TLC matches, widest `500`-bit packed state).
  - Mode B `--por` (`--por-iters 10000`): `10,000` cases (`29,860` invariant + deadlock checks), `0` mismatches, `0` false positives, `0` leaks, `544` parallel `w=4` parity checks verified, up to `10.80×` reduction.
- **STITCH++ C-ABI ASan fuzzing (`wave12`, 90s on Linux x86_64):** `209k` executions (`2.3k/s`), `495/2267` edges, `corpus 351`, `0` crashes, `0` leaks, `0` timeouts.

</details>

---

## How It Works

`tiger-tla` pairs a strict two-tier execution engine (**Mode A**, 100% TLC-exact by default) with certified safety/deadlock partial-order reduction (**Mode B**, opt-in `--por`) and a pure-Zig disk state store:

1. **Tier 1 — Widened Bit-Pack SIMD + Bytecode (`--tier auto`):** Packs fixed-width variables, records, fixed-domain scalar maps, and `SUBSET` set updates into compact bit-vectors (`>127`-bit layouts up to 512+ bits), lowers `INSTANCE` / `<-` overrides, `VIEW`, `SYMMETRY`, and `implied_actions` into tight SIMD/bytecode kernels, and runs parallel BFS over a shared paged visited set.
2. **Tier 2 — Full Nondeterministic Slot-Bytecode VM, `Fp128` & Bulk-Merged Parallel BFS:** Compiles actions (`\E`, `\/`, `x' \in S`, `x' \subseteq S`, comprehensions, `CASE`, `CHOOSE`, per-subexpression `fallback_ast`) into flat 8-byte bytecode ([`src/general_ir.zig`](src/general_ir.zig)) with `pc`/phase dispatch, PINS invariant skipping, epoch-stamped `O(1)`-reset hash maps, streaming `ProductCursor`, lazy prefix-pruning `SYMMETRY`, collision-safe SIMD-tagged `u128` deduplication with incremental delta hashing, futex-synchronized bulk-merged parallel BFS, and streaming 64 KiB Wyhash64-checksummed disk frontiers & atomic checkpoints ([`src/disk_store.zig`](src/disk_store.zig), [`src/general_bfs.zig`](src/general_bfs.zig)).
3. **Opt-In `--por` Mode B & Compiled Liveness:** [`src/por.zig`](src/por.zig) builds conservative dependency components, enforces Peled C0–C3 + the strict BFS depth proviso in serial and parallel runs, and independently replays counterexamples against unreduced semantics before reporting. Temporal properties (`<>`, `[]`, `~>`, `WF`, `SF`) use an LTL tableau with compiled bytecode action/state atoms and 2-bit-packed atom caches ([`src/liveness.zig`](src/liveness.zig)).

<details>
<summary>Project layout &amp; developer commands</summary>

- `src/lexer.zig`, `src/parser.zig`, `src/cfg_parser.zig`, `src/module_loader.zig`, `src/pcal/` — iterative TLA+ / `.cfg` / PlusCal frontend
- `src/bundled.zig`, `src/bundled/`, `src/community.zig`, `src/cbor.zig` — 48 bundled `CommunityModules`/TLAPS modules, pure-Zig RFC 8949 `CBOR`, & native stdlib/extension operators
- `src/value.zig`, `src/stdlib.zig`, `src/eval.zig`, `src/general_ir.zig`, `src/general_bfs.zig`, `src/disk_store.zig` — general arena/epoch evaluator, nondeterministic slot-bytecode VM, `FpSet128`, bulk-merged parallel BFS & checksummed disk store/checkpoints
- `src/bitpack_infer.zig`, `src/bitpack_ir.zig`, `src/bitpack_bfs.zig` — bit-pack inference, SIMD/bytecode lowering & parallel BFS
- `src/por.zig`, `src/liveness.zig`, `src/simulate.zig`, `src/conform.zig`, `src/dump.zig`, `src/pipeline.zig` — `--por` ample sets, LTL tableau liveness, simulation/conformance/dump & tier orchestration
- `src/main.zig`, `src/c_api.zig`, `src/wasm.zig`, `include/tiger_tla.h` — TLC-compatible CLI, C static library (`libtiger_tla`) & zero-import WASM module
- `src/fuzzer.zig`, `tools/style_check.zig`, `stitch/` — VOPR Mode A + Mode B differential fuzzers, TigerStyle linter & STITCH++ ASan harness

```sh
zig fmt --check src/ build.zig tools/        # Formatting
zig build style-check                        # TigerStyle rules (line/fn limits, zero recursion, assert density)
zig build test --summary all                 # Full unit test suite (0 leaks)
zig build wasm                               # Zero-import wasm32-freestanding build
zig build fuzz -- --seed 1 --iters 200       # VOPR Mode A differential fuzzer (add --por-fuzz --por-iters 10000 for Mode B)

# Manual-only GitHub Actions (never auto-run on push/tag)
gh workflow run ci.yml                       # Run full Linux/macOS/Windows/WASM CI on demand
gh workflow run release.yml -f tag=v0.2.0    # Build, verify & publish a new GitHub Release on demand
```

</details>

---

## License

MIT — see [LICENSE](LICENSE).
