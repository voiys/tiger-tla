# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)

**Find the state that breaks everything. Fast.**

## TL;DR

`tiger-tla` is a standalone [TLA+](https://lamport.azurewebsites.net/tla/tla.html) model checker written in Zig. Drop it in where Java TLC runs to catch race conditions, deadlocks, and protocol bugs in milliseconds instead of waiting for a JVM to spin up.

- **One binary, zero setup:** No Java, no Rust compiler at runtime, no GPU required. Starts in `~4 ms`, works on macOS, Linux, Windows, and zero-import WebAssembly, and speaks TLC's flags and exit codes.
- **Built for laptops, CI runners, and coding agents:** Check specs on every edit with `-json` output, `--diff-trace` minimal deltas, opt-in `--cache` (two-stage BLAKE3 cache that re-checks changed invariants without re-running BFS), `--trace` (first-class NDJSON execution trace validation with bounded hidden-step bridging and coverage gates), and `-DTLA-Library` / `TLA_LIBRARY` module search paths.
- **Proofs, symmetry, and disk scale:** Uses all CPU cores, spills huge state spaces to disk with flat memory (`-store -fpmem`) and resumable checkpoints (`-recover`), auto-reduces symmetric model values (`--auto-symmetry`), proves inductive invariants explicitly with reachable/unreachable CTI triage (`--prove`), and handles unbounded integers symbolically (`--symbolic`).
- **Honest TLC compatibility:** **`412 / 412` (`100%`)** exact match on the official TLA+ Foundation [`ValidationTestSuite`](https://github.com/tlaplus/ValidationTestSuite) (`0` panics, `0` errors), **`161 / 195`** on [`model-checker-hardening`](https://github.com/tlaplus/model-checker-hardening) (`0` panics, `0` verdict/count mismatches), **99.3%** on Java TLC's unit suite (`575 / 579` excl. `9` upstream `#1515` bugs; `575 / 588` raw), **100%** on `CommunityModules` (`19 / 19`), and **bit-for-bit parity** with TLC `-Dtlc2.tool.impl.Tool.cdot=true` on `\cdot` action composition (`MCCRDT`: `1,350,001` generated / `25,000` distinct).

---

## How It Compares

### Laptop: Apple M4 Max (5-model suite, `100%` exact TLC state counts)

| Checker | Version | Setup | Multi-Core (`auto`) | Single-Core (`1`) | Peak RAM | Disk Spill | Symbolic Mode |
|---|---|---|---:|---:|---:|:---:|:---:|
| **`tiger-tla`** | **`v0.4.0`** | **Single Zig binary (`ReleaseSafe`)** | **38.8 ms** | **57.7 ms** | **16.4 MB** | **Yes** *(parallel + checkpoints)* | **Yes** *(`--symbolic`, `--prove`)* |
| [`fasttlc`](https://github.com/danialhasan/fasttlc) | `v0.6.0` | Single Rust binary | 47.8 ms | 82.4 ms | 18.9 MB | SQLite | No |
| [`everystate`](https://github.com/mattzcarey/everystate) | `v0.4.6` | Rust binary / npm / WASM | 728.6 ms | 6,701.5 ms | 274.8 MB | SQLite | No |
| [`IronTLA`](https://github.com/miolini/irontla) | `edff453` | Pure LLVM IR binary | 2,003.3 ms | 14,725.5 ms | 72.8 MB | No | No |
| [`warpspec`](https://github.com/praveenperera/warpspec) | `v0.1.0` | Generates Rust + `cargo` (CPU / GPU) | 2,891.6 ms *(warm)* / 17.1 s *(cold)* | — | 1,015.5 MB | No | No |
| [Java `TLC`](https://github.com/tlaplus/tlaplus) | `v1.8.0` | JVM (`tla2tools.jar`) | 4,889.9 ms | 13,506.5 ms | 3,251.1 MB | Yes | No |

### Server: 8-vCPU Linux x86_64 — Same-Machine Benchmarks (AMD EPYC, `-workers auto`)

Tested head-to-head on the exact same machine across **Fast Suite** (`5` models + `Store` bug gate) and **Real-World `tlaplus/Examples`** (`MCLamportMutex`, `Barriers`, `MCVoting`, `MCBinarySearch`):

| Checker | Version | Fast Suite (`6/6`) | Fast RAM | `tlaplus/Examples` (`4/4`) | Examples RAM |
|---|---|---:|---:|---:|---:|
| **`tiger-tla`** | **`v0.3.0`** | **48.8 ms** *(6/6)* | **14.6 MB** | **661.6 ms** *(4/4)* | **76.1 MB** |
| [`fasttlc`](https://github.com/danialhasan/fasttlc) | `v0.6.0` | 51.7 ms *(6/6)* | 37.6 MB | 2,238.6 ms *(4/4)* | 1,003.4 MB |
| [`diodor`](https://github.com/enode/diodor) *(`--fingerprint`)* | `v0.1.0` | 621.2 ms *(6/6)* | 50.1 MB | 1/4 *(`MCLamportMutex` 193.5 ms)* | 84.2 MB |
| [`manyan`](https://github.com/soasme/manyan) *(C11)* | `v0.20.5` | 840.1 ms *(6/6)* | 39.9 MB | 1/4 *(`MCLamportMutex` 1,022.0 ms)* | 103.2 MB |
| [`everystate`](https://github.com/mattzcarey/everystate) | `v0.4.6` | 1,670.7 ms *(6/6)* | 220.7 MB | 2,253.9 ms *(4/4)* | 1,007.5 MB |
| [`tlx`](https://github.com/tlaplus-x/tlx) *(Cranelift JIT)* | `v0.2.0` | 5/6 *(auto-symmetry on `Commit`)* | 123.5 MB | 1/4 *(`MCLamportMutex` 547.4 ms)* | 214.0 MB |
| [Java `TLC`](https://github.com/tlaplus/tlaplus) | `v1.8.0` | 8,739.1 ms *(6/6)* | 1,449.9 MB | 1/4 *(`MCLamportMutex` 5,627.5 ms)* | 1,573.4 MB |
| [`warpspec`](https://github.com/praveenperera/warpspec) *(warm CPU)* | `v0.1.0` | 17,571.7 ms *(6/6)* | 679.9 MB | 9,526.8 ms *(4/4)* | 964.3 MB |
| [`spock`](https://github.com/leostera/spock) *(`.spock` ports, CPU `--no-cache`)* | `v0.11.0` | — *(uses `.spock` language)* | — | 610.8 ms *(4/4)* | 110.4 MB |

> **Notes for fairness:**
> - `tiger-tla` runs in default **`ReleaseSafe`** mode — all `8,876` runtime safety assertions stay **on**.
> - The 8-checker Server comparison table above preserves our frozen `v0.3.0` same-machine run; the dedicated 8-vCPU Linux `tiger-tla v0.4.0` vs `spock v0.11.0` table below was measured freshly head-to-head on the same 8-vCPU host (`MCLamportMutex` 8w + 1w, `PaxosCommit` `1.65 s` vs `5.81 s`, `EWD998Small` `1.02 s` vs `33.24 s`).
> - `warpspec` and `spock` also support GPU acceleration (`CUDA` / `Metal`); these tables measure CPU-only (`--cpu` / default CPU without `--cache`).
> - `spock` does not run `.tla` files directly — it uses its own Rust-like `.spock` language (Cranelift JIT); above it runs its official `specs/pairs.json` ports of those 4 `tlaplus/Examples` models with exact matching state counts.
> - On `tlaplus/Examples`, `diodor`, `tlx`, `manyan`, and bare Java `TLC` failed 3 of 4 specs out of the box because they don't bundle `CommunityModules`/`TLAPS` — though on `MCLamportMutex` (`724K` states), `diodor` (`193.5 ms` / `84.2 MB`) and `tlx` (`547.4 ms`) are notably fast (`tiger-tla v0.3.0`: `260.7 ms` / `48.2 MB`, `917.6 ms` / `38.8 MB` on 1 core).
> - On a `4.51M`-state `MCLamportMutex` disk-spill stress run (`-store -fpmem 16`), `tiger-tla` held peak RAM flat at **`35.8–42.9 MiB`** (`19–23×` lower than pure RAM) with `2.96×` 8-core speedup.

<details>
<summary>Per-model M4 Max &amp; 8-core Linux breakdown</summary>

**Apple M4 Max** — median wall time in ms (`-workers auto` / `-workers 1` where measured):

| Model | `tiger-tla v0.4.0` | `fasttlc v0.6.0` | `everystate v0.4.6` | `IronTLA edff453` | `warpspec v0.1.0` *(warm CPU)* | Java `TLC v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|
| `Pipeline36` | 10.3 / 10.4 | **9.0** / **9.6** | 45.9 / 42.7 | 46.0 / 236.9 | 24.2 | 1,035.1 / 888.9 |
| `Commit` | **9.9** / **21.5** | 12.7 / 34.4 | 149.8 / 1,246.7 | 188.5 / 1,268.8 | 55.7 | 1,023.6 / 4,256.4 |
| `GameOfLife` | **5.0** / **4.7** | 6.2 / 8.1 | 466.9 / 5,158.3 | 1,678.9 / 12,748.6 | 2,720.2 | 1,725.3 / 6,718.9 |
| `Philosophers` | **8.3** / **14.6** | 11.8 / 22.3 | 49.6 / 215.6 | 74.6 / 444.7 | 57.9 | 729.3 / 1,290.6 |
| `Queue` | **5.3** / **6.6** | 8.1 / 8.0 | 16.4 / 38.2 | 15.3 / 26.5 | 33.6 | 376.6 / 351.8 |
| **5-Model Total** | **38.8** / **57.7** | 47.8 / 82.4 | 728.6 / 6,701.5 | 2,003.3 / 14,725.5 | 2,891.6 | 4,889.9 / 13,506.5 |

**8-vCPU Linux (AMD EPYC) `tlaplus/Examples`** — same machine, median of 3 warm runs (ms):

| Model *(distinct states)* | `tiger-tla v0.3.0` | `fasttlc v0.6.0` | `everystate v0.4.6` | `warpspec v0.1.0` | `diodor v0.1.0` | `tlx v0.2.0` | `manyan v0.20.5` | Java `TLC v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` *(724,274)* | 260.7 | 1,100.8 | 1,138.6 | 699.6 | **193.5** | 547.4 | 1,022.0 | 5,627.5 |
| `Barriers` *(29,279)* | **114.9** | 285.6 | 332.6 | 144.5 | — | — | — | — |
| `MCVoting` *(77)* | **14.0** | 20.8 | 22.9 | 24.4 | — | — | — | — |
| `MCBinarySearch` *(27,953)* | **272.0** | 831.4 | 759.8 | 8,658.4 | — | — | — | — |
| **4-Spec Total** | **661.6** | 2,238.6 | 2,253.9 | 9,526.8 | — | — | — | — |

**8-vCPU Linux — `tiger-tla v0.4.0` (`.tla`) vs [`spock v0.11.0`](https://github.com/leostera/spock) (`.spock` ports, CPU `--no-cache`)** on the exact same 8-vCPU host (median of 3 runs, all exact state-count matches):

| Model *(distinct states)* | `tiger-tla v0.4.0` | `tiger-tla` RAM | `spock v0.11.0` | `spock` RAM |
|---|---:|---:|---:|---:|
| `MCLamportMutex` *(724,274, 8 workers)* | **232.5 ms** | **47.9 MB** | 705.5 ms | 110.2 MB |
| `MCLamportMutex` *(724,274, 1 worker)* | 1,024.6 ms | **38.9 MB** | **948.7 ms** | 110.2 MB |
| `Barriers` *(29,279)* | 76.1 ms | **10.6 MB** | **58.8 ms** | 18.7 MB |
| `MCVoting` *(77)* | **12.4 ms** | **6.6 MB** | 20.1 ms | 10.6 MB |
| `MCBinarySearch` *(27,953)* | 69.4 ms | **19.2 MB** | **52.0 ms** | 29.5 MB |
| `GameOfLife` *(65,536)* | **3.3 ms** | **4.9 MB** | 367.0 ms | 56.1 MB |
| `MCDisruptor_MPMC` *(112,929)* | **104.0 ms** | **16.3 MB** | 159.8 ms | 41.1 MB |
| `PaxosCommit` *(1,321,761)* | **1,649.5 ms** | **117.1 MB** | 5,808.9 ms | 159.6 MB |
| `EWD998Small` *(1,520,618)* | **1,016.9 ms** | **92.1 MB** | 33,236.7 ms | 215.0 MB |

</details>

---

## Quickstart

### Install prebuilt binary

Prebuilt binaries (with SHA-256 checksums) ship on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest) for macOS, Linux, Windows, and WebAssembly:

```sh
# macOS & Linux
curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex
```

### Run it

```sh
# Check a spec across all CPU cores (uses Spec.cfg automatically)
tiger-tla -workers auto Spec.tla

# Cleaner traces: print only the variables that changed on each step
tiger-tla --diff-trace Spec.tla

# Machine-readable output for scripts and coding agents
tiger-tla -json Spec.tla

# Spill large runs to disk with a RAM cap and resumable checkpoints
tiger-tla -workers auto -store /tmp/tla-state -fpmem 64 -checkpoint 15 Spec.tla
tiger-tla -workers auto -recover /tmp/tla-state Spec.tla

# Prove safety or find bugs on specs with huge/unbounded integers
tiger-tla --symbolic Spec.tla

# Prove an inductive invariant explicitly (Init => Inv, Inv /\ Next => Inv') with CTI triage
tiger-tla --prove --triage-depth 8 Spec.tla

# Validate an NDJSON execution trace (file or stdin with -) with optional hidden-step bridging
tiger-tla --trace trace.ndjson --max-hidden-steps 2 Spec.tla

# Cache verified state spaces with BLAKE3 (Stage 1 exact hit + Stage 2 invariant re-check)
tiger-tla --cache Spec.tla

# Load helper modules from extra library folders (-DTLA-Library or TLA_LIBRARY env var)
tiger-tla -DTLA-Library=lib:common Spec.tla

# Automatically reduce symmetric model values for smaller state spaces
tiger-tla -workers auto --auto-symmetry Spec.tla

# Drop-in shim for existing Java TLC scripts
tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

### Build from source

Requires **Zig 0.16.0** (zero external dependencies):

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
./zig-out/bin/tiger-tla -workers auto Spec.tla
```

---

## Philosophy & Goals

`tiger-tla` is built around [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md) — safety, simplicity, and performance in that order:

- **Correct before fast:** A model checker that silently gives the wrong answer is worse than a slow one. We ship `ReleaseSafe` by default with assertions left **on**, keep zero external dependencies, avoid runtime recursion, bound every stack and buffer, and hammer the engine with differential fuzzing against Java TLC and ASan.
- **Optimize the hardware everyone actually has:** Most model checking runs on laptops, CI boxes, and agent sandboxes — not GPU clusters. Every bit of engineering goes into squeezing CPU, RAM, and disk cleanly.
- **No magic, readable code:** The whole checker — parser, PlusCal translator, evaluator, disk store, partial-order reduction, and symbolic solver — lives in plain Zig under [`src/`](src/). If you want to see how any part works, read the code directly.

---

## License

MIT — see [LICENSE](LICENSE).
