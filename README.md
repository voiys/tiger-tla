# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)

**Find the state that breaks everything. Fast.**

## TL;DR

`tiger-tla` is a standalone [TLA+](https://lamport.azurewebsites.net/tla/tla.html) model checker written in Zig. Drop it in where Java TLC runs to catch race conditions, deadlocks, and protocol bugs in milliseconds instead of waiting for a JVM to spin up.

- **One binary, zero setup:** No Java, no Rust compiler at runtime, no GPU required. Starts in `~4 ms`, works on macOS, Linux, Windows, and zero-import WebAssembly, and speaks TLC's flags and exit codes.
- **Built for laptops, CI runners, and coding agents:** Fast enough to check specs on every edit, with `-json` output and `--diff-trace` so counterexamples show only what changed instead of flooding your terminal or context window.
- **Scales beyond RAM:** Uses all your CPU cores, spills huge state spaces to disk with flat memory (`-store -fpmem`) and resumable checkpoints (`-recover`), and includes an opt-in symbolic prover (`--symbolic`) for specs with huge or unbounded numbers.
- **Honest TLC compatibility:** **99.1%** pass parity on the official Java TLC test suite (`568 / 573`, excluding `5` upstream Java TLC bugs; `563 / 573` raw), **100%** on `CommunityModules`, and **0** wrong answers across `tlaplus/Examples`.

---

## How It Compares

### Laptop: Apple M4 Max (5-model suite, `100%` exact TLC state counts)

| Checker | Version | Setup | Multi-Core (`auto`) | Single-Core (`1`) | Peak RAM | Disk Spill | Symbolic Mode |
|---|---|---|---:|---:|---:|:---:|:---:|
| **`tiger-tla`** | **`v0.2.0`** | **Single Zig binary (`ReleaseSafe`)** | **46.7 ms** | **61.2 ms** | **17.0 MB** | **Yes** *(parallel + checkpoints)* | **Yes** *(`--symbolic`)* |
| [`fasttlc`](https://github.com/danialhasan/fasttlc) | `v0.6.0` | Single Rust binary | 47.8 ms | 82.4 ms | 18.9 MB | SQLite | No |
| [`everystate`](https://github.com/mattzcarey/everystate) | `v0.4.6` | Rust binary / npm / WASM | 728.6 ms | 6,701.5 ms | 274.8 MB | SQLite | No |
| [`IronTLA`](https://github.com/miolini/irontla) | `edff453` | Pure LLVM IR binary | 2,003.3 ms | 14,725.5 ms | 72.8 MB | No | No |
| [`warpspec`](https://github.com/praveenperera/warpspec) | `v0.1.0` | Generates Rust + `cargo` (CPU / GPU) | 2,891.6 ms *(warm)* / 17.1 s *(cold)* | — | 1,015.5 MB | No | No |
| [Java `TLC`](https://github.com/tlaplus/tlaplus) | `v1.8.0` | JVM (`tla2tools.jar`) | 4,889.9 ms | 13,506.5 ms | 3,251.1 MB | Yes | No |

### Server: 8-vCPU Linux x86_64 — All 11 Checkers (AMD EPYC, `-workers auto`)

Tested head-to-head on two suites: **Fast Suite** (`5` models + `Store` bug gate) and **Real-World `tlaplus/Examples`** (`MCLamportMutex`, `Barriers`, `MCVoting`, `MCBinarySearch`):

| Checker | Version | Fast Suite (`6/6`) | Fast RAM | `tlaplus/Examples` (`4/4`) | Examples RAM |
|---|---|---:|---:|---:|---:|
| **`tiger-tla`** | **`v0.2.0`** | **112.0 ms** *(6/6)* | **16.4 MB** | **5.26 s** *(4/4)* | **175.8 MB** |
| [`fasttlc`](https://github.com/danialhasan/fasttlc) | `v0.6.0` | **109.1 ms** *(6/6)* | 39.6 MB | 8.06 s *(4/4)* | 1,007.9 MB |
| [`everystate`](https://github.com/mattzcarey/everystate) | `v0.4.6` | 2,643.4 ms *(6/6)* | 219.2 MB | 8.01 s *(4/4)* | 1,000.9 MB |
| [`tla-mc`](https://github.com/ddalton/tla-mc) *(`-compile` warm)* | `v0.4.1` | 5/6 *(failed `Pipeline36`)* | 462.7 MB | 7.58 s *(4/4)* | 5,829.2 MB |
| [`warpspec`](https://github.com/praveenperera/warpspec) *(warm CPU)* | `v0.1.0` | 10,279.4 ms *(6/6)* | 679.8 MB | 16.98 s *(4/4)* | 965.6 MB |
| [`diodor`](https://github.com/enode/diodor) *(`--fingerprint`)* | `v0.1.0` | 1,230.3 ms *(6/6)* | 49.6 MB | 1/4 *(`MCLamportMutex` 863 ms)* | 84.0 MB |
| [`manyan`](https://github.com/soasme/manyan) *(C11)* | `v0.20.5` | 1,503.0 ms *(6/6)* | 39.9 MB | 1/4 *(`MCLamportMutex` 3.21 s)* | 103.6 MB |
| [`tlx`](https://github.com/tlaplus-x/tlx) *(Cranelift JIT)* | `v0.2.0` | 5/6 *(auto-symmetry on `Commit`)* | 120.9 MB | 1/4 *(`MCLamportMutex` 2.30 s)* | 210.1 MB |
| [Java `TLC`](https://github.com/tlaplus/tlaplus) | `v1.8.0` | 19,473.5 ms *(6/6)* | 1,441.4 MB | 1/4 *(`MCLamportMutex` 17.81 s)* | 1,561.4 MB |
| [`IronTLA`](https://github.com/miolini/irontla) | `edff453` | 1/6 *(timeout on 5)* | — | 0/4 *(timeout / missing modules)* | — |
| [`tla-rs`](https://github.com/fabracht/tla-rs) | `v0.24.11` | 1/6 | — | 0/4 | — |

> **Notes for fairness:**
> - `tiger-tla` runs in default **`ReleaseSafe`** mode — all `6,961` runtime safety assertions stay **on**.
> - `warpspec` is built to compile massive specs onto an NVIDIA GPU (`CUDA/PTX`), where it scales to billions of states; these tables measure CPU-only (`--cpu`).
> - On `tlaplus/Examples`, `diodor`, `tlx`, `manyan`, and bare Java `TLC` failed 3 of 4 specs out of the box because they don't bundle `CommunityModules`/`TLAPS` — though on `MCLamportMutex` (`724K` states), `diodor` (`863 ms` / `84 MB`) and `tlx` (`2.30 s`) are notably fast.
> - On a `4.51M`-state `MCLamportMutex` disk-spill stress run (`-store -fpmem 16`), `tiger-tla` held peak RAM flat at **`35.8–42.9 MiB`** (`19–23×` lower than pure RAM) with `2.96×` 8-core speedup.

<details>
<summary>Per-model M4 Max &amp; 8-core Linux breakdown</summary>

**Apple M4 Max** — median wall time in ms (`-workers auto` / `-workers 1` where measured):

| Model | `tiger-tla v0.2.0` | `fasttlc v0.6.0` | `everystate v0.4.6` | `IronTLA edff453` | `warpspec v0.1.0` *(warm CPU)* | Java `TLC v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|
| `Pipeline36` | 11.7 / 11.4 | **9.0** / **9.6** | 45.9 / 42.7 | 46.0 / 236.9 | 24.2 | 1,035.1 / 888.9 |
| `Commit` | 13.7 / **21.4** | **12.7** / 34.4 | 149.8 / 1,246.7 | 188.5 / 1,268.8 | 55.7 | 1,023.6 / 4,256.4 |
| `GameOfLife` | **5.9** / **5.8** | 6.2 / 8.1 | 466.9 / 5,158.3 | 1,678.9 / 12,748.6 | 2,720.2 | 1,725.3 / 6,718.9 |
| `Philosophers` | **9.5** / **15.6** | 11.8 / 22.3 | 49.6 / 215.6 | 74.6 / 444.7 | 57.9 | 729.3 / 1,290.6 |
| `Queue` | **5.9** / **7.0** | 8.1 / 8.0 | 16.4 / 38.2 | 15.3 / 26.5 | 33.6 | 376.6 / 351.8 |
| **5-Model Total** | **46.7** / **61.2** | 47.8 / 82.4 | 728.6 / 6,701.5 | 2,003.3 / 14,725.5 | 2,891.6 | 4,889.9 / 13,506.5 |

**8-vCPU Linux (AMD EPYC) `tlaplus/Examples`** — median of 3 warm runs (ms):

| Model *(distinct states)* | `tiger-tla v0.2.0` | `tla-mc -compile` | `everystate v0.4.6` | `fasttlc v0.6.0` | `warpspec v0.1.0` | `diodor v0.1.0` | `tlx v0.2.0` | `manyan v0.20.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` *(724,274)* | 3,999 | 2,881 | 4,588 | 4,805 | 1,741 | **863** | 2,300 | 3,210 |
| `Barriers` *(29,279)* | 741 | 499 | 1,630 | 1,318 | **178** | — | — | — |
| `MCVoting` *(77)* | **23** | 27 | 33 | 41 | 48 | — | — | — |
| `MCBinarySearch` *(27,953)* | **498** | 4,178 | 1,758 | 1,894 | 15,008 | — | — | — |
| **4-Spec Total** | **5,261** | 7,585 | 8,009 | 8,057 | 16,975 | — | — | — |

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
