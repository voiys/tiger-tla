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

### Server: 8-vCPU Linux x86_64 — Same-Machine Benchmarks (`2026-12-04`, AMD EPYC, `-workers 8`)

Tested head-to-head on the exact same 8-vCPU host (16 GB RAM, Ubuntu Linux x86_64, median of 3 interleaved runs, strict `Java TLC v1.8.0` distinct-state & verdict parity, merged MIT `CommunityModules` + `TLAPS.tla` supplied fairly to every checker). Full 22-checker tables, 1-core runs, peak RSS, and raw JSON live in [`bench/BENCHMARKS_2026-12-04.md`](bench/BENCHMARKS_2026-12-04.md).

| Checker | Version | Fast Suite *(5 exhaustive, `8w` / `1w`)* | Fast RAM | `tlaplus/Examples` *(12 models, `8w`)* | Geomean vs TLC *(Examples)* | Examples RAM max |
|---|---|---:|---:|---:|---:|---:|
| **`tiger-tla`** | **`v0.4.0`** | **55.5 ms** / **88.5 ms** *(5/5 + `Store` `2.7 ms`)* | **15.5 MB** | `35,909.6 ms` *(`12/12`)* | `6.98×` | `1,194.7 MB` |
| [`tla-next`](https://github.com/erdos-ai/tla-next) | `v0.5.0` | `533.1 ms` / `1,653.4 ms` *(5/5; `Store` err)* | `149.2 MB` | **`18,337.4 ms`** *(`12/12`)* | **`11.04×`** | `1,003.9 MB` |
| [`manyan`](https://github.com/soasme/manyan) *(C11)* | `v0.21.0` | `1,122.0 ms` / `6,067.8 ms` *(5/5 + `Store` `2.1 ms`)* | `40.2 MB` | `26,864.8 ms` *(`12/12`)* | `8.08×` | **`637.3 MB`** |
| [`everystate`](https://github.com/mattzcarey/everystate) | `v0.4.6+3217e0c` | `1,319.8 ms` / `4,804.0 ms` *(5/5 + `Store` `9.6 ms`)* | `212.5 MB` | `28,151.5 ms` *(`12/12`)* | `5.32×` | `1,334.0 MB` |
| [`fasttlc`](https://github.com/danialhasan/fasttlc) | `v0.6.0` | `95.8 ms` / `112.5 ms` *(5/5 + `Store` `8.3 ms`)* | `41.6 MB` | `35,411.8 ms` *(`12/12`)* | `4.50×` | `1,875.8 MB` |
| [`taehoon-tlc-rs`](https://github.com/taehoon1lee/tla-rs) | `v0.0.2` | `7,742.9 ms` *(5/5 + `Store` `2.8 ms`)* | `53.3 MB` | `35,960.4 ms` *(`12/12`)* | `5.78×` | `1,283.0 MB` |
| [`tlx`](https://github.com/tlaplus-x/tlx) *(Cranelift JIT)* | `main` (`7332c87`) | `4/5` *(auto-sym `836` on `Commit`)* | `120.1 MB` | `11/12` *(`9,616.1 ms*`; auto-sym on `MCVoting`)* | `10.68×` | `699.5 MB` |
| [`warpspec`](https://github.com/praveenperera/warpspec) *(warm CPU)* | `v0.2.1` | `258.8 ms` / `341.1 ms` *(5/5; cold `11.6 s`)* | `32.0 MB` | `10/12` *(`7,653.5 ms*`; `MCbtree`/`Sailfish` >30s)* | `10.47×` | `477.8 MB` |
| [`tla-mc`](https://github.com/ddalton/tla-mc) *(`-compile` warm)* | `v0.4.1` | `4/5` *(`Pipeline36` unsupported; cold `91.8 s`)* | `169.8 MB` | `10/12` *(`34,316.2 ms*`; cold `129.2 s`)* | `5.97×` | `5,837.7 MB` |
| [`irontla`](https://github.com/miolini/irontla) *(LLVM IR)* | `main` (`249124c`) | `3,764.1 ms` *(5/5; `1w` `GameOfLife` >20s)* | `79.1 MB` | `9/12` *(false deadlock `rc=11` on `MCLamportMutex`)* | `6.22×` | `634.3 MB` |
| [`diodor`](https://github.com/enode/diodor) *(`--fingerprint`)* | `v0.1.0` | `843.5 ms` / `3,122.2 ms` *(5/5 + `Store` `4.6 ms`)* | `50.2 MB` | `7/12` *(`9,951.5 ms*`)* | `10.89×` | `451.1 MB` |
| [`kripke`](https://github.com/jrobhoward/kripke) | `0.9.2+b526e45` | `5,357.5 ms` *(5/5 + `Store` `6.0 ms`)* | `202.3 MB` | `11/12` *(`39,514.1 ms*`; `cf1s` >30s)* | `3.47×` | `1,651.0 MB` |
| [`bbcvc/tla-rs`](https://github.com/bbcvc/tla-rs) | `v0.3.0` | `9,481.2 ms` *(5/5 + `Store` `9.5 ms`)* | `4,320.8 MB` | `9/12` *(`42,378.5 ms*`)* | `1.63×` | `144.5 MB` |
| [Java `TLC`](https://github.com/tlaplus/tlaplus) | `v1.8.0` | `10,642.0 ms` / `19,566.8 ms` *(5/5 + `Store` `450 ms`)* | `1,164.0 MB` | `11/12` *(`82,670.9 ms*`; `cf1s` `60.9 s`)* | `1.00×` | `1,997.2 MB` |
| [`tlc-static`](https://github.com/yashikota/tlc-static) | `v2026.12.03` | `20,981.8 ms` *(5/5 + `Store` `122 ms`)* | `476.7 MB` | `7/12` *(`48,213.1 ms*`)* | `0.73×` | `758.8 MB` |
| [`spock`](https://github.com/leostera/spock) *(`.spock` ports, `--no-cache`)* | `v0.12.0` | — *(uses `.spock` language)* | — | `13/13` paired *(`42,371 ms` across 12 + `GameOfLife`)* | — | `1,194.5 MB` |

> **Notes for fairness:**
> - `tiger-tla` runs in default **`ReleaseSafe`** mode — all runtime safety assertions stay **on**.
> - Also tested on the same machine in [`bench/BENCHMARKS_2026-12-04.md`](bench/BENCHMARKS_2026-12-04.md): `tla-mc` interpreted (`10/12`), `tlaplusplus v1.2.34` (`4/12`), `tla-go` (`2/12`), `tlago` (`1/12`), `fabracht/tla-rs v0.24.11` (`0/12`), and `statehound v0.4.1` (CLI wrapper around `everystate`; rejected `-DTLA-Library`).
> - On `Store` (an early-stop invariant bug gate, `rc=12`), 1-worker Java TLC and almost all native checkers find the violation at `12` distinct states, whereas 8-worker Java TLC / `tlx` / `tla-mc` queue `13` states due to worker race; Fast Suite totals above sum the 5 deterministic exhaustive models (`Pipeline36`, `Commit`, `GameOfLife`, `Philosophers`, `Queue`) with `Store` listed separately.
> - `warpspec` and `spock` also support GPU acceleration (`CUDA` / `Metal`); these tables measure CPU-only (`--cpu` / default CPU without `--cache`).
> - `spock` does not run `.tla` files directly — it uses its own `.spock` language (Cranelift JIT); above it runs its official `specs/pairs.json` ports with exact matching state counts.
> - All `1,967` deduplicated permissive TLA+ specifications harvested from 17 open-source checkers & suites (strictly excluding GPL-3.0 / noncommercial repos) live in [`examples/`](examples/) with full attribution in [`examples/THIRD_PARTY_NOTICES.md`](examples/THIRD_PARTY_NOTICES.md).
> - On a `4.51M`-state `MCLamportMutex` disk-spill stress run (`-store -fpmem 16`), `tiger-tla` held peak RAM flat at **`35.8–42.9 MiB`** (`19–23×` lower than pure RAM) with `2.96×` 8-core speedup.

<details>
<summary>Per-model M4 Max &amp; 8-core Linux breakdown (`2026-12-04`)</summary>

**Apple M4 Max** — median wall time in ms (`-workers auto` / `-workers 1` where measured):

| Model | `tiger-tla v0.4.0` | `fasttlc v0.6.0` | `everystate v0.4.6` | `IronTLA edff453` | `warpspec v0.1.0` *(warm CPU)* | Java `TLC v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|
| `Pipeline36` | 10.3 / 10.4 | **9.0** / **9.6** | 45.9 / 42.7 | 46.0 / 236.9 | 24.2 | 1,035.1 / 888.9 |
| `Commit` | **9.9** / **21.5** | 12.7 / 34.4 | 149.8 / 1,246.7 | 188.5 / 1,268.8 | 55.7 | 1,023.6 / 4,256.4 |
| `GameOfLife` | **5.0** / **4.7** | 6.2 / 8.1 | 466.9 / 5,158.3 | 1,678.9 / 12,748.6 | 2,720.2 | 1,725.3 / 6,718.9 |
| `Philosophers` | **8.3** / **14.6** | 11.8 / 22.3 | 49.6 / 215.6 | 74.6 / 444.7 | 57.9 | 729.3 / 1,290.6 |
| `Queue` | **5.3** / **6.6** | 8.1 / 8.0 | 16.4 / 38.2 | 15.3 / 26.5 | 33.6 | 376.6 / 351.8 |
| **5-Model Total** | **38.8** / **57.7** | 47.8 / 82.4 | 728.6 / 6,701.5 | 2,003.3 / 14,725.5 | 2,891.6 | 4,889.9 / 13,506.5 |

**8-vCPU Linux (AMD EPYC) `tlaplus/Examples` (`12/12` full-pass checkers + highlights)** — median of 3 interleaved runs (ms):

| Model *(distinct states)* | `tiger-tla v0.4.0` | `tla-next v0.5.0` | `manyan v0.21.0` | `everystate` *(`3217e0c`)* | `fasttlc v0.6.0` | `taehoon-tlc-rs` | `warpspec v0.2.1` *(warm)* | `tlx` *(`7332c87`)* | Java `TLC v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` *(724,274)* | 435.1 | 968.4 | 1,197.0 | 1,493.6 | 1,622.5 | 1,649.8 | **411.8** | 691.9 | 7,986.6 |
| `Barriers` *(29,279)* | 189.4 | 306.1 | 288.7 | 548.0 | 424.7 | 341.8 | **165.8** | 319.0 | 2,234.8 |
| `MCVoting` *(6,752)* | 156.3 | **112.6** | 126.1 | 218.7 | 235.2 | 277.2 | 134.7 | *832* *(sym)* | 2,196.4 |
| `MCBinarySearch` *(27,953)* | **121.5** | 621.9 | 539.7 | 1,004.6 | 1,196.2 | 1,097.2 | 386.6 | 164.3 | 2,507.1 |
| `MCDisruptor_MPMC` *(112,929)* | 209.5 | **161.9** | 232.5 | 472.6 | 523.7 | 483.2 | 212.7 | 296.7 | 2,491.8 |
| `PaxosCommit` *(1,321,761)* | 2,995.5 | 3,577.2 | 5,672.8 | 8,096.1 | 9,354.7 | 7,521.3 | **397.3** | 1,456.5 | 25,520.1 |
| `EWD998Small` *(1,520,618)* | 1,697.3 | 1,326.2 | 2,229.2 | 4,597.2 | 4,198.4 | 1,214.6 | **557.2** | 1,841.3 | 15,359.9 |
| `MCbtree` *(374,727)* | 2,965.0 | **347.6** | 1,357.5 | 455.5 | 991.9 | 1,087.6 | >30 s | 1,002.9 | 7,249.9 |
| `FastPaxos` *(25,617)* | 4,899.5 | **462.7** | 619.6 | 1,676.1 | 2,051.8 | 1,287.6 | 1,407.9 | 678.8 | 6,287.2 |
| `SpanTree` *(1,236)* | 75.5 | 75.2 | **34.0** | 39.5 | 74.1 | 56.8 | 1,949.3 | 106.5 | 1,148.0 |
| `cf1s_folklore` *(2,057,174)* | 8,316.4 | 9,529.8 | 11,990.5 | 4,292.3 | 9,467.0 | 17,562.0 | **2,030.2** | 2,509.4 | >30 s *(60.9 s)* |
| `TLCSailfish1` *(109,604)* | 13,848.6 | 847.7 | 2,577.3 | 5,257.3 | 5,271.7 | 3,381.3 | >30 s | **548.9** | 9,689.1 |
| **12-Spec Total** | `35,909.6` | **`18,337.4`** | `26,864.8` | `28,151.5` | `35,411.8` | `35,960.4` | `10/12` | `11/12` | `11/12` |

**8-vCPU Linux — `tiger-tla v0.4.0` (`.tla`) vs [`spock v0.12.0`](https://github.com/leostera/spock) (`.spock` ports, CPU `--no-cache`)** on the exact same 8-vCPU host (median of 3 interleaved runs, `100%` exact state-count matches):

| Model *(distinct states)* | `tiger-tla v0.4.0` | `tiger-tla` RAM | `spock v0.12.0` | `spock` RAM |
|---|---:|---:|---:|---:|
| `MCLamportMutex` *(724,274)* | 435.1 ms | **48.4 MB** | **392.4 ms** | 110.4 MB |
| `Barriers` *(29,279)* | 189.4 ms | **10.3 MB** | **75.4 ms** | 18.8 MB |
| `MCVoting` *(6,752)* | 156.3 ms | **10.7 MB** | **55.4 ms** | 15.7 MB |
| `MCBinarySearch` *(27,953)* | 121.5 ms | **19.3 MB** | **76.7 ms** | 29.6 MB |
| `GameOfLife` *(65,536)* | **4.8 ms** | **4.6 MB** | 206.7 ms | 56.1 MB |
| `MCDisruptor_MPMC` *(112,929)* | 209.5 ms | **16.4 MB** | **116.6 ms** | 40.9 MB |
| `PaxosCommit` *(1,321,761)* | **2,995.5 ms** | **117.3 MB** | 3,553.7 ms | 159.8 MB |
| `EWD998Small` *(1,520,618)* | **1,697.3 ms** | **92.1 MB** | 17,311.2 ms | 215.1 MB |
| `MCbtree` *(374,727)* | **2,965.0 ms** | **59.2 MB** | 6,718.8 ms | 347.5 MB |
| `FastPaxos` *(25,617)* | 4,899.5 ms | **53.5 MB** | **4,078.4 ms** | 245.9 MB |
| `SpanTree` *(1,236)* | 75.5 ms | **8.8 MB** | **54.2 ms** | 16.4 MB |
| `cf1s_folklore` *(2,057,174)* | 8,316.4 ms | 1,194.7 MB | **3,877.5 ms** | **1,194.5 MB** |
| `TLCSailfish1` *(109,604)* | 13,848.6 ms | 138.5 MB | **5,854.4 ms** | **60.2 MB** |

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
