# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.webp)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://tiger-tla.dev/playground)

`tiger-tla` is a [TLA+](https://lamport.azurewebsites.net/tla/tla.html) and PlusCal model checker that runs your existing `.tla` and `.cfg` files without Java. It accepts TLC's command-line flags and exit codes, so it can replace `tla2tools.jar` in scripts, CI and editors.

[Website & interactive course](https://tiger-tla.dev/) · [Try it in the browser](https://tiger-tla.dev/playground) · [Docs](https://tiger-tla.dev/docs)

- Checks the 12 `tlaplus/Examples` models on CPU in **3.46 s** (`227 MB` peak RAM) — #1 instant-start time and lowest RAM of all 12 tested checkers (`tlx` 6.00 s / 650 MB, `manyan` 20.66 s / 636 MB, Java TLC 72.3 s for 11/12 with 1 timeout and 2.47 GB). Quick suite (5 models + 3 bug gates): **51.2 ms** (#1 overall).
- Supports PlusCal, 52 built-in modules (standard, CommunityModules, `Apalache`, `Option`, `Variants`, `TLAPS`), liveness and temporal properties, symmetry, and TLC v1.8 parity (`-dumpTrace cbor`, named `THEOREM` properties, `TLCSet("exit", TRUE)`).
- Ships as a single binary for macOS, Linux and Windows with built-in x86_64 and ARM64 native JITs, opt-in freestanding C99 AOT (`--aot`), opt-in Apple Silicon Metal 3.1 GPU BFS (`--gpu` up to **240.8M states/s** cold / **256.5M states/s** warm, plus `--dump-gpu-kernel msl|cuda`), and a zero-import WebAssembly build.
- Built-in agent & developer tooling: `ttla mcp` (MCP stdio server), `ttla debug` (time-travel DAP debugger with `stepBack`), `ttla lsp` (LSP 3.17), `ttla typecheck` (Snowcat TS 1.2 + ADR-015 ITF / Quint interop), `ttla mutate` / `--vacuity` / `--observation` / `ttla suite`, `ttla explain` / `ttla fix` / `--unicode`, and `--export-btor2` / `--symbolic=ic3` / `--portfolio`.
- Prints diff-only counterexamples (`--diff-trace`), Mermaid/SVG/ITF/CBOR trace exports, JSON output (`-json`), caches results across edits (`--cache`), spills large state spaces to disk with atomic checkpoints, validates execution traces (NDJSON & ITF), and has a symbolic k-induction / IC3 mode.

![Java TLC and tiger-tla checking the same spec in a terminal](assets/java-vs-tiger-tla.gif)

Java TLC (nightly 2026.11.28) and tiger-tla 0.9.0 (`ttla`) checking `MCLamportMutex` from `tlaplus/Examples` on an Apple M4 Max. Both find 724,274 distinct states. In this run TLC takes 3.2 s and `ttla` 0.11 s. The benchmark table below has the controlled numbers. The recording script is [`assets/java-vs-tiger-tla.tape`](assets/java-vs-tiger-tla.tape).

## Quickstart

### Install

Binaries and SHA-256 checksums for each release are on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest).

```sh
# macOS & Linux
curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex
```

```sh
# Nix (macOS & Linux)
nix run github:voiys/tiger-tla -- -workers auto Spec.tla

# mise
mise use github:voiys/tiger-tla
```

The CLI binary is `ttla` (installers also link `tiger-tla` as a compatibility alias).

### Run

```sh
# Check a spec on all cores (reads Spec.cfg if present)
ttla -workers auto Spec.tla

# Print only what changed at each step of a counterexample
ttla --diff-trace Spec.tla

# JSON output
ttla -json Spec.tla

# Reuse earlier results when only invariants changed
ttla --cache Spec.tla

# Keep the state space on disk under a memory cap, checkpoint every 15 minutes, resume later
ttla -workers auto -store /tmp/tla-state -fpmem 64 -checkpoint 15 Spec.tla
ttla -workers auto -recover /tmp/tla-state Spec.tla

# Validate an execution trace against a spec
ttla --trace trace.ndjson Spec.tla

# Symbolic checking and inductive invariant proofs
ttla --symbolic Spec.tla
ttla --prove Spec.tla

# Start the built-in LSP 3.17 server, MCP server, or time-travel DAP debugger
ttla lsp
ttla mcp
ttla debug --stdio Spec.tla

# Spec quality gates, static typechecking, BTOR2 export, portfolio hunting, or Metal GPU
ttla mutate Spec.tla
ttla --vacuity --observation ReachedCommit Spec.tla
ttla typecheck Spec.tla
ttla --dump-mermaid trace.mmd --dump-svg trace.svg --dump-itf trace.itf.json Spec.tla
ttla --export-btor2 model.btor2 Spec.tla
ttla --portfolio -workers auto Spec.tla
ttla --gpu Spec.tla

# Accepts the Java TLC invocation unchanged
ttla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

### Counterexamples with `--diff-trace`

After the initial state, each step lists only the variables that changed:

```text
Error: Invariant NoLostUpdate is violated.
State 1: <Initial predicate>
/\ counter = 0
/\ pc = [w1 |-> "read", w2 |-> "read"]
/\ local = [w1 |-> 0, w2 |-> 0]

State 2: <Read("w1") line 12 of module LostUpdate>
pc = [w1 |-> "write", w2 |-> "read"]

State 3: <Read("w2") line 12 of module LostUpdate>
pc = [w1 |-> "write", w2 |-> "write"]

State 4: <Write("w1") line 18 of module LostUpdate>
/\ counter = 1
/\ pc = [w1 |-> "done", w2 |-> "write"]

State 5: <Write("w2") line 18 of module LostUpdate>
pc = [w1 |-> "done", w2 |-> "done"]
```

### GitHub Actions

```yaml
- uses: voiys/tiger-tla@v0.10.1
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

## Benchmarks

Benchmarks are strictly partitioned into **separate buckets** (Immediate CPU, Warm/AOT-Compiled CPU, GPU by hardware, Symbolic/Reductions, and Non-TLA+ Frontends) so apples are only compared against apples.

**Correctness Qualification Gate:** Except for Java TLC v1.8.0 (the reference oracle), checkers must pass 100% distinct-state & verdict parity on every model in a bucket **and** all 3 bug gates (`Store` safety `rc=12`, `DeadlockGate` `rc=11`, `LivenessGate` `rc=13`) to enter the ranked table. Checkers that fail are excluded from rankings and denoted below.

### Bucket 1 · Immediate CPU (8-vCPU AMD EPYC Linux VM, 8 Workers, Cold Start)

Same-machine median of 3 interleaved runs on unmodified `.tla` + `.cfg` with zero prior cache.

| Rank | Checker | Bucket 1B: `tlaplus/Examples` *(12/12 exact)* | Geomean vs TLC | Peak RAM | Bucket 1A: Quick *(5/5 + 3 bug gates)* |
|---:|---|---:|---:|---:|---:|
| **1** | **`tiger-tla v0.10.1`** | **3.46 s** | **27.5×** | **227 MB** | **51.2 ms** *(17.2 MB)* |
| 2 | [`tlx`](https://github.com/tlaplus-x/tlx) | 6.00 s | 14.3× | 650 MB | *Disqualified (`Philosophers` count mismatch)* |
| 3 | [`manyan v0.22.0`](https://github.com/soasme/manyan) | 20.66 s | 8.4× | 636 MB | 1,039.8 ms *(40.4 MB)* |
| 4 | [`everystate`](https://github.com/mattzcarey/everystate) | 23.61 s | 5.6× | 1,345 MB | 931.7 ms *(216 MB)* |
| 5 | [`fasttlc v0.6.1`](https://github.com/danialhasan/fasttlc) | 26.99 s | 5.1× | 1,882 MB | 63.4 ms *(35.6 MB)* |
| 6 | `taehoon-tlc-rs` | 32.88 s | 5.4× | 1,283 MB | 6,135.5 ms *(53.4 MB)* |
| 7 | [`warpspec`](https://github.com/warpspec/warpspec) *(cold)* | 57.94 s | 4.0× | 1,379 MB | 2,600.4 ms *(180 MB)* |
| *oracle* | [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 72.3 s *(11/12, 1 timeout)* | 1.0× | 2.47 GB | 8,461.8 ms *(1.26 GB)* |

- **Did Not Qualify — Bucket 1B:** `tla-next` (12/12 Examples, but failed `Store` bug gate: `rc=1`, expected `12`), `tla-mc` (10/12 + failed `DeadlockGate` and `LivenessGate`), `diodor` (7/12: 5 errors).
- **Bucket 2A (Warm / AOT-Compiled CPU, separate):** `warpspec-warm` runs Examples in `2.83 s` warm (`328 MB`, after `57.94 s` cold) and Quick in `149.6 ms` warm (`2.60 s` cold). `tiger-tla --aot` passes 12/12 + 3/3 gates (after cache-line padding & barrier tuning on 8 vCPU: `PaxosCommit` **`297.3 ms`** vs `789.7 ms` default = **2.7× faster**, `MCLamportMutex` **`229.4 ms`** vs `329.0 ms` = **1.4× faster**, `Commit` **`33.5 ms`**).
- **Bucket 4 & 2B (Symbolic, Reductions & `--cache`, separate):** 36/36 parity on 8-vCPU Boat ([`bench/SYMBOLIC_PROGRESSION.md`](bench/SYMBOLIC_PROGRESSION.md)) — `SymSafe` `566.9 ms` → **`4.2 ms`** (`--prove`), `PorDeadlock` `577.8 ms` → **`5.7 ms`** (`--por`, 4,027× state reduction), `Commit (7P)` `80.1 ms` → **`9.3 ms`** (`--auto-symmetry`, 338× state reduction), `CacheEdit` `130.7 ms` → **`5.3 ms`** warm / **`30.5 ms`** Stage 2 invariant-only edit.
- **Bucket 5 (Non-TLA+ Frontends, separate):** `spock` passed `4/13` paired `.spock` translations. Full logs in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and [`bench/runs/`](bench/runs/).

### Bucket 3A · GPU Explicit-State BFS (Apple M4 Max · Metal 3.1, Separate from CPU)

Opt-in `--gpu` runs bit-packed safety BFS directly on Apple Silicon unified memory (dense 1-bit bitmap for <= 26-bit spaces, GPU parallel `rehash_table`, chunked 2-pass wide commit, `MTLBinaryArchive` shader cache, automatic CPU fallback for liveness/unsupported specs), verified 10/10 exact against CPU BFS ([`bench/GPU_PROGRESSION.md`](bench/GPU_PROGRESSION.md)):

| Model | Distinct States | Cold Wall | Warm Wall | Cold Throughput | Parity |
|---|---:|---:|---:|---:|---|
| `Grid4D (64^4)` | 16,777,216 | **69.7 ms** | **65.4 ms** | **240.8M states/s** | exact |
| `Philosophers N=7` | 14,267,241 | **150.4 ms** | **149.1 ms** | **94.8M states/s** | exact |
| `Commit (10P)` | 60,526,249 | **725.4 ms** | **730.0 ms** | **83.4M states/s** | exact |
| `Commit (9P)` | 10,097,891 | **126.7 ms** | **123.3 ms** | **79.7M states/s** | exact |
| `Commit (8P)` | 1,686,433 | **49.6 ms** | **49.1 ms** | 34.0M states/s | exact |
| `PaxosCommit (2RM)` | 1,321,761 | **103.9 ms** | **99.5 ms** | 12.7M states/s | exact |
| `MCLamportMutex` | 724,274 | **168.9 ms** | **168.6 ms** | 4.3M states/s | exact |

## Correctness

`tiger-tla` is verified with 950+ unit/integration/fuzzer/WASM tests, the TLA+ Foundation validation suites (`ValidationTestSuite`, `ValueSemantics`, `ModuleSemantics`), Java TLC's own test suite and CommunityModules, and FuzzTLA differential campaigns (0 wrong verdicts across 3,150+ specs). Release builds keep runtime assertions on.

## Build from Source

Needs Zig 0.16.0 and nothing else:

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
./zig-out/bin/ttla -workers auto Spec.tla
```

## License

MIT, see [LICENSE](LICENSE).
