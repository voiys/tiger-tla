# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.webp)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://tiger-tla.dev/playground)

`tiger-tla` is a [TLA+](https://lamport.azurewebsites.net/tla/tla.html) and PlusCal model checker that runs your existing `.tla` and `.cfg` files without Java. It accepts TLC's command-line flags and exit codes, so it can replace `tla2tools.jar` in scripts, CI and editors.

[Website & interactive course](https://tiger-tla.dev/) · [Try it in the browser](https://tiger-tla.dev/playground) · [Docs](https://tiger-tla.dev/docs)

- Checks the 12 `tlaplus/Examples` models on CPU in **4.23 s** (`227 MB` peak RAM) — fastest instant-start time and lowest RAM of all 12 tested checkers (`tlx` 7.36 s / 671 MB, `tla-next` 19.74 s / 988 MB, Java TLC 77.8 s for 11/12 with 1 timeout and 1.86 GB). Quick suite (5 models): **70.3 ms** (#1 overall).
- Supports PlusCal, 52 built-in modules (standard, CommunityModules, `Apalache`, `Option`, `Variants`, `TLAPS`), liveness and temporal properties, symmetry, and TLC v1.8 parity (`-dumpTrace cbor`, named `THEOREM` properties, `TLCSet("exit", TRUE)`).
- Ships as a single binary for macOS, Linux and Windows with built-in x86_64 and ARM64 native JITs, opt-in Apple Silicon Metal 3.1 GPU BFS (`--gpu`, plus `--dump-gpu-kernel msl|cuda`), and a zero-import WebAssembly build.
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
- uses: voiys/tiger-tla@v0.10.0
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

## Benchmarks

Benchmarks are strictly partitioned into **separate buckets** (Immediate CPU, Warm/AOT-Compiled CPU, GPU by hardware, Symbolic/Reductions, and Non-TLA+ Frontends) so apples are only compared against apples.

**Correctness Qualification Gate:** Except for Java TLC v1.8.0 (the reference oracle), checkers must pass 100% distinct-state & verdict parity on every model in a bucket (plus the `Store` safety bug gate in Bucket 1A) to enter the ranked table. Checkers that fail are excluded from rankings and denoted below.

### Bucket 1 · Immediate CPU (8-vCPU AMD EPYC Linux VM, 8 Workers, Cold Start)

Same-machine median of 3 interleaved runs on unmodified `.tla` + `.cfg` with zero prior cache.

| Rank | Checker | Bucket 1B: `tlaplus/Examples` *(12/12 exact)* | Geomean vs TLC | Peak RAM | Bucket 1A: Quick *(5/5 + `Store` gate)* |
|---:|---|---:|---:|---:|---:|
| **1** | **`tiger-tla v0.10.0`** | **4.23 s** | **24.3×** | **227 MB** | **70.3 ms** *(17.1 MB)* |
| 2 | [`tlx`](https://github.com/tlaplus-x/tlx) | 7.36 s | 13.7× | 671 MB | *Disqualified (`Philosophers` count mismatch)* |
| 3 | [`tla-next v0.5.0`](https://github.com/erdos-ai/tla-next) | 19.74 s | 10.2× | 988 MB | *Disqualified (failed `Store` bug gate)* |
| 4 | [`manyan v0.22.0`](https://github.com/soasme/manyan) | 30.09 s | 6.6× | 632 MB | 1,431.5 ms *(40.4 MB)* |
| 5 | [`everystate`](https://github.com/mattzcarey/everystate) | 30.88 s | 4.6× | 1,350 MB | 1,324.6 ms *(201 MB)* |
| 6 | [`fasttlc v0.6.1`](https://github.com/danialhasan/fasttlc) | 35.35 s | 4.2× | 1,881 MB | 93.6 ms *(35.4 MB)* |
| 7 | `taehoon-tlc-rs` | 42.04 s | 5.0× | 1,283 MB | 8,643.2 ms *(53.4 MB)* |
| *oracle* | [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 77.8 s *(11/12, 1 timeout)* | 1.0× | 1.86 GB | 10,206 ms *(1.17 GB)* |

- **Did Not Qualify — Bucket 1B:** `warpspec-cold` (11/12: `MCBinarySearch` timeout), `tla-mc` (10/12: 2 errors), `diodor` (7/12: 5 errors).
- **Bucket 2A (Warm / AOT-Compiled CPU, separate):** `warpspec-warm` runs Examples in `4.12 s` warm (`374 MB`, after `35.9 s*` / 11/12 cold compile) and Quick in `216.0 ms` warm (`3.04 s` cold).
- **Bucket 5 (Non-TLA+ Frontends, separate):** `spock` passed `4/13` paired `.spock` translations. Full logs in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and [`bench/runs/`](bench/runs/).

### Bucket 3A · GPU Explicit-State BFS (Apple M4 Max · Metal 3.1, Separate from CPU)

Opt-in `--gpu` runs bit-packed safety BFS directly on Apple Silicon unified memory (automatic fallback to CPU for liveness or unsupported specs), verified 100% exact against CPU BFS (tracked in [`bench/GPU_PROGRESSION.md`](bench/GPU_PROGRESSION.md)):

| Model | Distinct States | Metal Wall Time | Throughput | Parity |
|---|---:|---:|---:|---|
| `Commit (8P)` | 1,686,433 | 50.5 ms | 33.4M states/s | exact |
| `Commit (9P)` | 10,097,891 | 238.3 ms | 42.4M states/s | exact |
| `Commit (10P)` | 60,526,249 | 3,917.7 ms | 15.5M states/s | exact |
| `Philosophers N=7` | 14,267,241 | 335.6 ms | 42.5M states/s | exact |
| `PaxosCommit (2RM)` | 1,321,761 | 202.0 ms | 6.5M states/s | exact |
| `Grid4D (64^4)` | 16,777,216 | 360.3 ms | 46.6M states/s | exact |

## Correctness

`tiger-tla` is verified with 900 unit/integration/fuzzer/WASM tests, the TLA+ Foundation validation suites (`ValidationTestSuite`, `ValueSemantics`, `ModuleSemantics`), Java TLC's own test suite and CommunityModules, and 5 FuzzTLA differential campaigns (0 wrong verdicts across 2,650+ specs). Release builds keep runtime assertions on.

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
