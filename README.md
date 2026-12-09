# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.webp)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://tiger-tla.dev/playground)

`tiger-tla` is a [TLA+](https://lamport.azurewebsites.net/tla/tla.html) and PlusCal model checker that runs your existing `.tla` and `.cfg` files without Java. It accepts TLC's command-line flags and exit codes, so it can replace `tla2tools.jar` in scripts, CI and editors.

[Website & interactive course](https://tiger-tla.dev/) · [Try it in the browser](https://tiger-tla.dev/playground) · [Docs](https://tiger-tla.dev/docs)

- Checks the 12 `tlaplus/Examples` models in our benchmark in 4.49 s (227 MB peak RAM). The next-fastest instant-start checker (`tlx`) takes 7.39 s (669 MB), `tla-next` takes 17.35 s, and Java TLC needs 83 s for 11 of them and times out on the 12th. It also has the lowest peak memory of the group.
- Supports PlusCal, the standard and community modules, liveness and other temporal properties, and symmetry.
- Ships as a single binary for macOS, Linux and Windows with built-in x86_64 and ARM64 native JITs, plus a zero-import WebAssembly build.
- Uses every core, can spill the state space to disk under a memory cap, and can resume from checkpoints.
- Prints diff-only counterexample traces (`--diff-trace`) and JSON output (`-json`), caches results across edits, validates execution traces, and has a symbolic mode for unbounded specs.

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

# Start the built-in LSP 3.17 server over stdio (see docs/LSP.md for VS Code, Neovim, Helix, Zed)
ttla lsp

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
- uses: voiys/tiger-tla@v0.9.0
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

## Benchmarks

All checkers ran on the same 8-vCPU AMD EPYC Linux VM with identical configs, median of 3 runs, 8 workers. Every result matched Java TLC's distinct-state count and verdict.

| Checker | Quick Suite *(5 models)* | `tlaplus/Examples` *(12 models)* | Geomean vs Java TLC | Peak Memory *(Quick / Examples)* |
|---|---:|---:|---:|---:|
| **`tiger-tla`** | **85.7 ms** | **4.49 s** | **27.3×** | **16.1 MB / 227 MB** |
| [`tlx`](https://github.com/tlaplus-x/tlx) | 400.2 ms *(4/5)* | 7.39 s | 15.7× | 116 MB / 669 MB |
| [`tla-next v0.5.0`](https://github.com/erdos-ai/tla-next) | 450.2 ms | 17.35 s | 12.2× | 149 MB / 982 MB |
| [`manyan v0.22.0`](https://github.com/soasme/manyan) | 983.7 ms | 24.23 s | 9.2× | 40.4 MB / 636 MB |
| [`everystate`](https://github.com/mattzcarey/everystate) | 853.0 ms | 26.52 s | 6.0× | 216 MB / 1,364 MB |
| [`fasttlc v0.6.1`](https://github.com/danialhasan/fasttlc) | 61.5 ms | 29.35 s | 5.5× | 35.7 MB / 1,893 MB |
| [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 10,642 ms | 82.7 s *(11/12, 1 timeout)* | 1.0× | 1.16 GB / 2.00 GB |

Java TLC was timed in an earlier run on the same VM type; AOT-cached `warpspec` (`4.15 s` warm / `61.9 s` cold compile, `349 MB` / `1,379 MB` RAM) and all 11 tested checkers are in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and [`bench/runs/`](bench/runs/).

## Correctness

`tiger-tla` is tested against the TLA+ Foundation validation suites, Java TLC's own test suite and CommunityModules, and fuzzed differentially against Java TLC. Release builds keep runtime assertions on.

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
