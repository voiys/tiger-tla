# tiger-tla

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MITNC-1.1](https://img.shields.io/badge/license-MITNC--1.1-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://tiger-tla.dev/playground)

The fastest drop-in [TLA+](https://lamport.azurewebsites.net/tla/tla.html) and PlusCal model checker — one binary, no Java. Keeps TLC's flags, exit codes, and state counts so it slots straight into your scripts, CI, and editor.

[Website & interactive course](https://tiger-tla.dev/) · [Try in the browser](https://tiger-tla.dev/playground) · [Docs](https://tiger-tla.dev/docs) · [Benchmarks](https://tiger-tla.dev/docs/explanation/benchmarks) · [TLA⁺ Arena](https://tlaplus-arena.julin.ai/checkers/ttla/index.html) · [FuzzTLA](https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml)

![Java TLC and tiger-tla checking the same spec in a terminal](assets/java-vs-tiger-tla.gif)

*Java TLC followed by `ttla` checking `MCLamportMutex` on the exact same state space. Recording script: [`assets/java-vs-tiger-tla.tape`](assets/java-vs-tiger-tla.tape).*

## Why `ttla`

- **Instant feedback, no JVM.** One native binary for macOS, Linux, and Windows, plus a browser playground. Starts immediately and finishes in a fraction of Java TLC's time and memory.
- **Drop-in TLC compatibility.** Runs your existing `.tla` and `.cfg` files, PlusCal algorithms, standard and community modules, temporal/liveness properties, and symmetry sets — and even accepts `java -cp tla2tools.jar tlc2.TLC ...` commands unchanged.
- **Counterexamples you can actually read.** Pass `--diff-trace` to show only what changed at each step, or export traces to JSON, Mermaid, SVG, or ITF.
- **Scales with your spec.** Reuse previous search work when editing invariants (`--cache`), spill huge state spaces to disk with resumable checkpoints, accelerate safety checks on Apple Silicon GPUs (`--gpu`), or prove invariants symbolically (`--prove`).
- **Built for editors and coding agents.** Ships with an LSP server (`ttla lsp`), time-travel debugger (`ttla debug`), static typechecker (`ttla typecheck`), MCP server (`ttla mcp`), mutation testing (`ttla mutate`), and production trace validation (`--trace`).

## Install

Prebuilt binaries are published on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest).

```sh
# macOS & Linux
curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex
```

```sh
# Homebrew
brew install voiys/tap/tiger-tla

# npx
npx tiger-tla -workers auto Spec.tla

# Nix
nix run github:voiys/tiger-tla -- -workers auto Spec.tla

# JS / TS WebAssembly SDK
npm i @tiger-tla/core

# Coding agent skill (Claude Code, Cursor, Codex, OpenCode, etc.)
npx skills add voiys/tiger-tla
```

The command is `ttla` (installers also link `tiger-tla` as an alias).

## Quickstart

```sh
# Check a spec across all cores (reads Spec.cfg automatically)
ttla -workers auto Spec.tla

# Show only the variables that changed at each counterexample step
ttla --diff-trace Spec.tla

# Reuse previous search work when iterating on invariants
ttla --cache Spec.tla

# Validate a real service log against your spec
ttla --trace trace.ndjson Spec.tla

# Prove an invariant symbolically, or run safety checks on Apple Silicon GPU
ttla --prove Spec.tla
ttla --gpu Spec.tla

# Drop straight into an existing Java TLC command
ttla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

### Diff-only counterexamples

With `--diff-trace`, every step after the initial state prints only what changed:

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
- uses: voiys/tiger-tla@v0.17.0
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

## Benchmarks & correctness

- **Benchmarks:** see the independent [TLA⁺ Arena](https://tlaplus-arena.julin.ai/checkers/ttla/index.html), the [benchmarks guide](https://tiger-tla.dev/docs/explanation/benchmarks), and [BENCHMARKS.md](BENCHMARKS.md) — or profile your own spec locally with `ttla --perf-report`.
- **Correctness:** tested continuously against Java TLC on `tlaplus/Examples` and in the TLA+ Foundation's [FuzzTLA](https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml) differential suite, with runtime safety checks left on in release binaries.

## Embed as a library

Use `libtiger_tla` directly inside Zig, C, C++, Rust, Go, or JavaScript/TypeScript (`@tiger-tla/core`) to validate execution traces and deterministic simulations in-process without spawning a subprocess.

See [docs/EMBEDDING.md](docs/EMBEDDING.md) for build targets, language recipes, and API docs.

## Build from source

Requires Zig 0.17.1:

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=safe
./zig-out/bin/ttla -workers auto Spec.tla
```

## Contributing & License

Issues, minimal reproducers, and TLC mismatch reports are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). External pull requests are not accepted.

MIT + No Capture License (MITNC-1.1). See [LICENSE](LICENSE).
