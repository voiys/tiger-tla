# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.webp)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://tiger-tla.dev/playground)

Run your existing [TLA+](https://lamport.azurewebsites.net/tla/tla.html) and PlusCal specs without Java. `ttla` is a fast, single-binary drop-in for `tla2tools.jar` that keeps TLC's flags, exit codes, and state counts, so it fits directly into your scripts, CI, and editor.

[Website & interactive course](https://tiger-tla.dev/) · [Try in the browser](https://tiger-tla.dev/playground) · [Docs](https://tiger-tla.dev/docs) · [Benchmarks](BENCHMARKS.md) · [TLA+ Foundation FuzzTLA](https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml)

![Java TLC and tiger-tla checking the same spec in a terminal](assets/java-vs-tiger-tla.gif)

*Java TLC on the left, `ttla` on the right, checking `MCLamportMutex` on the exact same state space. Recording script: [`assets/java-vs-tiger-tla.tape`](assets/java-vs-tiger-tla.tape).*

## Why use `ttla`

- **Fast from cold start.** One native binary for macOS, Linux, and Windows, plus a browser playground. Starts right away and uses a fraction of Java TLC's time and memory. See [BENCHMARKS.md](BENCHMARKS.md) for controlled comparisons.
- **Drop-in TLC compatibility.** Reads your existing `.tla` and `.cfg` files, PlusCal algorithms, standard and community modules, liveness properties, and symmetry sets. Even accepts `java -cp tla2tools.jar tlc2.TLC ...` commands unchanged.
- **Readable counterexamples.** Pass `--diff-trace` to print only what changed at each step, or export traces to JSON, Mermaid, SVG, or ITF.
- **Built for larger specs.** Cache results across invariant edits (`--cache`), spill big state spaces to disk with resumable checkpoints, run safety checks on Apple Silicon GPUs (`--gpu`), or prove invariants symbolically (`--prove`).
- **Works with editors and coding agents.** Ships with an LSP server (`ttla lsp`), a time-travel debugger (`ttla debug`), a static typechecker (`ttla typecheck`), an MCP server (`ttla mcp`), mutation testing (`ttla mutate`), and trace validation (`--trace`).

## Install

Prebuilt binaries with SHA-256 checksums are on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest).

```sh
# macOS & Linux
curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex
```

```sh
# Nix
nix run github:voiys/tiger-tla -- -workers auto Spec.tla

# mise
mise use github:voiys/tiger-tla

# Coding agent skill (Claude Code, Cursor, Codex, OpenCode, etc. via skills.sh)
npx skills add voiys/tiger-tla
```

The command is `ttla` (installers also link `tiger-tla` as an alias).

## Quickstart

```sh
# Check a spec on all cores (reads Spec.cfg automatically)
ttla -workers auto Spec.tla

# Print only the variables that changed at each step of a counterexample
ttla --diff-trace Spec.tla

# Reuse previous search work when editing invariants
ttla --cache Spec.tla

# Validate a real service log against your spec
ttla --trace trace.ndjson Spec.tla

# Prove an invariant symbolically, or run safety checks on an Apple Silicon GPU
ttla --prove Spec.tla
ttla --gpu Spec.tla

# Drop straight into an existing Java TLC command
ttla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

### Diff-only counterexamples

With `--diff-trace`, every step after the initial state shows only what changed:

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
- uses: voiys/tiger-tla@v0.11.0
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

## Correctness and benchmarks

`ttla` is included in the TLA+ Foundation's [FuzzTLA](https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml) differential fuzzer against Java TLC and the independent [TLA+ Leaderboard](https://tlaplus-leaderboard.julin.ai/checkers/ttla/index.html), and is tested against the TLA+ Foundation validation suites and Java TLC's regression suite. Release builds keep runtime safety assertions enabled.

Full same-machine CPU, AOT, GPU, and symbolic comparisons live in [BENCHMARKS.md](BENCHMARKS.md).

## Build from source

Requires Zig 0.16.0:

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
./zig-out/bin/ttla -workers auto Spec.tla
```

## License

MIT. See [LICENSE](LICENSE).
