# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.webp)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![WASM Playground](https://img.shields.io/badge/try%20live-WASM%20playground-e8320a.svg)](https://voiys.github.io/tiger-tla/)

**The fastest drop-in TLA+ & PlusCal model checker.**

`tiger-tla` is a standalone, zero-JVM [TLA+](https://lamport.azurewebsites.net/tla/tla.html) model checker and drop-in replacement for Java TLC (`tla2tools.jar`). Drop it in wherever you run TLC to catch concurrency bugs, race conditions, and deadlocks in milliseconds — with no JVM, no compiler toolchain, and no wait time.

**[Try tiger-tla live in your browser (100% local WebAssembly) →](https://voiys.github.io/tiger-tla/)**

## Why tiger-tla?

- **Fastest out of the box:** `#1` among instant-start TLA+ model checkers on real-world benchmarks — **28× faster than Java TLC** on average, with instant startup and zero precompilation step.
- **Full TLC compatibility:** Works directly with your existing `.tla` and `.cfg` files, PlusCal, standard and community modules, temporal and liveness properties, symmetry, and TLC's CLI flags and exit codes.
- **One binary, runs anywhere:** Single lightweight executable with zero runtime dependencies. Runs on macOS, Linux, Windows, and WebAssembly — from laptops and AI coding agents to GitHub Actions CI.
- **Scales past RAM:** Uses all your CPU cores, `#1` lowest peak memory usage, spills huge state spaces to disk under a strict memory cap, and supports resumable checkpoints for long-running checks.
- **Built for real workflows:** Minimal diff-only counterexample traces (`--diff-trace`), structured JSON output for editors and agents (`-json`), fast caching across edits, execution trace validation, and symbolic checking for unbounded specs.

---

## Quickstart

### Install

Prebuilt binaries with SHA-256 checksums are published on [GitHub Releases](https://github.com/voiys/tiger-tla/releases/latest) for macOS, Linux, Windows, and WebAssembly:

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
mise use ubi:voiys/tiger-tla
```

### Run

```sh
# Check a spec across all CPU cores (picks up Spec.cfg automatically)
tiger-tla -workers auto Spec.tla

# Show only what changed at each step of a counterexample trace
tiger-tla --diff-trace Spec.tla

# Structured JSON output for CI, scripts, and coding agents
tiger-tla -json Spec.tla

# Reuse previous runs when editing invariants
tiger-tla --cache Spec.tla

# Spill large state spaces to disk with a memory cap and resumable checkpoints
tiger-tla -workers auto -store /tmp/tla-state -fpmem 64 -checkpoint 15 Spec.tla
tiger-tla -workers auto -recover /tmp/tla-state Spec.tla

# Validate an execution trace against a spec
tiger-tla --trace trace.ndjson Spec.tla

# Symbolic checking and inductive invariant proofs for unbounded specs
tiger-tla --symbolic Spec.tla
tiger-tla --prove Spec.tla

# Drop-in shim for existing Java TLC scripts & editor integrations
tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

### Readable Counterexamples (`--diff-trace`)

Instead of dumping every unchanged variable at every state, `--diff-trace` shows only what changed:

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

### Use in GitHub Actions

Drop `tiger-tla` into any CI workflow with zero Java setup:

```yaml
- uses: voiys/tiger-tla@main
  with:
    spec: specs/MyProtocol.tla
    args: -workers auto --diff-trace
```

---

## Benchmarks

Benchmarks are run head-to-head on the same hardware with identical configs and verified against Java TLC for exact state counts and verdicts. Full reproducible results, per-model breakdowns, and release-over-release history are available in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and updated as we go.

**8-vCPU Linux (same machine, median of 3 runs, `100%` exact TLC parity):**

| Checker | Quick Suite *(5 models)* | Real-World `tlaplus/Examples` *(12 models)* | Speedup vs Java TLC | Peak Memory *(Quick / Examples)* |
|---|---:|---:|---:|---:|
| **`tiger-tla`** | **39.1 ms** | **6.08 s** | **28.0×** | **16.2 MB / 392 MB** |
| [`tla-next v0.5.0`](https://github.com/erdos-ai/tla-next) | 443.2 ms | 11.14 s | 20.4× | 148 MB / 1,033 MB |
| [`manyan v0.21.0`](https://github.com/soasme/manyan) | 888.3 ms | 15.85 s | 13.7× | 40.2 MB / 637 MB |
| [`everystate`](https://github.com/mattzcarey/everystate) | 823.0 ms | 17.16 s | 8.9× | 218 MB / 1,343 MB |
| [`fasttlc v0.6.0`](https://github.com/danialhasan/fasttlc) | 56.9 ms | 19.47 s | 8.0× | 37.6 MB / 1,882 MB |
| [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 10,642 ms | 82.7 s *(11/12, 1 timeout)* | 1.0× | 1.16 GB / 2.00 GB |

> See full per-model numbers, methodology, laptop runs, and the broader 22-checker comparison in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and [`bench/BENCHMARKS_2026-12-04.md`](bench/BENCHMARKS_2026-12-04.md).

---

## Correctness First

A fast model checker only matters if you can trust its answers. `tiger-tla` is continuously tested against the official TLA+ Foundation validation suites, Java TLC's own test suite, CommunityModules, and differential fuzzing against Java TLC. Runtime safety assertions stay enabled in release builds so performance never comes at the expense of correctness.

---

## Build from Source

Requires **Zig 0.16.0** (zero external dependencies):

```sh
git clone https://github.com/voiys/tiger-tla.git
cd tiger-tla
zig build -Doptimize=ReleaseSafe
./zig-out/bin/tiger-tla -workers auto Spec.tla
```

---

## License

MIT — see [LICENSE](LICENSE).
