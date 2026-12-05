# tiger-tla

![A state graph torn open by a counterexample path](assets/state-space-rupture.png)

[![CI](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml/badge.svg)](https://github.com/voiys/tiger-tla/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/voiys/tiger-tla)](https://github.com/voiys/tiger-tla/releases/latest)

**The fastest drop-in TLA+ model checker.**

`tiger-tla` is a standalone [TLA+](https://lamport.azurewebsites.net/tla/tla.html) model checker built for speed, full compatibility, and everyday engineering. Drop it in wherever you run Java TLC to catch concurrency bugs, race conditions, and deadlocks in milliseconds — with no JVM, no compiler toolchain, and no wait time.

## Why tiger-tla?

- **Fastest out of the box:** `#1` among instant-start TLA+ model checkers on real-world benchmarks — nearly **20× faster than Java TLC** on average, with instant startup and zero precompilation step.
- **Full TLC compatibility:** Works directly with your existing `.tla` and `.cfg` files, PlusCal, standard and community modules, temporal and liveness properties, symmetry, and TLC's CLI flags and exit codes.
- **One binary, runs anywhere:** Single lightweight executable with zero runtime dependencies. Runs on macOS, Linux, Windows, and WebAssembly — from laptops and coding agents to CI pipelines.
- **Scales past RAM:** Uses all your CPU cores, spills huge state spaces to disk under a strict memory cap, and supports resumable checkpoints for long-running checks.
- **Built for real workflows:** Minimal diff-only counterexample traces, structured JSON output for editors and agents, fast caching across edits, execution trace validation, and symbolic checking for unbounded specs.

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

# Drop-in shim for existing Java TLC scripts
tiger-tla java -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
```

---

## Benchmarks

Benchmarks are run head-to-head on the same hardware with identical configs and verified against Java TLC for exact state counts and verdicts. Full reproducible results, per-model breakdowns, and release-over-release history are available in [`bench/PROGRESSION.md`](bench/PROGRESSION.md) and updated as we go.

**8-vCPU Linux (same machine, median of 3 runs, `100%` exact TLC parity):**

| Checker | Quick Suite *(5 models)* | Real-World `tlaplus/Examples` *(12 models)* | Speedup vs Java TLC | Peak Memory *(Quick / Examples)* |
|---|---:|---:|---:|---:|
| **`tiger-tla v0.5.0`** | **35.1 ms** | **9.45 s** | **19.5×** | **15.6 MB** / 970 MB |
| [`tla-next v0.5.0`](https://github.com/erdos-ai/tla-next) | 369.4 ms | 11.77 s | 18.7× | 150 MB / 1,017 MB |
| [`manyan v0.21.0`](https://github.com/soasme/manyan) | 772.5 ms | 17.63 s | 12.2× | 40.2 MB / **637 MB** |
| [`everystate`](https://github.com/mattzcarey/everystate) | 694.9 ms | 19.24 s | 8.3× | 218 MB / 1,361 MB |
| [`fasttlc v0.6.0`](https://github.com/danialhasan/fasttlc) | 43.4 ms | 21.26 s | 7.5× | 35.5 MB / 1,894 MB |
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
