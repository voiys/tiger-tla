# tiger-tla Benchmarks

Benchmarks are strictly separated into distinct buckets so every comparison is apples-to-apples:

- **Bucket 1A / 1B (Immediate CPU):** Cold-start, zero-cache runs on unmodified `.tla` + `.cfg`.
- **Bucket 2A (Warm / AOT-Compiled CPU):** Pre-compiled spec cache runs (cold compile cost reported alongside warm time).
- **Bucket 2B / 4 (Incremental `--cache`, Symbolic & Reductions):** Proved invariants, POR, auto-symmetry, and edit-pass caching ([`bench/SYMBOLIC_PROGRESSION.md`](bench/SYMBOLIC_PROGRESSION.md)).
- **Bucket 3A (GPU Explicit-State BFS):** Tracked separately by GPU hardware/backend ([`bench/GPU_PROGRESSION.md`](bench/GPU_PROGRESSION.md)), never mixed into CPU tables.
- **Bucket 5 (Non-TLA+ Frontends):** Alternative syntax frontends paired against unmodified `.tla`.

**Correctness Qualification Gate:** Except for Java TLC v1.8.0 (the reference oracle), non-oracle checkers must achieve 100% distinct-state and verdict parity on every model in a bucket **and** pass all 3 bug gates (`Store` safety `rc=12`, `DeadlockGate` `rc=11`, `LivenessGate` `rc=13`) to enter the ranked leaderboard. Checkers that miss any model or bug gate are excluded from rankings and listed under **Did Not Qualify**.

---

## Bucket 1 · Immediate CPU (8-vCPU AMD EPYC Linux VM, 8 Workers, Cold Start)

Same-machine median of 3 interleaved runs on unmodified `.tla` + `.cfg` with zero prior cache.

### Reference Run (`w29-full-gates-aot`, 2026-12-09)

| Rank | Checker | Bucket 1B: `tlaplus/Examples` *(12/12 exact)* | Geomean vs TLC | Peak RAM | Bucket 1A: Quick *(5/5 + 3 bug gates)* |
|---:|---|---:|---:|---:|---:|
| **1** | **`tiger-tla v0.10.1`** | **3.46 s** | **27.5×** | **227 MB** | **51.2 ms** *(17.2 MB)* |
| 2 | [`tlx`](https://github.com/tlaplus-x/tlx) | 6.00 s | 14.3× | 650 MB | *Did Not Qualify (`Philosophers` count mismatch without `-tlc`)* |
| 3 | [`manyan v0.22.0`](https://github.com/soasme/manyan) | 20.66 s | 8.4× | 636 MB | 1,039.8 ms *(40.4 MB)* |
| 4 | [`everystate`](https://github.com/mattzcarey/everystate) | 23.61 s | 5.6× | 1,345 MB | 931.7 ms *(216 MB)* |
| 5 | [`fasttlc v0.6.1`](https://github.com/danialhasan/fasttlc) | 26.99 s | 5.1× | 1,882 MB | 63.4 ms *(35.6 MB)* |
| 6 | `taehoon-tlc-rs` | 32.88 s | 5.4× | 1,283 MB | 6,135.5 ms *(53.4 MB)* |
| 7 | [`warpspec v0.2.1`](https://github.com/praveenperera/warpspec) *(cold)* | 57.94 s | 4.0× | 1,379 MB | 2,600.4 ms *(180 MB)* |
| *oracle* | [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 72.3 s *(11/12, 1 timeout)* | 1.0× | 2.47 GB | 8,461.8 ms *(1.26 GB)* |

### Latest Refreshed-Rivals Run (`v0.10.1-rivals-2026-12-10`, 2026-12-10)

Refreshed all active rivals to 2026-12-10 releases/HEADs (`tlx` `722968e` with official `-tlc` parity flag, `warpspec` `v0.3.2`, `manyan` `v0.23.2`, `everystate` `v0.4.7+03a1867`, `irontla` `v0.17.1+8909a10`, `spock` `v0.15.0`). Note that this Boat VM instance ran ~45% slower across all checkers than the 2026-12-09 host, so compare same-machine ratios within each table.

| Rank | Checker | Bucket 1B: `tlaplus/Examples` *(12/12 exact)* | Geomean vs TLC | Peak RAM | Bucket 1A: Quick *(5/5 + 3 bug gates)* |
|---:|---|---:|---:|---:|---:|
| **1** | **`tiger-tla v0.10.1`** | **5.18 s** | **23.4×** | **227 MB** | **91.4 ms** *(17.2 MB)* |
| 2 | [`tlx`](https://github.com/tlaplus-x/tlx) (`722968e`, `-tlc`) | 9.55 s | 11.2× | 679 MB | 1,098.3 ms *(120 MB)* |
| 3 | [`manyan v0.23.2`](https://github.com/soasme/manyan) | 32.64 s | 7.3× | 638 MB | 1,535.8 ms *(40.4 MB)* |
| 4 | [`everystate v0.4.7+`](https://github.com/mattzcarey/everystate) | 34.90 s | 4.9× | 1,354 MB | 1,133.9 ms *(215 MB)* |
| 5 | [`fasttlc v0.6.1`](https://github.com/danialhasan/fasttlc) | 38.48 s | 4.6× | 1,897 MB | 101.8 ms *(47.6 MB)* |
| 6 | `taehoon-tlc-rs` | 43.00 s | 5.6× | 1,283 MB | 8,373.3 ms *(53.5 MB)* |
| *oracle* | [Java `TLC v1.8.0`](https://github.com/tlaplus/tlaplus) | 93.2 s *(11/12, 1 timeout)* | 1.0× | 1.91 GB | 11,653.8 ms *(1.12 GB)* |

**Did Not Qualify (Bucket 1B, 2026-12-10):**
- `warpspec v0.3.2` (cold): `10/12` (`MCBinarySearch` timeout >30 s, `TLCSailfish1` timeout >30 s). Passed Bucket 1A in `3,470.7 ms`.
- `irontla v0.17.1` (`8909a10`): `9/12` (false deadlock `rc=11` on `MCLamportMutex` at 73,063 states instead of `rc=0` at 724,274; parse errors on `WellFoundedInduction.tla` for `Barriers` and `MCVoting`). Passed Bucket 1A in `4,485.9 ms`.
- `tla-next v0.5.0`: `12/12` Examples, failed `Store` bug gate (`rc=1`, expected `12`).
- `tla-mc v0.4.2`: `10/12` Examples + failed `DeadlockGate` and `LivenessGate`.
- `diodor v0.1.0`: `7/12` Examples (5 errors/timeouts). Passed Bucket 1A in `1,116.2 ms`.

---

## Bucket 2A · Warm / AOT-Compiled CPU (8-vCPU AMD EPYC, 8 Workers)

Execution time after a single per-model compile warmup pass (fresh process, empty visited set every run). Same-machine 2026-12-10 run:

| Checker | Suite | Passed | Warm Run | Cold Compile + Run | Peak RAM | Notes |
|---|---|---:|---:|---:|---:|---|
| **`tiger-tla --aot`** | Examples (12) | **12/12** | **4.85 s** | **10.83 s** | **227 MB** | all exact + 3/3 bug gates (`PaxosCommit` 515.5 ms) |
| `warpspec v0.3.2` *(warm)* | Examples (12) | 11/12 | 7.31 s* | 17.16 s* (10/12) | 342 MB | Did Not Qualify (`TLCSailfish1` timeout >90 s) |
| **`tiger-tla --aot`** | Quick (5) | **5/5** | **125.6 ms** | **894.6 ms** | **19.4 MB** | all exact + 3/3 bug gates |
| `warpspec v0.3.2` *(warm)* | Quick (5) | 5/5 | 365.3 ms | 3,470.7 ms | 29.5 MB | all exact + 3/3 bug gates |

- Standalone probe of `sedited/tlac` (`7594451`, Java-to-C11 AOT) on the same VM: passed 3/3 bug gates + `Commit` (`30 ms` search / `641 ms` total), `Philosophers` (`30 ms` / `608 ms`), `MCLamportMutex` (`190 ms` / `1,197 ms`), `PaxosCommit` (`2,190 ms` / `3,329 ms`); refused `EWD998Small` (`rc=4`).

---

## Bucket 3A · GPU Explicit-State BFS (Apple M4 Max · Metal 3.1)

Tracked strictly separately from CPU tables. Opt-in `--gpu` runs bit-packed safety BFS on Apple Silicon unified memory, verified 10/10 exact against CPU BFS ([`bench/GPU_PROGRESSION.md`](bench/GPU_PROGRESSION.md)):

| Model | Distinct States | Cold Wall | Warm Wall | Cold Throughput | Parity |
|---|---:|---:|---:|---:|---|
| `Grid4D (64^4)` | 16,777,216 | **69.7 ms** | **65.4 ms** | **240.8M states/s** | exact |
| `Philosophers N=7` | 14,267,241 | **150.4 ms** | **149.1 ms** | **94.8M states/s** | exact |
| `Commit (10P)` | 60,526,249 | **725.4 ms** | **730.0 ms** | **83.4M states/s** | exact |
| `Commit (9P)` | 10,097,891 | **126.7 ms** | **123.3 ms** | **79.7M states/s** | exact |
| `Commit (8P)` | 1,686,433 | **49.6 ms** | **49.1 ms** | 34.0M states/s | exact |
| `PaxosCommit (2RM)` | 1,321,761 | **103.9 ms** | **99.5 ms** | 12.7M states/s | exact |
| `MCLamportMutex` | 724,274 | **168.9 ms** | **168.6 ms** | 4.3M states/s | exact |

---

## Bucket 4 & 2B · Symbolic, Reductions & Incremental `--cache`

36/36 parity on an 8-vCPU Linux VM ([`bench/SYMBOLIC_PROGRESSION.md`](bench/SYMBOLIC_PROGRESSION.md)):

- `SymSafe` (`--prove`): `566.9 ms` → **`4.2 ms`**
- `PorDeadlock` (`--por`): `577.8 ms` → **`5.7 ms`** (4,027× state reduction)
- `Commit (7P)` (`--auto-symmetry`): `80.1 ms` → **`9.3 ms`** (338× state reduction)
- `CacheEdit` (`--cache`): `130.7 ms` → **`5.3 ms`** warm / **`30.5 ms`** invariant-only edit pass

---

## Bucket 5 · Non-TLA+ Frontends (`spock v0.15.0`)

Paired against unmodified `.tla` on the same 2026-12-10 VM (`8w`): `spock v0.15.0` passed **13/13** `.spock` translations, with `tiger-tla` faster on all 13/13 models (`1.35×` to `89.4×`).

---

## Differential Conformance (FuzzTLA)

- Official `v0.10.1` Linux x86_64 release tested with upstream `tlaplus/model-checker-hardening` (`68911d65` / Java TLC `ee917f6`, 1,000 samples, seed `4790568816555859293`, systemd 1024 MB cap): **974 / 975 agree**, **0 wrong verdicts**, **0 `ttla` crashes** (vs 25 TLC crashes), 1 parse-error differ (`35ba675b`), 10× faster summed worker time (`1m 8s` vs `11m 20s`). Included in the TLA+ Foundation's [FuzzTLA](https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml) harness (merged in [tlaplus/model-checker-hardening#479](https://github.com/tlaplus/model-checker-hardening/pull/479)).
- Earlier local campaigns and TLA+ Foundation validation suites: [`tools/fuzztla/REPORT.md`](tools/fuzztla/REPORT.md) and [`tools/fuzztla/UPSTREAM_PR.md`](tools/fuzztla/UPSTREAM_PR.md).

## Full Progression Logs & Raw Data

- CPU progression & per-model tables: [`bench/PROGRESSION.md`](bench/PROGRESSION.md)
- GPU progression: [`bench/GPU_PROGRESSION.md`](bench/GPU_PROGRESSION.md)
- Symbolic / POR / Symmetry / Cache progression: [`bench/SYMBOLIC_PROGRESSION.md`](bench/SYMBOLIC_PROGRESSION.md)
- Raw JSON artifacts: [`bench/runs/`](bench/runs/)
