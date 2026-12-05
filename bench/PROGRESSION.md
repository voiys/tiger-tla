# tiger-tla Boat Autoresearch Benchmark Log

Same-machine Linux `AMD EPYC` (8 vCPU, 16 GB RAM) progression log on fresh Boat `large` sandboxes (`boat new --type large`).
Every entry records median-of-3 interleaved timings, peak RSS (`/usr/bin/time -f %M`), and exact `Java TLC v1.8.0` state-count/verdict parity.

## Progression History

| Run | Commit | Tag | Suite 1 (8w) | Suite 1 (1w) | Suite 2 (8w) | vs Baseline | Imm. Rank | Peak RSS | `tla-next` (same VM) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (2026-12-04) | `8bd72b6` | `v0.4.0-baseline` | 55.5 ms | 88.5 ms | **35909.6 ms** (12/12) | 1.00× | #5/6 | 1194.7 MB | 18337.4 ms | 22-checker Boat baseline (tiger-tla v0.4.0) |
| 2 (2026-12-05) | `8135e06`* | `wave12-imm-exec` | 52.4 ms | 80.1 ms | **15801.2 ms** (12/12) | 2.27× | #2/6 | 972.5 MB | 14391.0 ms | Phases 1-6: IR RECURSIVE+memo, DirectSym orbit canon, shallow cmp, O(1) BFS level, has_lazy_above cursor |

## Per-Model `tiger-tla` Suite 2 Progression (8w, ms)

| Model | `v0.4.0-baseline` | `wave12-imm-exec` | Baseline → Latest |
|---|---:|---:|---:|
| `MCLamportMutex` | 435.1 | 326.2 | **1.33×** |
| `Barriers` | 189.4 | 121.5 | **1.56×** |
| `MCVoting` | 156.3 | 102.6 | **1.52×** |
| `MCBinarySearch` | 121.5 | 87.6 | **1.39×** |
| `MCDisruptor_MPMC` | 209.5 | 139.1 | **1.51×** |
| `PaxosCommit` | 2995.5 | 2390.6 | **1.25×** |
| `EWD998Small` | 1697.3 | 1414.2 | **1.20×** |
| `MCbtree` | 2965.0 | 917.4 | **3.23×** |
| `FastPaxos` | 4899.5 | 460.9 | **10.63×** |
| `SpanTree` | 75.5 | 45.8 | **1.65×** |
| `cf1s_folklore` | 8316.4 | 4087.2 | **2.03×** |
| `TLCSailfish1` | 13848.6 | 5708.1 | **2.43×** |

## Latest Same-Machine Boat Leaderboard (`wave12-imm-exec` · 2026-12-05T15:47:51Z)

- **Host:** `AMD EPYC` · `8 vCPU` · `15991 MiB RAM` · `Linux 6.8.0-117-generic x86_64`
- **Raw artifact:** `bench/runs/2026-12-05_154751_wave12-imm-exec.json`

### Suite 2: Real-World `tlaplus/Examples` (12 Models, 8 Workers)

| Checker | Mode | Passed | Total (ms) | Geomean vs TLC | Peak RAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---|
| `tla-next` | immediate | 12/12 | 14390.9 | 11.36× | 1002.1 | all exact |
| **`tiger-tla`** | immediate | 12/12 | **15801.2** | 10.65× | 972.5 | all exact |
| `manyan` | immediate | 12/12 | 20314.3 | 8.01× | 636.8 | all exact |
| `everystate` | immediate | 12/12 | 21871.0 | 5.10× | 1332.6 | all exact |
| `fasttlc` | immediate | 12/12 | 24242.3 | 4.82× | 1881.7 | all exact |
| `taehoon-tlc-rs` | immediate | 12/12 | 32801.0 | 5.15× | 1283.1 | all exact |
| `java-tlc` | oracle | 11/12 | 63776.5* | 1.00× | 2301.5 | cf1s_folklore:timeout |
| `diodor` | immediate | 7/12 | 8457.5* | 10.51× | 456.2 | Barriers:error, MCVoting:error, MCBinarySearch:error (+2) |
| `warpspec-cpu` | jit | 0/12 | — | — | — | MCLamportMutex:error, Barriers:error, MCVoting:error (+9) |

### Suite 1: Fast Suite (5 Exhaustive Models, 8 Workers)

| Checker | Passed | Total (ms) | Peak RAM (MB) | `Store` Bug Gate |
|---|---:|---:|---:|---|
| **`tiger-tla`** | 5/5 | **52.4** | 15.8 | rc=12 (2.55 ms) |
| `fasttlc` | 5/5 | 80.5 | 37.6 | rc=12 (13.84 ms) |
| `tla-next` | 5/5 | 525.7 | 148.6 | FAIL(error) |
| `diodor` | 5/5 | 815.2 | 48.9 | rc=12 (5.2 ms) |
| `everystate` | 5/5 | 980.5 | 214.9 | rc=12 (7.7 ms) |
| `manyan` | 5/5 | 1066.6 | 40.2 | rc=12 (2.21 ms) |
| `taehoon-tlc-rs` | 5/5 | 6250.3 | 53.4 | rc=12 (2.41 ms) |
| `java-tlc` | 5/5 | 9264.5 | 1135.2 | rc=12 (524.25 ms) |
| `warpspec-cpu` | 0/5 | — | — | FAIL(error) |

### Suite 3: Paired vs `spock` (`.spock` vs `.tla`, 8 Workers, `--no-cache`)

| Model | `tiger-tla` (.tla) | `spock` (.spock) | Ratio (`spock/tiger`) |
|---|---:|---:|---:|
| `MCLamportMutex` | 326.2 ms | 428.1 ms | 1.31× |
| `Barriers` | 121.5 ms | 81.4 ms | 0.67× |
| `MCVoting` | 102.6 ms | 41.0 ms | 0.40× |
| `MCBinarySearch` | 87.6 ms | 58.8 ms | 0.67× |
| `GameOfLife` | 3.2 ms | 173.4 ms | 53.51× |
| `MCDisruptor_MPMC` | 139.1 ms | 91.8 ms | 0.66× |
| `PaxosCommit` | 2390.6 ms | 2975.4 ms | 1.24× |
| `EWD998Small` | 1414.2 ms | 15036.0 ms | 10.63× |
| `MCbtree` | 917.4 ms | 4497.5 ms | 4.90× |
| `FastPaxos` | 460.9 ms | 3831.5 ms | 8.31× |
| `SpanTree` | 45.8 ms | 50.4 ms | 1.10× |
| `cf1s_folklore` | 4087.2 ms | 3232.8 ms | 0.79× |
| `TLCSailfish1` | 5708.1 ms | 4345.9 ms | 0.76× |

## Running the Next Autoresearch Measurement

```sh
# Full same-machine comparison on a fresh 8-vCPU Boat VM (auto-deletes VM on completion):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile core --notes "<what changed>"

# Fast inner loop (tiger-tla + tla-next live anchor on a fresh Boat VM):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile anchor --notes "<what changed>"
```
