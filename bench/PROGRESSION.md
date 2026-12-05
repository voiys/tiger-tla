# tiger-tla Boat Autoresearch Benchmark Log

Same-machine Linux `AMD EPYC` (8 vCPU, 16 GB RAM) progression log on fresh Boat `large` sandboxes (`boat new --type large`).
Every entry records median-of-3 interleaved timings, peak RSS (`/usr/bin/time -f %M`), and exact `Java TLC v1.8.0` state-count/verdict parity.

## Progression History

| Run | Commit | Tag | Suite 1 (8w) | Suite 1 (1w) | Suite 2 (8w) | vs Baseline | Imm. Rank | Peak RSS | `tla-next` (same VM) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (2026-12-04) | `8bd72b6` | `v0.4.0-baseline` | 55.5 ms | 88.5 ms | **35909.6 ms** (12/12) | 1.00× | #5/6 | 1194.7 MB | 18337.4 ms | 22-checker Boat baseline (tiger-tla v0.4.0) |
| 2 (2026-12-05) | `8135e06`* | `wave12-imm-exec` | 52.4 ms | 80.1 ms | **15801.2 ms** (12/12) | 2.27× | #2/6 | 972.5 MB | 14391.0 ms | Phases 1-6: IR RECURSIVE+memo, DirectSym orbit canon, shallow cmp, O(1) BFS level, has_lazy_above cursor |
| 3 (2026-12-05) | `9b7b77d`* | `wave13-crush-tlanext` | 35.1 ms | 50.4 ms | **9453.4 ms** (12/12) | 3.80× | #1/6 | 969.5 MB | 11766.0 ms | LET thunk ops + frozen env_thunks (MCbtree 36/36), cross-state Fp128 pure rec_memo, MaskAnalyzer scratch-leak & bool_lit fix, tuple-proj fold, set_enum_subseteq, quant-filter fusion, sorted pair_prefix_range scan, hoisted bsearch_kids |

## Per-Model `tiger-tla` Suite 2 Progression (8w, ms)

| Model | `v0.4.0-baseline` | `wave12-imm-exec` | `wave13-crush-tlanext` | Baseline → Latest |
|---|---:|---:|---:|---:|
| `MCLamportMutex` | 435.1 | 326.2 | 245.5 | **1.77×** |
| `Barriers` | 189.4 | 121.5 | 93.9 | **2.02×** |
| `MCVoting` | 156.3 | 102.6 | 85.0 | **1.84×** |
| `MCBinarySearch` | 121.5 | 87.6 | 57.0 | **2.13×** |
| `MCDisruptor_MPMC` | 209.5 | 139.1 | 103.6 | **2.02×** |
| `PaxosCommit` | 2995.5 | 2390.6 | 1820.0 | **1.65×** |
| `EWD998Small` | 1697.3 | 1414.2 | 1071.7 | **1.58×** |
| `MCbtree` | 2965.0 | 917.4 | 404.6 | **7.33×** |
| `FastPaxos` | 4899.5 | 460.9 | 492.0 | **9.96×** |
| `SpanTree` | 75.5 | 45.8 | 39.2 | **1.92×** |
| `cf1s_folklore` | 8316.4 | 4087.2 | 3219.3 | **2.58×** |
| `TLCSailfish1` | 13848.6 | 5708.1 | 1821.6 | **7.60×** |

## Latest Same-Machine Boat Leaderboard (`wave13-crush-tlanext` · 2026-12-05T17:24:43Z)

- **Host:** `AMD EPYC` · `8 vCPU` · `15991 MiB RAM` · `Linux 6.8.0-117-generic x86_64`
- **Raw artifact:** `bench/runs/2026-12-05_172443_wave13-crush-tlanext.json`

### Suite 2: Real-World `tlaplus/Examples` (12 Models, 8 Workers)

| Checker | Mode | Passed | Total (ms) | Geomean vs TLC | Peak RAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---|
| **`tiger-tla`** | immediate | 12/12 | **9453.4** | 19.46× | 969.5 | all exact |
| `tla-next` | immediate | 12/12 | 11766.0 | 18.70× | 1017.1 | all exact |
| `manyan` | immediate | 12/12 | 17633.7 | 12.19× | 636.5 | all exact |
| `everystate` | immediate | 12/12 | 19240.9 | 8.25× | 1360.5 | all exact |
| `fasttlc` | immediate | 12/12 | 21261.3 | 7.49× | 1893.5 | all exact |
| `taehoon-tlc-rs` | immediate | 12/12 | 26719.2 | 7.77× | 1282.9 | all exact |
| `diodor` | immediate | 7/12 | 7507.9* | 16.20× | 458.6 | Barriers:error, MCVoting:error, MCBinarySearch:error (+2) |

### Suite 1: Fast Suite (5 Exhaustive Models, 8 Workers)

| Checker | Passed | Total (ms) | Peak RAM (MB) | `Store` Bug Gate |
|---|---:|---:|---:|---|
| **`tiger-tla`** | 5/5 | **35.1** | 15.6 | rc=12 (1.66 ms) |
| `fasttlc` | 5/5 | 43.4 | 35.5 | rc=12 (5.19 ms) |
| `tla-next` | 5/5 | 369.4 | 149.6 | FAIL(error) |
| `diodor` | 5/5 | 609.8 | 49.0 | rc=12 (3.16 ms) |
| `everystate` | 5/5 | 694.9 | 217.7 | rc=12 (3.74 ms) |
| `manyan` | 5/5 | 772.5 | 40.2 | rc=12 (2.49 ms) |
| `taehoon-tlc-rs` | 5/5 | 4868.2 | 53.4 | rc=12 (1.68 ms) |

## Running the Next Autoresearch Measurement

```sh
# Full same-machine comparison on a fresh 8-vCPU Boat VM (auto-deletes VM on completion):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile core --notes "<what changed>"

# Fast inner loop (tiger-tla + tla-next live anchor on a fresh Boat VM):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile anchor --notes "<what changed>"
```
