# tiger-tla Bucket 3 · GPU Explicit-State BFS Benchmark Log

Strictly separated from CPU leaderboards ([`bench/PROGRESSION.md`](PROGRESSION.md)).
Runs are partitioned by GPU hardware/backend (**3A Apple Silicon Metal**, future **3B NVIDIA CUDA** and **3C AMD ROCm/HIP**).

**Correctness Qualification Gate:** Every GPU model run is cross-checked against CPU BFS (`ttla -workers auto`) on the same spec and config; any distinct-state or verdict mismatch disqualifies the run.

## Progression History (Bucket 3: GPU)

| Run | Commit | Tag | Backend / Hardware | Qualified | Peak Throughput | `Commit (9P)` (10.1M) | `Philosophers N=7` (14.3M) | `Commit (10P)` (60.5M) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 (2026-12-09) | `5937107` | `v0.10.0-metal` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **46.56M/s** | 238.3 ms | 335.6 ms | 3917.7 ms | v0.10.0 baseline: lock-free 2-pass wide commit + dynamic table growth |

## Latest Bucket 3A Run (`v0.10.0-metal` · 2026-12-09T12:42:06Z)

- **Hardware:** `Apple M4 Max (40 GPU cores)` · `metal` · `Darwin 27.0.0` (`arm64`)
- **Rounds:** median of `3` (cold MSL shader compile included in wall time)

| Model | Distinct States | GPU Wall (ms) | GPU Throughput | Gate Parity |
|---|---:|---:|---:|---|
| `PaxosCommit (2RM)` | 1,321,761 | **202.0** | 6.54M states/s | EXACT |
| `MCLamportMutex` | 724,274 | **358.5** | 2.02M states/s | EXACT |
| `Commit (7P)` | 282,251 | **35.8** | 7.89M states/s | EXACT |
| `Commit (8P)` | 1,686,433 | **50.5** | 33.38M states/s | EXACT |
| `Commit (9P)` | 10,097,891 | **238.3** | 42.37M states/s | EXACT |
| `Commit (10P)` | 60,526,249 | **3917.7** | 15.45M states/s | EXACT |
| `Philosophers N=5` | 128,889 | **63.8** | 2.02M states/s | EXACT |
| `Philosophers N=6` | 1,356,113 | **77.5** | 17.51M states/s | EXACT |
| `Philosophers N=7` | 14,267,241 | **335.6** | 42.52M states/s | EXACT |
| `Grid4D (64^4)` | 16,777,216 | **360.3** | 46.56M states/s | EXACT |

## Running Bucket 3 GPU Benchmarks

```sh
python3 bench/gpu_bench.py --tag "<exp-name>" --rounds 3 --notes "<what changed>"
```
