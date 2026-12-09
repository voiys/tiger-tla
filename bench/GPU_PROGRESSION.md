# tiger-tla Bucket 3 · GPU Explicit-State BFS Benchmark Log

Strictly separated from CPU leaderboards ([`bench/PROGRESSION.md`](PROGRESSION.md)).
Runs are partitioned by GPU hardware/backend (**3A Apple Silicon Metal**, future **3B NVIDIA CUDA** and **3C AMD ROCm/HIP**).

**Correctness Qualification Gate:** Every GPU model run is cross-checked against CPU BFS (`ttla -workers auto`) on the same spec and config; any distinct-state or verdict mismatch disqualifies the run.

## Progression History (Bucket 3: GPU)

| Run | Commit | Tag | Backend / Hardware | Qualified | Peak Throughput | `Commit (9P)` (10.1M) | `Philosophers N=7` (14.3M) | `Commit (10P)` (60.5M) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 (2026-12-09) | `5937107` | `v0.10.0-metal` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **46.56M/s** | 238.3 ms | 335.6 ms | 3917.7 ms | v0.10.0 baseline: lock-free 2-pass wide commit + dynamic table growth |
| 2 (2026-12-09) | `1b071db` | `w29-metal-opt` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **240.80M/s** | 126.7 ms | 150.4 ms | 725.4 ms | Dense 1-bit bitmap, GPU parallel rehash_table, chunked wide commit, MTLBinaryArchive, noinline vm_exec_action, strict Metal completion & init-check guards |

## Latest Bucket 3A Run (`w29-metal-opt` · 2026-12-09T20:18:56Z)

- **Hardware:** `Apple M4 Max (40 GPU cores)` · `metal` · `Darwin 27.2.0` (`arm64`)
- **Rounds:** median of `3` per column. **Cold** = `TTLA_NO_GPU_CACHE=1` (no MTLBinaryArchive; Apple's per-app OS shader cache may still be warm). **Warm** = cached MTLBinaryArchive (compiled shader binaries only; never states or verdicts).

| Model | Distinct States | Cold Wall (ms) | Warm Wall (ms) | Cold Throughput | Gate Parity |
|---|---:|---:|---:|---:|---|
| `PaxosCommit (2RM)` | 1,321,761 | **103.9** | **99.5** | 12.72M states/s | EXACT |
| `MCLamportMutex` | 724,274 | **168.9** | **168.6** | 4.29M states/s | EXACT |
| `Commit (7P)` | 282,251 | **33.8** | **33.2** | 8.35M states/s | EXACT |
| `Commit (8P)` | 1,686,433 | **49.6** | **49.1** | 34.02M states/s | EXACT |
| `Commit (9P)` | 10,097,891 | **126.7** | **123.3** | 79.73M states/s | EXACT |
| `Commit (10P)` | 60,526,249 | **725.4** | **730.0** | 83.44M states/s | EXACT |
| `Philosophers N=5` | 128,889 | **47.2** | **49.0** | 2.73M states/s | EXACT |
| `Philosophers N=6` | 1,356,113 | **62.3** | **65.1** | 21.77M states/s | EXACT |
| `Philosophers N=7` | 14,267,241 | **150.4** | **149.1** | 94.84M states/s | EXACT |
| `Grid4D (64^4)` | 16,777,216 | **69.7** | **65.4** | 240.80M states/s | EXACT |

## Running Bucket 3 GPU Benchmarks

```sh
python3 bench/gpu_bench.py --tag "<exp-name>" --rounds 3 --notes "<what changed>"
```
