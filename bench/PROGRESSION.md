# tiger-tla Boat Autoresearch Benchmark Log

Same-machine Linux `AMD EPYC` (8 vCPU, 16 GB RAM) progression log on fresh Boat `large` sandboxes (`boat new --type large`).
Every entry records median-of-3 interleaved timings, peak RSS (`/usr/bin/time -f %M`), and exact `Java TLC v1.8.0` state-count/verdict parity.

## Progression History

| Run | Commit | Tag | Suite 1 (8w) | Suite 1 (1w) | Suite 2 (8w) | vs Baseline | Imm. Rank | Peak RSS | `tla-next` (same VM) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (2026-12-04) | `8bd72b6` | `v0.4.0-baseline` | 55.5 ms | 88.5 ms | **35909.6 ms** (12/12) | 1.00× | #5/6 | 1194.7 MB | 18337.4 ms | 22-checker Boat baseline (tiger-tla v0.4.0) |
| 2 (2026-12-05) | `8135e06`* | `wave12-imm-exec` | 52.4 ms | 80.1 ms | **15801.2 ms** (12/12) | 2.27× | #2/6 | 972.5 MB | 14391.0 ms | Phases 1-6: IR RECURSIVE+memo, DirectSym orbit canon, shallow cmp, O(1) BFS level, has_lazy_above cursor |
| 3 (2026-12-05) | `9b7b77d`* | `wave13-crush-tlanext` | 35.1 ms | 50.4 ms | **9453.4 ms** (12/12) | 3.80× | #1/6 | 969.5 MB | 11766.0 ms | LET thunk ops + frozen env_thunks (MCbtree 36/36), cross-state Fp128 pure rec_memo, MaskAnalyzer scratch-leak & bool_lit fix, tuple-proj fold, set_enum_subseteq, quant-filter fusion, sorted pair_prefix_range scan, hoisted bsearch_kids |
| 4 (2026-12-05) | `587ecf4`* | `wave14-imm-ram-disk` | 36.6 ms | 54.0 ms | **8813.6 ms** (12/12) | 4.07× | #1/6 | 422.2 MB | 11827.5 ms | Wave 14: streaming bitmask SUBSET filter (Sailfish), read-footprint InvMemo + RecMemo (packed local leaves + pure let/choose), filtered fold fusion (EWD998), cheapest-first short-circuit, forall_set_grow (packed+unpacked), DirectSym moving-node subset hashing, record-mode RAM crusher (edge_deg + worker self-loop/edge dedup + release_search_scratch + LiveGraph skip edge_csr: cf1s_folklore 2.3x less RAM), 4 KiB checksummed FP disk pages + streaming atomic checkpoints |
| 5 (2026-12-05) | `587ecf4`* | `wave14-final` | 46.2 ms | 56.8 ms | **9358.2 ms** (12/12) | 3.84× | #1/6 | 422.3 MB | 12627.6 ms | Wave 14 final: strict-subset InvMemo guard + zero-lookup global leaf key + targeted set-comprehension RecMemo + streaming bitmask SUBSET filter + filtered fold fusion + cheapest-first short-circuit + forall_set_grow (packed+unpacked) + DirectSym moving-node hashing + record-mode RAM crusher (422 MB peak) + 4 KiB FP disk pages |
| 6 (2026-12-05) | `29f83f7`* | `wave15-packed-live-u32-bitset` | 38.7 ms | 52.2 ms | **7288.0 ms** (12/12) | 4.93× | #1/6 | 392.4 MB | 11614.7 ms | Wave 15: u32 LeafId + 32-bit bitsets + leaf var_masks + O(1) WorkerLeafBuf + packed-row liveness BFS with adaptive PackedRowStore + CSR SafetyMonitor + constant-record/bitset-quant unrolling |
| 7 (2026-12-06) | `198f072`* | `wave16-general-engine` | 47.7 ms | 78.0 ms | **9193.4 ms** (12/12) | 3.91× | #1/6 | 392.1 MB | 15752.5 ms | Wave 16: DirectSym >=2 + singleton fp fix, Assert/LAMBDA parallel, compiled Assert/beta-fcn/HO-seq/rec-fcn/ENABLED, ReleaseSafe memset elim, general memo |
| 8 (2026-12-06) | `06a2a1b`* | `wave17-sym-hoist-live-packed` | 39.1 ms | 49.7 ms | **6084.4 ms** (12/12) | 5.90× | #1/6 | 392.1 MB | 11135.8 ms | Wave 17: Orbit-Delta DirectSym + atomic FP, quant loop-invariant guard hoisting + fast SubSeq, parallel liveness groups + fault-tolerant atom bits, packed LET var[k] field fusion + nested @-EXCEPT flattening + packed rec_defs |
| 9 (2026-12-06) | `58cb81e`* | `wave18-packed-sym-flat-typeok-liveness` | 70.5 ms | 60.4 ms | **8895.0 ms** (12/12) | 4.04× | #1/6 | 392.3 MB | 15005.3 ms | Wave 18: packed Orbit-Delta/FlatSlotSym + adjacent-parent delta, per-var depth demotion, primed 0-arg memo & fused primed-var indexing, PackedCode TypeOK & inv_memo coexistence & lazy cup const-fold/fast membership, Streett SCC pruning & 64-var WF liveness |
| 10 (2026-12-06) | `6e290d4`* | `wave19-threaded-vm-simd-sym-domain-prefetch` | 84.4 ms | 118.0 ms | **11382.8 ms** (12/12) | 3.15× | #1/6 | 392.6 MB | 20924.7 ms | Wave 19: threaded VM switch, SIMD FlatSlotSym delta, fused in_domain + zero-alloc DOMAIN loops, FpSet128 isolation + prefetch dedup, fast 2-arg pair lookup + rec_set contains + primed thunk cost ordering |
| 11 (2026-12-07) | `fcca4f1`* | `wave20-superstack-jit-zeromat-bfs` | 122.0 ms | 157.8 ms | **9536.6 ms** (12/12) | 3.77× | #1/6 | 392.9 MB | 20588.5 ms | Wave 20 Superstack: pure-Zig x86_64 native JIT (x64_asm/jit_rt/jit_x64) + Exp 2 zero-mat/ENABLED/canonical-ID value algebra + Exp 3 parallel 2-phase packed commit/zero-memset DirectSym/slot-granular incremental invariants |
| 12 (2026-12-07) | `4a5f21f`* | `wave21-lazy-jit-liveness-tos-cache` | 42.0 ms | 52.4 ms | **4420.1 ms** (12/12) | 8.12× | #1/6 | 393.5 MB | 10880.2 ms | Wave 21: lazy JIT startup, liveness atom JIT, 2-reg TOS caching + P6/P7/P8 peepholes, shared_curr JIT resolution, WorkerOpCache singleton unwrap, branch-free FlatV4 DirectSym |
| 13 (2026-12-08) | `d4b732e` | `v0.8.0-rivals-2026-12-08` | 48.3 ms | 58.1 ms | **5352.2 ms** (12/12) | 6.71× | #2/8 | 393.2 MB | 12277.1 ms | Same-machine refresh vs tlx-head (9c73c93, -noautosymmetry), warpspec (f933bfd cold+warm), manyan (v0.22.0), fasttlc (v0.6.1), tla-mc (0.4.2), spock (v0.13.0), tla-next (v0.5.0), everystate (3217e0c), diodor, taehoon |

## Per-Model `tiger-tla` Suite 2 Progression (8w, ms)

| Model | `v0.4.0-baseline` | `wave12-imm-exec` | `wave13-crush-tlanext` | `wave14-imm-ram-disk` | `wave14-final` | `wave15-packed-live-u32-bitset` | `wave16-general-engine` | `wave17-sym-hoist-live-packed` | `wave18-packed-sym-flat-typeok-liveness` | `wave19-threaded-vm-simd-sym-domain-prefetch` | `wave20-superstack-jit-zeromat-bfs` | `wave21-lazy-jit-liveness-tos-cache` | `v0.8.0-rivals-2026-12-08` | Baseline → Latest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` | 435.1 | 326.2 | 245.5 | 238.4 | 255.0 | 313.0 | 402.4 | 281.6 | 408.6 | 600.9 | 400.4 | 196.2 | 229.0 | **1.90×** |
| `Barriers` | 189.4 | 121.5 | 93.9 | 87.0 | 92.5 | 89.5 | 139.4 | 87.5 | 107.5 | 135.2 | 102.6 | 52.0 | 54.9 | **3.45×** |
| `MCVoting` | 156.3 | 102.6 | 85.0 | 167.1 | 77.6 | 70.0 | 84.9 | 60.0 | 68.1 | 103.9 | 88.5 | 43.4 | 48.5 | **3.22×** |
| `MCBinarySearch` | 121.5 | 87.6 | 57.0 | 68.9 | 70.1 | 61.5 | 74.5 | 54.3 | 80.1 | 128.4 | 124.2 | 49.2 | 56.5 | **2.15×** |
| `MCDisruptor_MPMC` | 209.5 | 139.1 | 103.6 | 72.9 | 94.7 | 90.6 | 115.8 | 66.0 | 134.6 | 196.7 | 177.1 | 54.0 | 65.0 | **3.22×** |
| `PaxosCommit` | 2995.5 | 2390.6 | 1820.0 | 1849.5 | 1920.4 | 1648.5 | 2358.8 | 1514.7 | 2355.6 | 2676.7 | 2115.6 | 1052.5 | 1115.7 | **2.68×** |
| `EWD998Small` | 1697.3 | 1414.2 | 1071.7 | 989.9 | 996.6 | 1005.1 | 1059.4 | 720.8 | 1180.8 | 1493.0 | 1024.2 | 489.0 | 712.8 | **2.38×** |
| `MCbtree` | 2965.0 | 917.4 | 404.6 | 507.4 | 542.1 | 523.0 | 362.3 | 284.3 | 344.2 | 429.7 | 334.0 | 162.7 | 180.5 | **16.42×** |
| `FastPaxos` | 4899.5 | 460.9 | 492.0 | 417.0 | 425.8 | 398.7 | 548.5 | 228.3 | 314.0 | 386.7 | 356.7 | 175.3 | 201.8 | **24.28×** |
| `SpanTree` | 75.5 | 45.8 | 39.2 | 47.3 | 48.9 | 44.3 | 29.8 | 20.8 | 32.9 | 34.9 | 32.6 | 17.1 | 19.5 | **3.88×** |
| `cf1s_folklore` | 8316.4 | 4087.2 | 3219.3 | 3165.7 | 3329.4 | 2074.2 | 3016.9 | 1998.9 | 2760.0 | 3824.0 | 3471.7 | 1466.0 | 1952.4 | **4.26×** |
| `TLCSailfish1` | 13848.6 | 5708.1 | 1821.6 | 1202.7 | 1505.1 | 969.7 | 1000.7 | 767.4 | 1108.7 | 1372.7 | 1308.9 | 662.8 | 715.7 | **19.35×** |

## Latest Same-Machine Boat Leaderboard (`v0.8.0-rivals-2026-12-08` · 2026-12-08T03:01:37Z)

- **Host:** `AMD EPYC` · `8 vCPU` · `15991 MiB RAM` · `Linux 6.8.0-117-generic x86_64`
- **Raw artifact:** `bench/runs/2026-12-08_030137_v0.8.0-rivals-2026-12-08.json`

### Suite 2: Real-World `tlaplus/Examples` (12 Models, 8 Workers)

| Checker | Mode | Passed | Total (ms) | Geomean vs TLC | Peak RAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---|
| `warpspec-warm` | jit_cached | 12/12 | 2553.6 | 78.51× | 335.6 | all exact |
| `tlx-head` | immediate | 12/12 | 4846.4 | 21.54× | 668.4 | all exact |
| **`tiger-tla`** | immediate | 12/12 | **5352.2** | 33.19× | 393.2 | all exact |
| `tla-next` | immediate | 12/12 | 12277.1 | 17.18× | 986.2 | all exact |
| `manyan` | immediate | 12/12 | 16717.4 | 12.35× | 635.3 | all exact |
| `everystate` | immediate | 12/12 | 19395.2 | 7.59× | 1335.0 | all exact |
| `fasttlc` | immediate | 12/12 | 21341.0 | 7.03× | 1874.3 | all exact |
| `taehoon-tlc-rs` | immediate | 12/12 | 30686.2 | 7.68× | 1283.0 | all exact |
| `warpspec-cold` | immediate | 12/12 | 46852.9 | 5.74× | 1379.6 | all exact |
| `tla-mc` | immediate | 10/12 | 23367.0* | 6.22× | 457.9 | cf1s_folklore:error, TLCSailfish1:error |
| `diodor` | immediate | 7/12 | 7589.2* | 14.75× | 451.2 | Barriers:error, MCVoting:error, MCBinarySearch:error (+2) |

### Suite 1: Fast Suite (5 Exhaustive Models, 8 Workers)

| Checker | Passed | Total (ms) | Peak RAM (MB) | `Store` Bug Gate |
|---|---:|---:|---:|---|
| **`tiger-tla`** | 5/5 | **48.3** | 16.2 | rc=12 (2.79 ms) |
| `fasttlc` | 5/5 | 67.9 | 35.7 | rc=12 (12.92 ms) |
| `warpspec-warm` | 5/5 | 156.4 | 29.9 | rc=12 (8.72 ms) |
| `tla-next` | 5/5 | 484.7 | 148.7 | FAIL(error) |
| `diodor` | 5/5 | 712.3 | 50.0 | rc=12 (4.81 ms) |
| `manyan` | 5/5 | 941.2 | 40.4 | rc=12 (3.56 ms) |
| `everystate` | 5/5 | 1005.8 | 217.3 | rc=12 (6.97 ms) |
| `warpspec-cold` | 5/5 | 2491.4 | 199.5 | rc=12 (6.93 ms) |
| `taehoon-tlc-rs` | 5/5 | 5574.6 | 53.4 | rc=12 (2.74 ms) |
| `tlx-head` | 4/5 | 469.3 | 119.1 | rc=12 (45.76 ms) |
| `tla-mc` | 4/5 | 4919.0 | 169.9 | rc=12 (9.44 ms) |

### Suite 3: Paired vs `spock` (`.spock` vs `.tla`, 8 Workers, `--no-cache`)

| Model | `tiger-tla` (.tla) | `spock` (.spock) | Ratio (`spock/tiger`) |
|---|---:|---:|---:|
| `MCLamportMutex` | 229.0 ms | 259.1 ms | 1.13× |
| `Barriers` | 54.9 ms | error | — |
| `MCVoting` | 48.5 ms | error | — |
| `MCBinarySearch` | 56.5 ms | error | — |
| `GameOfLife` | 3.8 ms | 154.8 ms | 40.52× |
| `MCDisruptor_MPMC` | 65.0 ms | error | — |
| `PaxosCommit` | 1115.7 ms | error | — |
| `EWD998Small` | 712.8 ms | error | — |
| `MCbtree` | 180.5 ms | error | — |
| `FastPaxos` | 201.8 ms | error | — |
| `SpanTree` | 19.5 ms | 33.9 ms | 1.74× |
| `cf1s_folklore` | 1952.4 ms | 2684.7 ms | 1.38× |
| `TLCSailfish1` | 715.7 ms | error | — |

## Running the Next Autoresearch Measurement

```sh
# Full same-machine comparison on a fresh 8-vCPU Boat VM (auto-deletes VM on completion):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile core --notes "<what changed>"

# Fast inner loop (tiger-tla + tla-next live anchor on a fresh Boat VM):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile anchor --notes "<what changed>"
```
