# tiger-tla CPU Benchmark Progression Log

Same-machine Linux `AMD EPYC` (8 vCPU, 16 GB RAM) **CPU-only** progression log on fresh Boat `large` sandboxes (`boat new --type large`).
GPU benchmarks are tracked separately in [`bench/GPU_PROGRESSION.md`](GPU_PROGRESSION.md) (`bench/gpu_bench.py`) and are never mixed with CPU tables.

**Methodology & Correctness Qualification Gate:**
- Every entry records median-of-3 interleaved wall-clock timings and peak RSS (`/usr/bin/time -f %M`).
- **Buckets are strictly separated:** Immediate CPU (Bucket 1A/1B), Warm / AOT-Compiled CPU (Bucket 2A), GPU (Bucket 3, separate log), Symbolic/Reductions (Bucket 4), and Non-TLA+ Frontends (Bucket 5).
- **Qualification Gate:** Non-oracle checkers must achieve 100% distinct-state/verdict parity with `Java TLC v1.8.0` on every model in the suite (and pass the `Store` bug gate in Bucket 1A) to enter the ranked leaderboard. Checkers that fail any model or bug gate are excluded from rankings and denoted in the **Did Not Qualify** table. `Java TLC v1.8.0` is pinned separately as the **Reference Oracle**.
- **Expanded Bug Gates (all buckets):** runs that record them also require `DeadlockGate` (`rc=11`, catches a silent `-deadlock` default) and `LivenessGate` (`rc=13`, catches silently skipped `PROPERTIES`) alongside `Store` (`rc=12`), in Buckets 1A, 1B and 2A. Runs 1–16 predate these gates and keep their original Store-only Bucket 1A gate.

## Progression History (Bucket 1: Immediate CPU)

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
| 14 (2026-12-08) | `024e2fd` | `wave22-jit-parallel-record` | 71.7 ms | 104.9 ms | **6308.9 ms** (12/12) | 5.69× | #1/7 | 393.3 MB | 19067.7 ms | Wave 22: packed ENABLED JIT, multi-word & rec-bitset fusion, depth-3 EXCEPT, scratch-arena JIT & pair_in_set, parallel packed record commit, +6 panic fixes |
| 15 (2026-12-08) | `ff318bb` | `v0.9.0-wave23` | 85.7 ms | 68.2 ms | **4485.2 ms** (12/12) | 8.01× | #1/8 | 227.0 MB | 17347.8 ms | Wave 23: W23-4B initial-state tableau pruning & P=>[]Q decomposition, promote/LeafPred/seen_fp_cache/inv_memo/bsearch optimizations, ARM64 native JIT |
| 16 (2026-12-09) | `0b93ae9` | `waves25-28` | 70.3 ms | 99.4 ms | **4231.6 ms** (12/12) | 8.49× | #1/7 | 227.1 MB | 19738.4 ms | Waves 25-28 synthesis: FuzzTLA/TLC1.8, agent MCP/skill/fix, mutate/vacuity/suite, BTOR2/portfolio, GPU/Metal, Apalache/ITF/Quint, DAP/viz |
| 17 (2026-12-09) | `1b071db`* | `w29-full-gates-aot` | 51.2 ms | 73.8 ms | **3463.7 ms** (12/12) | 10.37× | #1/8 | 227.1 MB | 14742.5 ms | Wave 29: 3-gate qualification (Store/DeadlockGate/LivenessGate), Bucket 2A --aot (Cold/Warm), FuzzTLA F1-F6 fixes, Astra soundness fixes, --auto-symmetry ColumnSym & --cache Stage 2 parallel re-eval |
| 18 (2026-12-10) | `59a5113` | `v0.10.1-rivals-2026-12-10` | 91.4 ms | 111.5 ms | **5180.9 ms** (12/12) | 6.93× | #1/7 | 227.0 MB | 21108.3 ms | 2026-12-10 competition check: ttla v0.10.1 (+AOT 8w cache-line fix) vs Dec 10 HEADs of tlx (-tlc), warpspec, everystate, manyan v0.23.2, irontla v0.17.1, spock v0.15.0, java-tlc |

## Per-Model `tiger-tla` Suite 2 Progression (8w, ms)

| Model | `v0.4.0-baseline` | `wave12-imm-exec` | `wave13-crush-tlanext` | `wave14-imm-ram-disk` | `wave14-final` | `wave15-packed-live-u32-bitset` | `wave16-general-engine` | `wave17-sym-hoist-live-packed` | `wave18-packed-sym-flat-typeok-liveness` | `wave19-threaded-vm-simd-sym-domain-prefetch` | `wave20-superstack-jit-zeromat-bfs` | `wave21-lazy-jit-liveness-tos-cache` | `v0.8.0-rivals-2026-12-08` | `wave22-jit-parallel-record` | `v0.9.0-wave23` | `waves25-28` | `w29-full-gates-aot` | `v0.10.1-rivals-2026-12-10` | Baseline → Latest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` | 435.1 | 326.2 | 245.5 | 238.4 | 255.0 | 313.0 | 402.4 | 281.6 | 408.6 | 600.9 | 400.4 | 196.2 | 229.0 | 357.0 | 295.6 | 318.8 | 268.6 | 427.9 | **1.02×** |
| `Barriers` | 189.4 | 121.5 | 93.9 | 87.0 | 92.5 | 89.5 | 139.4 | 87.5 | 107.5 | 135.2 | 102.6 | 52.0 | 54.9 | 85.5 | 64.8 | 102.8 | 71.8 | 97.7 | **1.94×** |
| `MCVoting` | 156.3 | 102.6 | 85.0 | 167.1 | 77.6 | 70.0 | 84.9 | 60.0 | 68.1 | 103.9 | 88.5 | 43.4 | 48.5 | 73.6 | 63.2 | 67.4 | 78.8 | 86.7 | **1.80×** |
| `MCBinarySearch` | 121.5 | 87.6 | 57.0 | 68.9 | 70.1 | 61.5 | 74.5 | 54.3 | 80.1 | 128.4 | 124.2 | 49.2 | 56.5 | 92.4 | 55.3 | 95.6 | 94.0 | 103.7 | **1.17×** |
| `MCDisruptor_MPMC` | 209.5 | 139.1 | 103.6 | 72.9 | 94.7 | 90.6 | 115.8 | 66.0 | 134.6 | 196.7 | 177.1 | 54.0 | 65.0 | 108.4 | 134.2 | 171.3 | 100.6 | 205.8 | **1.02×** |
| `PaxosCommit` | 2995.5 | 2390.6 | 1820.0 | 1849.5 | 1920.4 | 1648.5 | 2358.8 | 1514.7 | 2355.6 | 2676.7 | 2115.6 | 1052.5 | 1115.7 | 913.1 | 720.6 | 738.7 | 671.6 | 825.2 | **3.63×** |
| `EWD998Small` | 1697.3 | 1414.2 | 1071.7 | 989.9 | 996.6 | 1005.1 | 1059.4 | 720.8 | 1180.8 | 1493.0 | 1024.2 | 489.0 | 712.8 | 1044.3 | 809.4 | 628.8 | 567.4 | 866.8 | **1.96×** |
| `MCbtree` | 2965.0 | 917.4 | 404.6 | 507.4 | 542.1 | 523.0 | 362.3 | 284.3 | 344.2 | 429.7 | 334.0 | 162.7 | 180.5 | 272.0 | 245.9 | 256.5 | 206.1 | 351.7 | **8.43×** |
| `FastPaxos` | 4899.5 | 460.9 | 492.0 | 417.0 | 425.8 | 398.7 | 548.5 | 228.3 | 314.0 | 386.7 | 356.7 | 175.3 | 201.8 | 257.6 | 222.1 | 289.3 | 181.4 | 334.8 | **14.63×** |
| `SpanTree` | 75.5 | 45.8 | 39.2 | 47.3 | 48.9 | 44.3 | 29.8 | 20.8 | 32.9 | 34.9 | 32.6 | 17.1 | 19.5 | 29.1 | 33.5 | 17.6 | 10.7 | 22.6 | **3.34×** |
| `cf1s_folklore` | 8316.4 | 4087.2 | 3219.3 | 3165.7 | 3329.4 | 2074.2 | 3016.9 | 1998.9 | 2760.0 | 3824.0 | 3471.7 | 1466.0 | 1952.4 | 2220.6 | 1036.0 | 807.1 | 576.6 | 1030.9 | **8.07×** |
| `TLCSailfish1` | 13848.6 | 5708.1 | 1821.6 | 1202.7 | 1505.1 | 969.7 | 1000.7 | 767.4 | 1108.7 | 1372.7 | 1308.9 | 662.8 | 715.7 | 855.5 | 804.5 | 737.7 | 636.0 | 827.1 | **16.74×** |

## Latest Same-Machine CPU Leaderboards (`v0.10.1-rivals-2026-12-10` · 2026-12-10T11:08:46Z)

- **Host:** `AMD EPYC` · `8 vCPU` · `15991 MiB RAM` · `Linux 6.8.0-117-generic x86_64`
- **Raw artifact:** `bench/runs/2026-12-10_110846_v0.10.1-rivals-2026-12-10.json`

### Bucket 1B · Immediate CPU — Real-World Throughput (`tlaplus/Examples`, 12 Models, 8 Workers)

Cold-start, zero-cache runs on unmodified `.tla` + `.cfg`. Only checkers passing **12/12** exact Java TLC parity are ranked. This run also enforces all 3 bug gates (`Store`, `DeadlockGate`, `LivenessGate`, from Bucket 1A).

| Rank | Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM (MB) | Notes |
|---:|---|---:|---:|---:|---:|---|
| 1 | **`tiger-tla`** | 12/12 | **5180.9** | 23.44× | 227.0 | all exact + 3/3 bug gates |
| 2 | `tlx-head` | 12/12 | 9547.8 | 11.22× | 679.0 | all exact + 3/3 bug gates |
| 3 | `manyan` | 12/12 | 32642.3 | 7.32× | 638.3 | all exact + 3/3 bug gates |
| 4 | `everystate` | 12/12 | 34902.5 | 4.90× | 1354.2 | all exact + 3/3 bug gates |
| 5 | `fasttlc` | 12/12 | 38481.7 | 4.60× | 1897.2 | all exact + 3/3 bug gates |
| 6 | `taehoon-tlc-rs` | 12/12 | 42996.6 | 5.60× | 1283.1 | all exact + 3/3 bug gates |
| oracle | `java-tlc` | 11/12 | 93223.5* | 1.00× | 1911.0 | reference oracle (cf1s_folklore:timeout) |

**Did Not Qualify — Bucket 1B (Failed Correctness / Completeness Gate):**

| Checker | Passed | Failure Reason |
|---|---:|---|
| `tla-next` | 12/12 | Store:error (rc=1, expected 12) |
| `warpspec-cold` | 10/12 | MCBinarySearch:timeout, TLCSailfish1:timeout |
| `tla-mc` | 10/12 | cf1s_folklore:error, TLCSailfish1:error, DeadlockGate:verdict_mismatch (rc=12, expected 11), LivenessGate:verdict_mismatch (rc=12, expected 13) |
| `irontla` | 9/12 | MCLamportMutex:verdict_mismatch, Barriers:error, MCVoting:error |
| `diodor` | 7/12 | Barriers:error, MCVoting:error, MCBinarySearch:error, EWD998Small:error, cf1s_folklore:timeout |

### Bucket 1A · Immediate CPU — Quick / Startup (5 Models + 3 Bug Gates, 8 Workers)

Cold-start latency on small exhaustive specs. Must pass **5/5** exact parity **and** every bug gate to qualify: `Store` (safety invariant, `rc=12`), `DeadlockGate` (deadlock (no silent `-deadlock`), `rc=11`), `LivenessGate` (temporal PROPERTIES (no silent skip), `rc=13`).

| Rank | Checker | Passed | Total (ms) | Peak RAM (MB) | `Store` | `DeadlockGate` | `LivenessGate` |
|---:|---|---:|---:|---:|---|---|---|
| 1 | **`tiger-tla`** | 5/5 | **91.4** | 17.2 | rc=12 (3.36 ms) | rc=11 (3.41 ms) | rc=13 (3.86 ms) |
| 2 | `fasttlc` | 5/5 | 101.8 | 47.6 | rc=12 (9.51 ms) | rc=11 (13.82 ms) | rc=13 (3.48 ms) |
| 3 | `tlx-head` | 5/5 | 1098.3 | 120.0 | rc=12 (47.05 ms) | rc=11 (51.15 ms) | rc=13 (48.71 ms) |
| 4 | `diodor` | 5/5 | 1116.2 | 49.9 | rc=12 (4.32 ms) | rc=11 (3.9 ms) | rc=13 (3.54 ms) |
| 5 | `everystate` | 5/5 | 1133.9 | 215.0 | rc=12 (11.11 ms) | rc=11 (10.63 ms) | rc=13 (7.72 ms) |
| 6 | `manyan` | 5/5 | 1535.8 | 40.4 | rc=12 (3.34 ms) | rc=11 (2.74 ms) | rc=13 (4.12 ms) |
| 7 | `warpspec-cold` | 5/5 | 3470.7 | 175.3 | rc=12 (7.44 ms) | rc=11 (6.97 ms) | rc=13 (7.59 ms) |
| 8 | `irontla` | 5/5 | 4485.9 | 81.5 | rc=12 (1.36 ms) | rc=11 (1.05 ms) | rc=13 (1.06 ms) |
| 9 | `taehoon-tlc-rs` | 5/5 | 8373.3 | 53.5 | rc=12 (2.73 ms) | rc=11 (2.73 ms) | rc=13 (2.95 ms) |
| oracle | `java-tlc` | 5/5 | 11653.8 | 1121.9 | rc=12 (620.54 ms) | rc=11 (575.8 ms) | rc=13 (689.7 ms) |

**Did Not Qualify — Bucket 1A (Failed Correctness / Bug Gate):**

| Checker | Passed | `Store` | `DeadlockGate` | `LivenessGate` | Failure Reason |
|---|---:|---|---|---|---|
| `tla-next` | 5/5 | FAIL(error, rc=1) | rc=11 (14.85 ms) | rc=13 (15.68 ms) | Store:error (rc=1, expected 12) |
| `tla-mc` | 4/5 | rc=12 (8.12 ms) | FAIL(verdict_mismatch, rc=12) | FAIL(verdict_mismatch, rc=12) | Pipeline36:error, DeadlockGate:verdict_mismatch (rc=12, expected 11), LivenessGate:verdict_mismatch (rc=12, expected 13) |

### Bucket 2A · Warm / AOT-Compiled CPU (Pre-Compiled Spec Cache, 8 Workers)

Execution time **after** an ahead-of-time compile/cache warmup step (excluded from Bucket 1 immediate rankings). Cold compile cost is shown beside warm run time.
`tiger-tla-aot`: Cold = `ttla --aot --no-aot-cache`; Warm = `ttla --aot` against a fresh per-model cache primed by one populate pass. Every run is a new process with an empty visited set.
Strict run: a warm checker that misses any of the 3 bug gates is marked **DNQ**.

| Checker | Suite | Passed | Warm Run (ms) | Cold Compile + Run (ms) | Peak RAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---|
| `tiger-tla-aot` | Examples (12) | 12/12 | 4846.6 | 10832.5 | 227.2 | all exact (warm cache) |
| `warpspec-warm` | Examples (12) | 11/12 | 7306.5 | 17161.9* (10/12: MCBinarySearch:timeout, TLCSailfish1:timeout) | 342.1 | TLCSailfish1:timeout |
| `tiger-tla-aot` | Quick (5) | 5/5 | 125.6 | 894.6 | 19.4 | Gates: Store rc=12 (3.69 ms), DeadlockGate rc=11 (6.26 ms), LivenessGate rc=13 (3.16 ms) |
| `warpspec-warm` | Quick (5) | 5/5 | 365.3 | 3470.7 | 29.5 | Gates: Store rc=12 (7.45 ms), DeadlockGate rc=11 (8.86 ms), LivenessGate rc=13 (8.23 ms) |

### Bucket 5 · Non-TLA+ / Alternative Frontends (Paired vs `spock`, `.spock` vs `.tla`, 8 Workers)

Non-drop-in syntax paired against `tiger-tla` (`--no-cache`). `spock` passed **13/13** models (did not qualify for drop-in TLA+ buckets).

| Model | `tiger-tla` (.tla) | `spock` (.spock) | Ratio (`spock/tiger`) |
|---|---:|---:|---:|
| `MCLamportMutex` | 427.9 ms | 576.0 ms | 1.35× |
| `Barriers` | 97.7 ms | 193.2 ms | 1.98× |
| `MCVoting` | 86.7 ms | 126.8 ms | 1.46× |
| `MCBinarySearch` | 103.7 ms | 215.2 ms | 2.08× |
| `GameOfLife` | 5.1 ms | 457.9 ms | 89.42× |
| `MCDisruptor_MPMC` | 205.8 ms | 303.5 ms | 1.47× |
| `PaxosCommit` | 825.2 ms | 4317.1 ms | 5.23× |
| `EWD998Small` | 866.8 ms | 18347.8 ms | 21.17× |
| `MCbtree` | 351.7 ms | 5614.6 ms | 15.96× |
| `FastPaxos` | 334.8 ms | 4578.1 ms | 13.67× |
| `SpanTree` | 22.6 ms | 141.5 ms | 6.26× |
| `cf1s_folklore` | 1030.9 ms | 4797.8 ms | 4.65× |
| `TLCSailfish1` | 827.1 ms | 4627.8 ms | 5.60× |

### FuzzTLA Differential Conformance (Informational)

Known differential-testing results per checker in this run, from `tlaplus/model-checker-hardening` (FuzzTLA) campaigns and Konnov, *Who Checks the Model Checkers: Hardened Testing of TLA+ Tools*, [arXiv:2612.06013](https://arxiv.org/abs/2612.06013). Verified facts only; `—` means no published result was verified. Does not affect qualification.

| Checker | FuzzTLA Conformance |
|---|---|
| `tiger-tla` | 0 wrong verdicts across 5 local campaigns (2,650+ specs), 725 official conformance cases ([`tools/fuzztla/REPORT.md`](../tools/fuzztla/REPORT.md)), and 974/975 agree / 0 wrong verdicts / 0 crashes on 1,000 upstream FuzzTLA v0.10.1 samples ([PR #479](https://github.com/tlaplus/model-checker-hardening/pull/479)) |
| `java-tlc` | FuzzTLA found 4 defects causing incorrect verdicts in TLC, Aug–Dec 2026 ([arXiv:2612.06013](https://arxiv.org/abs/2612.06013)) |
| `diodor` | — |
| `everystate` | 4 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (closed in v0.4.7, PR #478) |
| `fasttlc` | — |
| `irontla` | — |
| `manyan` | FuzzTLA found 21 issues in Manyan, 1 causing incorrect verdicts ([arXiv:2612.06013](https://arxiv.org/abs/2612.06013)) |
| `taehoon-tlc-rs` | — |
| `tiger-tla-aot` | — |
| `tla-mc` | — |
| `tla-next` | — |
| `tlx-head` | 10 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (6 closed, 4 open at `ca9b3ae`, PR #470) |
| `warpspec-cold` | 8 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (5 closed, 3 open at `e9becb8b`, PR #475) |
| `warpspec-warm` | 8 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (5 closed, 3 open at `e9becb8b`, PR #475) |

## Separate GPU Benchmarks

GPU explicit-state BFS benchmarks (Bucket 3: Apple Silicon Metal / future CUDA & ROCm) are tracked separately in [`bench/GPU_PROGRESSION.md`](GPU_PROGRESSION.md) via `python3 bench/gpu_bench.py`.

## Running the Next Autoresearch Measurement

```sh
# Full same-machine comparison on a fresh 8-vCPU Boat VM (auto-deletes VM on completion):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile core --notes "<what changed>"

# Fast inner loop (tiger-tla + tla-next live anchor on a fresh Boat VM):
python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile anchor --notes "<what changed>"
```

Symbolic / IC3 (Bucket 4A), certified reductions (Bucket 4B) and incremental `--cache` (Bucket 2B) are tracked separately in [`bench/SYMBOLIC_PROGRESSION.md`](SYMBOLIC_PROGRESSION.md) via `python3 bench/symbolic_bench.py`.
