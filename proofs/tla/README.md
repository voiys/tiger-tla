# Concurrency Protocol Proofs (`proofs/tla/`)

Bounded exhaustive TLA+ models for Tiger-TLA's core parallel protocols, checked with `zig-out/bin/ttla`.

All eight specs exhaust cleanly with `status: "ok"` (`exit=0`) and `CHECK_DEADLOCK TRUE`. Negative mutants run in `/tmp/t432-mut`, `/tmp/t434-mut`, `/tmp/t436-1b-fix-mut`, and `/tmp/t437-mut` (deleted after verification) confirm each core invariant catches real concurrency bugs.

## Specs and Verification Results

Commands run from the repo root using `/Users/voiys/Desktop/code/tigerstyle-tla/tiger-tla/zig-out/bin/ttla`:

| Spec | Config | Command | Generated | Distinct | Depth | Exit |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `CompactTableGuard.tla` | `CompactTableGuard.cfg` (`Mode = "fpset"`) | `./zig-out/bin/ttla -json -config proofs/tla/CompactTableGuard.cfg proofs/tla/CompactTableGuard.tla` | 2,530 | 992 | 23 | 0 |
| `CompactTableGuard.tla` | `CompactTableGuardCompact.cfg` (`Mode = "compact"`) | `./zig-out/bin/ttla -json -config proofs/tla/CompactTableGuardCompact.cfg proofs/tla/CompactTableGuard.tla` | 1,962 | 784 | 22 | 0 |
| `SpinBarrier.tla` | `SpinBarrier.cfg` (`Threads = {1,2,3}, Rounds = 3, GenMod = 2`) | `./zig-out/bin/ttla -json -config proofs/tla/SpinBarrier.cfg proofs/tla/SpinBarrier.tla` | 95,596 | 34,500 | 56 | 0 |
| `WorkerPoolChaseLev.tla` | `WorkerPoolChaseLev.cfg` (`Tasks = {1,2}, Cap = 2`) | `./zig-out/bin/ttla -json -config proofs/tla/WorkerPoolChaseLev.cfg proofs/tla/WorkerPoolChaseLev.tla` | 3,695 | 1,874 | 31 | 0 |
| `PortfolioCoord.tla` | `PortfolioCoord.cfg` (`IncludeIc3 = TRUE`) | `./zig-out/bin/ttla -json -config proofs/tla/PortfolioCoord.cfg proofs/tla/PortfolioCoord.tla` | 1,160 | 499 | 10 | 0 |
| `FastFpSet128.tla` | `FastFpSet128.cfg` (`Workers = {1,2}, Lanes = {1,2}, SpecialCap = 2`) | `./zig-out/bin/ttla -json -config proofs/tla/FastFpSet128.cfg proofs/tla/FastFpSet128.tla` | 762,911 | 182,278 | 30 | 0 |
| `ShardedLeafPool.tla` | `ShardedLeafPool.cfg` (`Workers = {1,2}, Keys = {1,2,3,4}, IdxCap = 4, BatchSz = 2, Guard = 6, Limit = 13, InitSize = 6`) | `./zig-out/bin/ttla -json -config proofs/tla/ShardedLeafPool.cfg proofs/tla/ShardedLeafPool.tla` | 44,680 | 23,288 | 35 | 0 |
| `Ufscc.tla` | `Ufscc.cfg` (`Workers = {1,2}, Nodes = {1,2,3,4}, Accepting = {2,4}`) | `./zig-out/bin/ttla -json -config proofs/tla/Ufscc.cfg proofs/tla/Ufscc.tla` | 95,985 | 33,032 | 29 | 0 |
| `UfsccStack.tla` | `UfsccStack.cfg` (`Workers = {1,2}, Nodes = {1,2,3,4}, Accepting = {1}`) | `./zig-out/bin/ttla -json -config proofs/tla/UfsccStack.cfg proofs/tla/UfsccStack.tla` | 344,518 | 163,666 | 39 | 0 |
| `ParallelPackedRollback.tla` | `ParallelPackedRollback.cfg` / `ParallelPackedRollbackFail.cfg` | `./zig-out/bin/ttla suite proofs/tla/suite.json` | 48,159 / 12,175 | 17,164 / 4,632 | 16 / 15 | 0 |
| `PackedSymView.tla` | `PackedSymView.cfg` (+ 5 negative controls, vacuity + 87.2% oracle-only mutation) | `./zig-out/bin/ttla suite proofs/tla/suite.json` | 83 | 68 | 12 | 0 |
| `LivenessCacheProtocol.tla` | `LivenessCacheProtocol.cfg` (+ 4 negative controls, 7 observations) | `./zig-out/bin/ttla suite proofs/tla/suite.json` | 14,912 | 6,833 | 22 | 0 |
| `ScopeMemoAndFilterReuse.tla` | `ScopeMemoAndFilterReuse.cfg` (+ 5 negative controls, vacuity + 81.3% oracle-only mutation) | `./zig-out/bin/ttla suite proofs/tla/suite.json` | 256 | 164 | 20 | 0 |
| `RecordParCommitAndPreserve.tla` | `RecordParCommitAndPreserve.cfg` (+ 4 negative controls, 7 observations) | `./zig-out/bin/ttla suite proofs/tla/suite.json` | 5,966 | 2,732 | 19 | 0 |

## Verified Invariants

### 1. `CompactTableGuard.tla`
Models `src/general_bfs_compact_tbl.zig:352-513` (`CompactIdTable`) and `src/general_bfs_fpset.zig:399,422-578` (`FpSet128`), plus end-of-level `local_atomic_ins` flush (`src/general_bfs_pool.zig:533-538`).
- `TypeOK`
- `NoCapacityOverflow` (`actual_ins <= Limit`, with `.monotonic` modification-order coherence history `mo_vals` / `min_view` starting at `InitSize = Limit - Guard - 1`)
- `CounterNeverExceedsActual` (`atomic_size <= actual_ins`)
- `FlushedAtCommit` (`phase \in {"commit", "done"} => atomic_size = actual_ins`)
- `SingleWinner` (`Cardinality(winners) <= 1`)
- `WinnerIsMinSid` (smallest `sid` wins `commit_slot_parallel`)
- `NoReadDuringClaiming` (in `fpset` mode, no reader inspects `owner_sid` while `ctrl_claiming` is published)

### 2. `SpinBarrier.tla`
Models `src/spin_barrier.zig:27-71` with wrapping generation modulo `GenMod = 2` (forcing two full wraps across `Rounds = 3`) and the `seq_cst` Dekker `waiters`/`generation` park handshake.
- `TypeOK`
- `ArrivedInBounds` (`arrived < N` at `arrived.fetchAdd(1)`)
- `NoDataMismatch` (every peer slot write from round `r` is visible after leaving round `r`)
- `RoundsWithinOne` (no thread lags more than one round behind any peer)
- `CleanFinalState` (when all threads complete: `arrived = 0`, `waiters = 0`, `generation = Rounds % GenMod`, none sleeping)
- `CHECK_DEADLOCK TRUE` (catches lost wakeups)

### 3. `WorkerPoolChaseLev.tla`
Models `GeneralWorkerPool` `thread_gate`/teardown (`src/general_bfs_pool.zig:127-186`) together with a Chase-Lev work-stealing deque reference design under Lê et al. (PPoPP 2013) C11 memory-ordering states (`buf_vis`, `bottom_vis`, `top_hist`, `owner_top_min`).
- `TypeOK`
- `NoTaskWhenCancelled` (`gate = "cancelled" => worker_pc /= "active"`)
- `NoTaskAfterStopping` (`stopping => worker_pc /= "active"`)
- `NoDuplicateDequeue` (`popped \cap stolen = {}` and no duplicate pop/steal)
- `NoUninitializedRead` (thief never reads `EmptySlot` from `buf_vis`)
- `NoLostTask` (when owner and thief are idle, `|popped| + |stolen| + (bottom - top) = |pushed|`)

Note: `src/general_bfs_pool.zig` currently dispatches work via `SpinBarrier` and atomic `next_chunk.fetchAdd(1, .monotonic)` (line 519), not a Chase-Lev deque. The Chase-Lev portion models the target work-stealing protocol and its fence requirements.

### 4. `PortfolioCoord.tla`
Models `RaceCoord` (`src/portfolio_coord.zig:112-249`) and `finish_outcome` (`src/portfolio.zig:326-340`).
- `TypeOK`
- `AtMostOneWinner` (`Cardinality(claims) <= 1`)
- `DoneMatchesWinner` (`done` state matches `winner` after all racers join)
- `CancelledBfsNeverClaimsOk`
- `SoundBfsOk` (`winner = "bfs" /\ winner_status = "ok" => ~has_bug`)
- `SoundIc3Ok` (`winner = "ic3" /\ winner_status = "ok" => winner_symbolic /\ winner_cov_ok /\ ~has_bug`)
- `Ic3NeverClaimsRuntimeError`
- `StopFlagSetAfterBugOrIc3`

### 5. `FastFpSet128.tla`
Models `src/general_bfs_fast_fpset.zig` (`FastFpSet128`): 2-sentinel `0=empty / 1=claiming / >=2=published` 64-bit-only release/acquire publishing for `fp.lo >= 2`, the `.monotonic` coherence capacity guard with `atomic_batch_sz` batching and end-of-worker flush, and the lossless lock-free `fp.lo <= 1` special table (`tag`: `0=empty, 1=claiming, 2=lo=0, 3=lo=1`).
- `TypeOK`
- `NoCapacityOverflow` (`actual_ins <= Limit`)
- `CounterNeverExceedsActual` (`atomic_size <= actual_ins`)
- `FlushedAtDone` (`phase = "done" => atomic_size = actual_ins`)
- `NoTornRead` (no reader reads `hi` while `lo = 1` or before `hi` is stored)
- `NoDuplicateMain` / `NoDuplicateSpecial` (no duplicate `(lo, hi)` across lanes/slots)
- `KeysPresentAtDone` / `NoAliasZeroOne`

### 6. `ShardedLeafPool.tla`
Unified state machine modeling `src/packed_row_leaf_shard.zig`, `src/packed_row_leaf_arena.zig`, and `src/packed_row_leaf.zig` (`ShardedLeafPool` + `ShardedLeafIndex`): per-worker append-only shard slabs (`shard_len` `.release` / `.acquire`), 4-way slot publishing (`0 = empty`, `1 = claiming`, `>= 2 = encoded LeafId`), coupled `.monotonic` coherence capacity guard (`CheckGuard` / `IndexFull` checked strictly before `IndexCas`, `BatchSz = 2` batching, and `EarlyExitFlush` on normal, `IndexFull`, or error exit), `AbortClaim` recovery (`errdefer` restores `1 -> 0` `.release` without bumping `local_ins` or `actual_ins`, then retries or exits via `EarlyExitFlush`), `ObserveClaiming` (real observation of `Claiming` slots verifying `NoReadDuringClaiming` non-vacuously), and both `collide` (`<<1,2>>` vs `<<1,2>>`) and `disjoint` (`<<1,2>>` vs `<<3,4>>`) plans.
- `TypeOK`
- `NoCapacityOverflow` (`actual_ins <= Limit`)
- `CounterNeverExceedsActual` (`atomic_size <= actual_ins`)
- `NoReadDuringClaiming`
- `NoDanglingShardRef` (every published slot points to a released, matching shard entry)
- `UniqueLeafIdPerKey` (no duplicate keys across published slots, even after `AbortClaim`)
- `FlushedAtDone` (`phase = "done" => atomic_size = actual_ins`)
- `CHECK_DEADLOCK TRUE` (catches dropped `1 -> 0` reset on abort)

### 7. `Ufscc.tla`
Models concurrent Bloemen-Laarman-van de Pol UFSCC (`src/liveness_ufscc.zig`, `src/liveness_ufscc_shared.zig`) over overlapping cycles `{1,2,3}` plus non-self-loop singleton tail `4` (`Accepting = {2,4}`): union-find `parent[n] <= n`, cyclic `list_next` claim-bit rings, canonical `min(ra, rb) -> max(ra, rb)` acquisition order, `unvisited -> live -> dead` lifecycle, and non-trivial SCC acceptance gating.
- `TypeOK`
- `ParentAcyclic` (`parent[n] <= n`)
- `DeadClosed` (dead SCC node never links to live node in same SCC)
- `DeadNeverUnites` (no `Unite` merges a dead root)
- `CycleListConsistent` (every published `parent[n] # n` already shares `list_next` cycle)
- `SoundAcceptance` (any accepted SCC is non-trivial and meets `Accepting`)
- `CompleteAtDone` (when all workers finish, true accepting SCC implies `found_acc`)
- `CHECK_DEADLOCK TRUE` (catches unordered lock acquisition)

### 8. `UfsccStack.tla`
Models per-worker DFS stacks (`s_stack`, `r_stack`, `disc`, `local_done`, `unwind_dead`, `trim_r_to_max`, `finish_frame`, `collapse_r_to`, `pick_from_list`) in `src/liveness_ufscc.zig` over a 4-node graph with accepting parent SCC `1` (`1 <-> 1`), DAG edge `1 -> 2`, child cycle `2 <-> 3`, and tail `3 -> 4`.
- `TypeOK`
- `StackDiscAligned` (`s_stack = <<>> => r_stack = <<>>` and `disc[r_top] <= disc[s_top]` whenever `pc[w] = "dfs"`)
- `NoFakeUnion` (never unites across a DAG edge: `SameScc(n, parent[n])`)
- `CompleteAtDone` (when all workers finish, `found_acc` is `TRUE` and every node is `"dead"`)
- `CHECK_DEADLOCK TRUE`

### 9. `ParallelPackedRollback.tla`
Models Gate 0B deterministic parallel packed BFS (`src/general_bfs_ck_par_packed.zig`, `src/general_bfs_ck_par_commit.zig`, `src/general_bfs_worker_packed_succ.zig`, `src/general_bfs_frontier.zig`) with `AtomicLevelSet` minimum-parent ownership, `leaf_grow` retry epochs, `table_full` serial commit fallback, and full-batch discard + serial FIFO replay on competing failures.
- `NoDuplicateWinner`, `CleanCacheAtBatchStart`, `ExactFifoEquivalence`, `CHECK_DEADLOCK TRUE`

### 10. `PackedSymView.tla`
Models packed `SYMMETRY + VIEW` canonicalization (`src/general_bfs_psym_view.zig`, `src/general_bfs_dsym_*.zig`, `src/general_bfs_ck_ckpt_load.zig`), raw bitset word hashing (including zero words), exact-keys checkpoint/recover, variable ordering under `VIEW`, and inverse slot maps against a brute-force reference oracle. Verified with `vacuity: true`, 4 reachability observations, `oracle_only: true` mutation gate (`>= 80%`), and 5 negative controls (`PackedSymViewBug*.cfg`).

### 11. `LivenessCacheProtocol.tla`
Models projected/certified `ENABLED` caching, implied-action `[][A]_v` folding, borrowed CSR refinement, and singleton-SCC WF/SF fairness (`src/general_ir_packed_fold.zig`, `src/pipeline_live_enabled_opt.zig`, `src/liveness_checker.zig`) against an uncached reference oracle. Verified with 7 reachability observations and 4 negative controls (`LivenessCacheProtocol_neg_*.cfg`).

### 12. `ScopeMemoAndFilterReuse.tla`
Models evaluator scope-aware `def_cache`, `op_memo` purity gating, scratch rewind, `Init` filter bitmap reuse, and recursive lazy function `EXCEPT` self-binding (`src/eval_calls_a.zig`, `src/eval_calls_b.zig`, `src/eval_filter_cache.zig`, `src/eval_except_lazy.zig`). Verified with `vacuity: true`, 6 reachability observations, `oracle_only: true` mutation gate (`>= 80%`), and 5 negative controls (`ScopeMemoAndFilterReuse_Hunt*.cfg`).

### 13. `RecordParCommitAndPreserve.tla`
Models packed `record`-mode 3-phase parallel commit (`commit_count_packed_record` -> `scatter_record_chunk` -> `run_commit_scatter_record_edges`), `table_full` serial fallback, failure rollback, and SMT action-preservation gating (`src/general_bfs_ck_par_packed.zig`, `src/general_bfs_ck_par_commit.zig`, `src/general_bfs_smt_preserve.zig`) against a 1-worker FIFO graph+predicate oracle. Verified with 7 reachability observations and 4 negative controls (`RecordParCommitAndPreserve{BadDst,DropEdge,BadPreserve,HuntDup}.cfg`).

## Negative Mutants (All Run in `/tmp/t432-mut`, `/tmp/t434-mut`, `/tmp/t436-1b-fix-mut`, and `/tmp/t437-mut`, Then Deleted)

| Mutant | Change | Exit | Caught By | Generated / Distinct | Depth |
| --- | --- | ---: | --- | ---: | ---: |
| `CT_m1_guard` | `Guard = 2` (undersized guard), `InitSize = 10` | 12 | `NoCapacityOverflow` | 489 / 222 | 9 |
| `CT_m2_winner` | Overwrite `slot_owner` unconditionally (drop `< slot_owner`) | 12 | `WinnerIsMinSid` | 2,407 / 936 | 18 |
| `CT_m3_cas` | Drop `slot_owner = w_sid[w] /\ slot_state = "cur_level"` in `CommitSlot` | 12 | `SingleWinner` | 2,281 / 886 | 17 |
| `CT_m4_claim_race` | Allow `KeyObserveCurLevel` to read while `slot_state = "claiming"` | 12 | `NoReadDuringClaiming` | 13 / 12 | 3 |
| `SB_m1_dekker` | Flip Dekker order in `park` (check `gen` before `waiters++`, unguarded sleep) | 11 | `DEADLOCK` (lost wakeup) | 624 / 360 | 23 |
| `SB_m2_gen_order` | Store `generation` before resetting `arrived` | 12 | `ArrivedInBounds` | 135 / 89 | 12 |
| `WP_m1_pop_fence` | Drop `seq_cst` fence in `OwnerPopFence` (neither flush `bottom_vis` nor `owner_top_min`) | 12 | `NoDuplicateDequeue` | 1,067 / 617 | 20 |
| `WP_m2_push_fence` | Advance `bottom_vis` without publishing `buf_vis` in `OwnerPushPublish` | 12 | `NoUninitializedRead` | 114 / 69 | 9 |
| `WP_m3_cancel` | Ignore `gate = "cancelled"` in `WorkerObserveGate` | 12 | `NoTaskWhenCancelled` | 16 / 14 | 4 |
| `PC_m1_cancel_bfs` | Drop `stop_bfs` check in `try_claim_bfs` (internal racers only) | 0 | *Not violated* — defense-in-depth; see note below | 1,274 / 544 | 10 |
| `PC_m1_ext_cancel` | Same as `PC_m1_cancel_bfs`, plus external `ExtCancel` setting `stop_bfs` without updating `done` | 12 | `CancelledBfsNeverClaimsOk` | 900 / 405 | 6 |
| `PC_m2_no_cas` | Drop `done = "running"` CAS check in `BfsCas` | 12 | `AtMostOneWinner` | 140 / 86 | 4 |
| `PC_m3_ic3_cov` | Drop `/\ cov` from `valid_pass` in `Ic3Validate` | 12 | `SoundIc3Ok` | 482 / 247 | 6 |
| `FF_m1_torn` | Publish `bkt_lo = MainLo` before `MainWriteHi` | 12 | `NoTornRead` | 25 / 24 | 3 |
| `FF_m2_skip_claim` | Skip past `Claiming = 1` in `MainProbe` | 12 | `NoDuplicateMain` | 6,096 / 2,194 | 8 |
| `FF_m3_guard` | `Guard = 2`, `InitSize = 10` | 12 | `NoCapacityOverflow` | 4,990 / 1,827 | 9 |
| `FF_m4_alias` | Map both `lo = 0` and `lo = 1` to `want == 2` | 12 | `KeysPresentAtDone` | 78,578 / 22,632 | 19 |
| `SL_m1_guard` | `Guard = 2`, `InitSize = 10` | 12 | `NoCapacityOverflow` | 35,745 / 19,157 | 29 |
| `SL_m2_skip_abort` | `SkipOnAbort = TRUE` (skip past aborted `0` lane) | 12 | `UniqueLeafIdPerKey` | 18,195 / 10,721 | 19 |
| `SL_m3_publish_early` | `PublishEarly = TRUE` (publish `meta` before `shard_len`) | 12 | `NoDanglingShardRef` | 106 / 82 | 5 |
| `SL_m4_drop_abort` | `DropAbortReset = TRUE` (leave `meta = 1` on abort) | 11 | `DEADLOCK` | 379 / 285 | 7 |
| `SL_m5_claim_read` | `ReadDuringClaim = TRUE` (read payload while `slot_meta = Claiming`) | 12 | `NoReadDuringClaiming` | 106 / 82 | 5 |
| `SL_m6_no_rel` | `UseRelease = FALSE` (drop `.release` on publish) | 12 | `NoDanglingShardRef` | 347 / 267 | 7 |
| `SL_m7_no_exit_flush` | `DropExitFlush = TRUE` (skip `EarlyExitFlush`) | 12 | `FlushedAtDone` | 1,626 / 1,151 | 10 |
| `SL_m8_bump_on_abort` | `BumpOnAbort = TRUE` (bump `local_ins` on `AbortClaim`) | 12 | `CounterNeverExceedsActual` | 216 / 174 | 6 |
| `SL_m9_nonvac` | Add invariant `NeverSawClaiming == ~saw_claiming` | 12 | `NeverSawClaiming` (non-vacuity) | 106 / 82 | 5 |
| `UF_m1_unlock_order` | `OrderedLocks = FALSE` (drop `min/max` ordering) | 11 | `DEADLOCK` | 286 / 128 | 6 |
| `UF_m2_parent_before_splice` | `ParentBeforeSplice = TRUE` (write `parent` before splice) | 12 | `CycleListConsistent` | 268 / 120 | 6 |
| `UF_m3_dead_without_lock` | `DeadWithoutLock = TRUE` (skip claim bit in `MarkDead`) | 12 | `DeadNeverUnites` | 69,156 / 23,836 | 22 |
| `UF_m4_accept_single_no_edge` | `AcceptSingleNoEdge = TRUE` (accept singleton w/o self-loop) | 12 | `SoundAcceptance` | 180 / 75 | 5 |
| `US_m5_unwind_r_before_s` | `UnwindRBeforeS = TRUE` (pop dead `r_stack` before `s_stack`) | 12 | `StackDiscAligned` | 12,832 / 7,763 | 14 |
| `US_m6_single_r_pop` | `SingleRPop = TRUE` (skip dup-root drain + single pop on `.dead`) | 12 | `StackDiscAligned` | 943 / 526 | 7 |

Note on `PC_m1_cancel_bfs`: both `try_claim_bug` and `try_claim_ic3` win `done.cmpxchgStrong` *before* calling `signal_stop_bfs()`. Therefore, against those two racers alone, removing `if (cancelled and res.status == .ok)` from `try_claim_bfs` still cannot produce a cancelled `.ok` winner. The check in `src/portfolio_coord.zig:175-182` acts as defense-in-depth against any external canceller setting `stop_bfs` without first transitioning `done` (verified by `PC_m1_ext_cancel`).

## Non-Claims (What Is NOT Modeled)

- **Full C11 / ARM / POWER axiomatic memory model:** `.monotonic` coherence is modeled via explicit value-history sets (`mo_vals` / `min_view`, `top_hist` / `owner_top_min`) and store-visibility variables (`buf_vis`, `bottom_vis`), not the full C11 `hb`/`mo`/`rf` axiomatic semantics. Hardware-specific thin-air values and non-multi-copy-atomic store buffering beyond the modeled buffers are out of scope.
- **Unbounded parameter scaling:** Constants are scaled down (`Workers = {1,2}`, `BatchSz = 2`, `Threads = {1,2,3}`, `Tasks = {1,2}`, `Cap = 2`, `GenMod = 2`). These proofs do not cover 32-bit overflow arithmetic bugs beyond `GenMod = 2` wrap-around, hash-collision clustering, or probe-length exhaustion in `CompactIdTable` / `FpSet128`.
- **Single-threaded / `wasm32` / `freestanding` fallbacks:** `SpinBarrier.wait` no-op paths and `CompactIdTable` `!can_atomic64` non-atomic paths are not modeled.
- **Table growth, migration, and `strip_or_rebuild`:** `grow_hash`, `FpSet128.grow`, `migrate_to_fps`, and `atomic_lookup` spin/retry paths during concurrent resizing are not modeled (they run behind barriers in production).
- **Dynamic Chase-Lev resize & multiple thieves:** `WorkerPoolChaseLev.tla` models a fixed-capacity ring (`Cap = 2`) with one owner and one thief; dynamic array growth (`grow()`) and ABA on retired backing arrays are not modeled.
- **Multiple concurrent hunters / OOM error paths / `try_claim_bug` status filtering:** `PortfolioCoord.tla` models one hunter, one BFS racer, and one IC3 racer. It does not model `spawn_best_effort` OOM recovery, multiple hunters racing each other, or callers passing non-bug error statuses (e.g., `.runtime_error`) to `try_claim_bug` (which only asserts `res.status != .ok` rather than using the `valid_bug` switch in `try_claim_ic3`).
- **OS kernel futex internals:** `futexWaitUncancelable` and `futexWake` are modeled as atomic value-compare-and-sleep / wake-all transitions; spurious wakeups are not explicitly forced (though `ParkWake` already covers early wakeup via the `while` recheck loop).
