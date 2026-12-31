---- MODULE ParallelPackedRollback ----
\* Models Gate 0B deterministic parallel packed BFS & full-batch rollback:
\* - src/general_bfs_ck_par_packed.zig:94-136,260-290,540-590
\* - src/general_bfs_ck_par_commit.zig:313-342,616-649
\* - src/general_bfs_worker_packed.zig:193-218,449-535
\* - src/general_bfs_worker_packed_succ.zig:181-250
\* - src/general_bfs_frontier.zig:510-615 (AtomicLevelSet)
\* - src/general_bfs_pool.zig:274-360,468-560
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Workers,          \* e.g. {1, 2}
    NumParents,       \* e.g. 4 (parents 1..NumParents)
    InjectFail,       \* TRUE: p=2 fails inv=1 and p=4 fails eval_err=2 (competing failures)
    EnableViewAlias,  \* TRUE: p=1 -> (fp=1, ok), p=3 -> (fp=1, err=1) sharing projected VIEW fp
    AllowLeafGrow,    \* TRUE: worker may trigger leaf_grow_flag mid-batch
    AllowOverflow     \* TRUE: AtomicLevelSet.reserve may hit max_probe overflow

NoParent == NumParents + 1
NoSlot == 0
MaxRetries == 1

\* Each parent p \in 1..NumParents has a 2-element sequence of successor outcomes
\* [fp |-> 1..3, err |-> 0..2] (0=ok, 1=inv, 2=eval_err)
SuccsOf(p) ==
    CASE p = 1 -> <<[fp |-> 1, err |-> 0], [fp |-> 2, err |-> 0]>>
      [] p = 2 -> IF InjectFail
                  THEN <<[fp |-> 2, err |-> 0], [fp |-> 3, err |-> 1]>>
                  ELSE <<[fp |-> 2, err |-> 0], [fp |-> 2, err |-> 0]>>
      [] p = 3 -> IF EnableViewAlias
                  THEN <<[fp |-> 1, err |-> 1], [fp |-> 1, err |-> 1]>>
                  ELSE <<[fp |-> 1, err |-> 0], [fp |-> 1, err |-> 0]>>
      [] OTHER -> IF InjectFail
                  THEN <<[fp |-> 3, err |-> 2], [fp |-> 3, err |-> 2]>>
                  ELSE <<[fp |-> 3, err |-> 0], [fp |-> 3, err |-> 0]>>

\* ---- Deterministic 1-worker FIFO reference oracle (Java TLC / serial packed) ----
RECURSIVE RefStep(_, _, _, _)
RefStep(p, idx, seen, order) ==
    IF p > NumParents THEN
        [verdict |-> "ok", fail_p |-> 0, fail_err |-> 0, seen |-> seen, order |-> order]
    ELSE IF idx > Len(SuccsOf(p)) THEN
        RefStep(p + 1, 1, seen, order)
    ELSE
        LET s == SuccsOf(p)[idx]
        IN IF s.fp \in seen THEN
               RefStep(p, idx + 1, seen, order)
           ELSE IF s.err /= 0 THEN
               [verdict |-> "fail", fail_p |-> p, fail_err |-> s.err, seen |-> seen, order |-> order]
           ELSE
               RefStep(p, idx + 1, seen \cup {s.fp}, Append(order, <<p, s.fp>>))

RefOracle == RefStep(1, 1, {}, <<>>)

VARIABLES
    phase,            \* "expand" | "commit_par" | "commit_ser" | "replay" | "done"
    next_p,           \* next_chunk counter: 1..NumParents+1 (chunk_size = 1)
    min_fail,         \* atomic min_fail_parent (NoParent = none)
    leaf_grow,        \* atomic leaf_grow_flag
    retries,          \* retry counter bounded by MaxRetries
    lset_owner,       \* [fp \in 1..3 |-> owner sid or NoParent] (AtomicLevelSet)
    lset_epoch,       \* AtomicLevelSet.epoch
    fast_fps,         \* committed FastFpSet128
    next_frontier,    \* committed FIFO sequence of <<owner_p, fp>>
    w_pc,             \* [w \in Workers |-> "idle" | "run" | "done"]
    w_cur_p,          \* current parent sid worker w is expanding
    w_idx,            \* next successor index in SuccsOf(w_cur_p)
    w_seen_cache,     \* [w \in Workers |-> SUBSET (1..3)] (seen_fp_cache)
    w_staged,         \* [w \in Workers |-> Seq of [p, fp, slot]]
    w_table_full,     \* [w \in Workers |-> BOOLEAN] (had_table_full)
    replay_p,         \* serial replay cursor
    replay_idx,       \* serial replay successor cursor
    verdict,          \* "none" | "ok" | "fail"
    fail_p,           \* failing parent sid (0 if ok)
    fail_err,         \* failing error kind (0 if ok)
    dup_placed        \* TRUE if place_winner ever writes an already-present fp

vars == <<phase, next_p, min_fail, leaf_grow, retries, lset_owner, lset_epoch,
          fast_fps, next_frontier, w_pc, w_cur_p, w_idx, w_seen_cache,
          w_staged, w_table_full, replay_p, replay_idx, verdict, fail_p,
          fail_err, dup_placed>>

Init ==
    /\ phase = "expand"
    /\ next_p = 1
    /\ min_fail = NoParent
    /\ leaf_grow = FALSE
    /\ retries = 0
    /\ lset_owner = [fp \in 1..3 |-> NoParent]
    /\ lset_epoch = 1
    /\ fast_fps = {}
    /\ next_frontier = <<>>
    /\ w_pc = [w \in Workers |-> "idle"]
    /\ w_cur_p = [w \in Workers |-> 0]
    /\ w_idx = [w \in Workers |-> 1]
    /\ w_seen_cache = [w \in Workers |-> {}]
    /\ w_staged = [w \in Workers |-> <<>>]
    /\ w_table_full = [w \in Workers |-> FALSE]
    /\ replay_p = 1
    /\ replay_idx = 1
    /\ verdict = "none"
    /\ fail_p = 0
    /\ fail_err = 0
    /\ dup_placed = FALSE

\* Worker fetches next chunk (src/general_bfs_pool.zig:535-545)
FetchParent(w) ==
    /\ phase = "expand"
    /\ w_pc[w] = "idle"
    /\ IF leaf_grow \/ next_p > NumParents \/ next_p >= min_fail THEN
           /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
           /\ UNCHANGED <<next_p, w_cur_p, w_idx>>
       ELSE
           /\ w_cur_p' = [w_cur_p EXCEPT ![w] = next_p]
           /\ w_idx' = [w_idx EXCEPT ![w] = 1]
           /\ next_p' = next_p + 1
           /\ w_pc' = [w_pc EXCEPT ![w] = "run"]
    /\ UNCHANGED <<phase, min_fail, leaf_grow, retries, lset_owner, lset_epoch,
                   fast_fps, next_frontier, w_seen_cache, w_staged,
                   w_table_full, replay_p, replay_idx, verdict, fail_p,
                   fail_err, dup_placed>>

\* Worker finishes all successors of its current parent
FinishParent(w) ==
    /\ phase = "expand"
    /\ w_pc[w] = "run"
    /\ w_idx[w] > Len(SuccsOf(w_cur_p[w]))
    /\ w_pc' = [w_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<phase, next_p, min_fail, leaf_grow, retries, lset_owner,
                   lset_epoch, fast_fps, next_frontier, w_cur_p, w_idx,
                   w_seen_cache, w_staged, w_table_full, replay_p, replay_idx,
                   verdict, fail_p, fail_err, dup_placed>>

\* Worker steps one successor (src/general_bfs_worker_packed_succ.zig:181-212)
\* Parameter `overflow` models AtomicLevelSet probe overflow (src/general_bfs_frontier.zig:600)
StepSucc(w, overflow) ==
    /\ phase = "expand"
    /\ w_pc[w] = "run"
    /\ w_idx[w] <= Len(SuccsOf(w_cur_p[w]))
    /\ (~overflow \/ AllowOverflow)
    /\ LET p == w_cur_p[w]
           s == SuccsOf(p)[w_idx[w]]
           fp == s.fp
       IN IF leaf_grow \/ p >= min_fail THEN
              /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
              /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner,
                             lset_epoch, fast_fps, next_frontier, w_cur_p,
                             w_idx, w_seen_cache, w_staged, w_table_full>>
          ELSE IF fp \in w_seen_cache[w] THEN
              \* src/general_bfs_worker_packed.zig:461 -> process_succ_packed:232
              /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
              /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner,
                             lset_epoch, fast_fps, next_frontier, w_pc, w_cur_p,
                             w_seen_cache, w_staged, w_table_full>>
          ELSE IF fp \in fast_fps THEN
              \* src/general_bfs_worker_packed_succ.zig:186-188
              /\ w_seen_cache' = [w_seen_cache EXCEPT ![w] = @ \cup {fp}]
              /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
              /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner,
                             lset_epoch, fast_fps, next_frontier, w_pc, w_cur_p,
                             w_staged, w_table_full>>
          ELSE
              \* AtomicLevelSet.reserve(fp, p)
              LET need_stage == overflow \/ (p < lset_owner[fp])
                  new_owner  == IF overflow THEN lset_owner[fp]
                                ELSE IF p < lset_owner[fp] THEN p
                                ELSE lset_owner[fp]
                  slot_val   == IF overflow THEN NoSlot ELSE fp
              IN IF need_stage /\ s.err /= 0 THEN
                     \* Predicate failed: src/general_bfs_pool.zig:511
                     /\ lset_owner' = [lset_owner EXCEPT ![fp] = new_owner]
                     /\ min_fail' = IF p < min_fail THEN p ELSE min_fail
                     /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
                     /\ UNCHANGED <<next_p, leaf_grow, retries, lset_epoch,
                                    fast_fps, next_frontier, w_cur_p, w_idx,
                                    w_seen_cache, w_staged, w_table_full>>
                 ELSE
                     /\ lset_owner' = [lset_owner EXCEPT ![fp] = new_owner]
                     /\ w_seen_cache' = [w_seen_cache EXCEPT ![w] = @ \cup {fp}]
                     /\ w_table_full' = [w_table_full EXCEPT ![w] = @ \/ overflow]
                     /\ w_staged' = IF need_stage
                                    THEN [w_staged EXCEPT ![w] =
                                            Append(@, [p |-> p, fp |-> fp, slot |-> slot_val])]
                                    ELSE w_staged
                     /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
                     /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries,
                                    lset_epoch, fast_fps, next_frontier, w_pc, w_cur_p>>
    /\ UNCHANGED <<phase, replay_p, replay_idx, verdict, fail_p, fail_err, dup_placed>>

\* Worker hits sharded leaf index full during stage_packed_succ (src/general_bfs_pool.zig:493)
TriggerLeafGrow(w) ==
    /\ AllowLeafGrow
    /\ retries < MaxRetries
    /\ phase = "expand"
    /\ w_pc[w] = "run"
    /\ ~leaf_grow
    /\ leaf_grow' = TRUE
    /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, next_p, min_fail, retries, lset_owner, lset_epoch,
                   fast_fps, next_frontier, w_cur_p, w_idx, w_seen_cache,
                   w_staged, w_table_full, replay_p, replay_idx, verdict,
                   fail_p, fail_err, dup_placed>>

\* Barrier join after all workers finish (src/general_bfs_ck_par_packed.zig:115-134,260-272)
BarrierJoin ==
    /\ phase = "expand"
    /\ \A w \in Workers : w_pc[w] = "done"
    /\ IF leaf_grow THEN
           \* handle_leaf_grow_retry -> discard_batch -> retry (ck_par_commit.zig:616)
           /\ phase' = "expand"
           /\ next_p' = 1
           /\ min_fail' = NoParent
           /\ leaf_grow' = FALSE
           /\ retries' = retries + 1
           /\ lset_owner' = [fp \in 1..3 |-> NoParent]
           /\ lset_epoch' = lset_epoch + 1
           /\ w_pc' = [w \in Workers |-> "idle"]
           /\ w_cur_p' = [w \in Workers |-> 0]
           /\ w_idx' = [w \in Workers |-> 1]
           /\ w_staged' = [w \in Workers |-> <<>>]
           /\ w_table_full' = [w \in Workers |-> FALSE]
           /\ w_seen_cache' = [w \in Workers |-> {}]
           /\ UNCHANGED <<fast_fps, next_frontier, replay_p, replay_idx,
                          verdict, fail_p, fail_err, dup_placed>>
       ELSE IF min_fail /= NoParent THEN
           \* replay_batch -> discard_batch -> serial FIFO replay (ck_par_commit.zig:313)
           /\ phase' = "replay"
           /\ lset_owner' = [fp \in 1..3 |-> NoParent]
           /\ w_staged' = [w \in Workers |-> <<>>]
           /\ w_seen_cache' = [w \in Workers |-> {}]
           /\ replay_p' = 1
           /\ replay_idx' = 1
           /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_epoch,
                          fast_fps, next_frontier, w_pc, w_cur_p, w_idx,
                          w_table_full, verdict, fail_p, fail_err, dup_placed>>
       ELSE IF \E w \in Workers : w_table_full[w] THEN
           \* serial fallback commit_chunks_packed (ck_par_packed.zig:367)
           /\ phase' = "commit_ser"
           /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner,
                          lset_epoch, fast_fps, next_frontier, w_pc, w_cur_p,
                          w_idx, w_seen_cache, w_staged, w_table_full,
                          replay_p, replay_idx, verdict, fail_p, fail_err, dup_placed>>
       ELSE
           \* parallel commit_chunks_packed_parallel (ck_par_packed.zig:540)
           /\ phase' = "commit_par"
           /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner,
                          lset_epoch, fast_fps, next_frontier, w_pc, w_cur_p,
                          w_idx, w_seen_cache, w_staged, w_table_full,
                          replay_p, replay_idx, verdict, fail_p, fail_err, dup_placed>>

\* All staged records across workers for parent p in order
StagedForParent(p) ==
    LET ChooseW == CHOOSE w \in Workers :
            (\E i \in 1..Len(w_staged[w]) : w_staged[w][i].p = p)
            \/ (\A w2 \in Workers : ~\E i \in 1..Len(w_staged[w2]) : w_staged[w2][i].p = p)
    IN SelectSeq(w_staged[ChooseW], LAMBDA r : r.p = p)

\* Parallel commit: filter by lset_owner[r.slot] == r.p, scatter in parent FIFO order
RECURSIVE ParCommitParent(_, _, _, _, _)
ParCommitParent(p, idx, fps, ord, dup) ==
    IF p > NumParents THEN
        [fps |-> fps, ord |-> ord, dup |-> dup]
    ELSE
        LET seq == StagedForParent(p)
        IN IF idx > Len(seq) THEN
               ParCommitParent(p + 1, 1, fps, ord, dup)
           ELSE
               LET r == seq[idx]
                   won == (r.slot /= NoSlot) /\ (lset_owner[r.slot] = r.p)
               IN IF won THEN
                      ParCommitParent(p, idx + 1, fps \cup {r.fp},
                                      Append(ord, <<r.p, r.fp>>),
                                      dup \/ (r.fp \in fps))
                  ELSE
                      ParCommitParent(p, idx + 1, fps, ord, dup)

DoCommitPar ==
    /\ phase = "commit_par"
    /\ LET res == ParCommitParent(1, 1, fast_fps, next_frontier, dup_placed)
       IN /\ fast_fps' = res.fps
          /\ next_frontier' = res.ord
          /\ dup_placed' = res.dup
          /\ verdict' = "ok"
          /\ phase' = "done"
    /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner, lset_epoch,
                   w_pc, w_cur_p, w_idx, w_seen_cache, w_staged, w_table_full,
                   replay_p, replay_idx, fail_p, fail_err>>

\* Serial fallback commit: fast_fps.put in parent FIFO order (ck_par_packed.zig:313)
RECURSIVE SerCommitParent(_, _, _, _)
SerCommitParent(p, idx, fps, ord) ==
    IF p > NumParents THEN
        [fps |-> fps, ord |-> ord]
    ELSE
        LET seq == StagedForParent(p)
        IN IF idx > Len(seq) THEN
               SerCommitParent(p + 1, 1, fps, ord)
           ELSE
               LET r == seq[idx]
               IN IF r.fp \in fps THEN
                      SerCommitParent(p, idx + 1, fps, ord)
                  ELSE
                      SerCommitParent(p, idx + 1, fps \cup {r.fp},
                                      Append(ord, <<r.p, r.fp>>))

DoCommitSer ==
    /\ phase = "commit_ser"
    /\ LET res == SerCommitParent(1, 1, fast_fps, next_frontier)
       IN /\ fast_fps' = res.fps
          /\ next_frontier' = res.ord
          /\ verdict' = "ok"
          /\ phase' = "done"
    /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner, lset_epoch,
                   w_pc, w_cur_p, w_idx, w_seen_cache, w_staged, w_table_full,
                   replay_p, replay_idx, fail_p, fail_err, dup_placed>>

\* Deterministic serial FIFO replay from batch start (ck_par_commit.zig:326-330)
DoReplayStep ==
    /\ phase = "replay"
    /\ IF replay_p > NumParents THEN
           /\ verdict' = "ok"
           /\ phase' = "done"
           /\ UNCHANGED <<fast_fps, next_frontier, replay_p, replay_idx, fail_p, fail_err>>
       ELSE IF replay_idx > Len(SuccsOf(replay_p)) THEN
           /\ replay_p' = replay_p + 1
           /\ replay_idx' = 1
           /\ UNCHANGED <<phase, fast_fps, next_frontier, verdict, fail_p, fail_err>>
       ELSE
           LET s == SuccsOf(replay_p)[replay_idx]
           IN IF s.fp \in fast_fps THEN
                  /\ replay_idx' = replay_idx + 1
                  /\ UNCHANGED <<phase, fast_fps, next_frontier, replay_p,
                                 verdict, fail_p, fail_err>>
              ELSE IF s.err /= 0 THEN
                  /\ verdict' = "fail"
                  /\ fail_p' = replay_p
                  /\ fail_err' = s.err
                  /\ phase' = "done"
                  /\ UNCHANGED <<fast_fps, next_frontier, replay_p, replay_idx>>
              ELSE
                  /\ fast_fps' = fast_fps \cup {s.fp}
                  /\ next_frontier' = Append(next_frontier, <<replay_p, s.fp>>)
                  /\ replay_idx' = replay_idx + 1
                  /\ UNCHANGED <<phase, replay_p, verdict, fail_p, fail_err>>
    /\ UNCHANGED <<next_p, min_fail, leaf_grow, retries, lset_owner, lset_epoch,
                   w_pc, w_cur_p, w_idx, w_seen_cache, w_staged, w_table_full,
                   dup_placed>>

DoneStutter ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ (\E w \in Workers : FetchParent(w) \/ FinishParent(w) \/ TriggerLeafGrow(w)
                           \/ StepSucc(w, FALSE) \/ StepSucc(w, TRUE))
    \/ BarrierJoin
    \/ DoCommitPar
    \/ DoCommitSer
    \/ DoReplayStep
    \/ DoneStutter

\* ---- Invariants ----
TypeOK ==
    /\ phase \in {"expand", "commit_par", "commit_ser", "replay", "done"}
    /\ next_p \in 1..(NumParents + 1)
    /\ min_fail \in 1..NoParent
    /\ leaf_grow \in BOOLEAN
    /\ retries \in 0..MaxRetries
    /\ fast_fps \subseteq (1..3)
    /\ verdict \in {"none", "ok", "fail"}
    /\ dup_placed \in BOOLEAN

\* No duplicate fingerprint ever written by place_winner during parallel scatter
NoDuplicateWinner == ~dup_placed

\* After leaf_grow retry starts a fresh epoch, seen_fp_cache never holds uncommitted fps
CleanCacheAtBatchStart ==
    (phase = "expand" /\ next_p = 1 /\ \A w \in Workers : w_pc[w] = "idle")
        => \A w \in Workers : w_seen_cache[w] \subseteq fast_fps

\* Exact 1w FIFO equivalence upon completion
ExactFifoEquivalence ==
    phase = "done" =>
        /\ verdict = RefOracle.verdict
        /\ fail_p = RefOracle.fail_p
        /\ fail_err = RefOracle.fail_err
        /\ fast_fps = RefOracle.seen
        /\ next_frontier = RefOracle.order

\* Positive observations for ttla quality
ReachedDone == phase = "done"
ReachedCommitPar == phase = "commit_par"
ReachedCommitSer == phase = "commit_ser"
ReachedReplay == phase = "replay"
====
