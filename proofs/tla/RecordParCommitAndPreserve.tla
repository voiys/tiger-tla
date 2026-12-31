---- MODULE RecordParCommitAndPreserve ----
\* Models packed `record`-mode parallel state+edge commit and SMT action-preservation gating
\* against an exact 1-worker serial FIFO graph + predicate oracle:
\* - src/general_bfs_ck_par_packed.zig:426-449,519-555 (commit_chunks_packed_record_parallel)
\* - src/general_bfs_pool.zig:254-305,397-465,468-560 (count, scatter_record_chunk, scatter_record_edges)
\* - src/general_bfs_worker_packed.zig:575-650 (stage_packed_edge_only, finish_atomic_succ_packed)
\* - src/general_bfs_fpset.zig:476-615 (atomic_insert_level, commit_slot_parallel, strip_uncommitted)
\* - src/general_bfs_ck_par_commit.zig:40-135,313-342,630-649 (commit_chunks_packed_record, replay_batch)
\* - src/general_bfs_smt_preserve.zig:31-35,127-167,254-312 (mask, query, audit)
\* - src/general_bfs_seval_packed.zig:68-105 (first_false_packed_idx)
\* - src/general_bfs_worker_packed_succ.zig:320-355 (check_succ_preds_packed)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Workers,              \* e.g. {1, 2}
    NumParents,           \* e.g. 3 (level-0 committed states 1..NumParents)
    AllowTableFull,       \* TRUE: atomic_insert_level may return .table_full -> serial fallback
    FaultBadDst,          \* Negative control: corrupt afps.ids[ps.fp_slot] lookup on edge scatter
    FaultDropEdge,        \* Negative control: drop edge_only (row_start = invalid) staged entries
    FaultUnsoundPreserve  \* Negative control: SMT skips inv=1 even though action 1 violates inv=1

NoParent == NumParents + 1
NoSlot == 0
NoId == 0
StateBase == NumParents + 1
OldFps == 1..NumParents
NewFps == (NumParents + 1)..(NumParents + 2)
AllFps == 1..(NumParents + 2)

\* SMT preservation certificate table (general_bfs_smt_preserve.zig:31-35):
\* Action 1 is certified to preserve inv 1, NOT inv 2. Action 2 is unaudited.
SmtPreserves(ai, inv) == ai = 1 /\ inv = 1

\* Successor transition outcomes for each level-0 parent p \in 1..NumParents:
\* Each entry is [fp \in AllFps, ai \in 1..2, inv1 \in BOOLEAN, inv2 \in BOOLEAN].
\* - p=1 emits new fp=4 twice (ai=1, ai=2): exercises same-parent dedup & table_full dup hazard.
\* - p=2 emits old-level back-edge fp=1 and new fp=5 (ai=1): exercises packed_old_edges,
\*   SMT preservation of inv1 (or unsound skip when FaultUnsoundPreserve=TRUE), and inv2 failure
\*   when fail_mode=TRUE.
\* - p=3 emits new fp=4 (ai=1) and new fp=5 (ai=2): races with p=1 on fp=4 and p=2 on fp=5,
\*   exercising both owner takeover (need_stage=TRUE) and edge_only (row_start=invalid).
SuccsOf(p, fail_mode) ==
    CASE p = 1 ->
            <<[fp |-> 4, ai |-> 1, inv1 |-> TRUE, inv2 |-> TRUE],
              [fp |-> 4, ai |-> 2, inv1 |-> TRUE, inv2 |-> TRUE]>>
      [] p = 2 ->
            <<[fp |-> 1, ai |-> 2, inv1 |-> TRUE, inv2 |-> TRUE],
              [fp |-> 5, ai |-> 1,
               inv1 |-> IF FaultUnsoundPreserve THEN FALSE ELSE TRUE,
               inv2 |-> IF fail_mode THEN FALSE ELSE TRUE]>>
      [] OTHER ->
            <<[fp |-> 4, ai |-> 1, inv1 |-> TRUE, inv2 |-> TRUE],
              [fp |-> 5, ai |-> 2, inv1 |-> TRUE, inv2 |-> TRUE]>>

\* Full predicate check (exact oracle evaluates ALL invariants without skipping)
OracleFirstFailInv(s) ==
    IF ~s.inv1 THEN 1
    ELSE IF ~s.inv2 THEN 2
    ELSE 0

\* Preservation-gated predicate check (general_bfs_seval_packed.zig:68-85)
\* Skips inv k iff parent_verified /\ SmtPreserves(s.ai, k).
GatedFirstFailInv(s, parent_verified) ==
    IF ~(parent_verified /\ SmtPreserves(s.ai, 1)) /\ ~s.inv1 THEN 1
    ELSE IF ~(parent_verified /\ SmtPreserves(s.ai, 2)) /\ ~s.inv2 THEN 2
    ELSE 0

\* ---- Exact 1-worker serial FIFO graph + predicate reference oracle ----
RECURSIVE RefStep(_, _, _, _, _, _, _)
RefStep(fail_mode, p, idx, ids, ord, edges, next_id) ==
    IF p > NumParents THEN
        [verdict |-> "ok", fail_p |-> 0, fail_inv |-> 0,
         ids |-> ids, ord |-> ord, edges |-> edges]
    ELSE IF idx > Len(SuccsOf(p, fail_mode)) THEN
        RefStep(fail_mode, p + 1, 1, ids, ord, edges, next_id)
    ELSE
        LET s == SuccsOf(p, fail_mode)[idx]
            known == ids[s.fp] /= NoId
        IN IF known THEN
               \* Already seen (old level or earlier in this level): record edge, skip invariants
               RefStep(fail_mode, p, idx + 1, ids, ord,
                       edges \cup {<<p, ids[s.fp]>>}, next_id)
           ELSE
               LET finv == OracleFirstFailInv(s)
               IN IF finv /= 0 THEN
                      [verdict |-> "fail", fail_p |-> p, fail_inv |-> finv,
                       ids |-> ids, ord |-> ord, edges |-> edges]
                  ELSE
                      RefStep(fail_mode, p, idx + 1,
                              [ids EXCEPT ![s.fp] = next_id],
                              Append(ord, <<p, s.fp, next_id>>),
                              edges \cup {<<p, next_id>>},
                              next_id + 1)

InitIds == [fp \in AllFps |-> IF fp \in OldFps THEN fp ELSE NoId]

RefOracle(fail_mode) == RefStep(fail_mode, 1, 1, InitIds, <<>>, {}, StateBase)

VARIABLES
    fail_mode,         \* BOOLEAN: nondeterministically chosen in Init (exercises both ok & fail paths)
    phase,             \* "expand" | "commit_count" | "scatter_states" | "scatter_edges"
                       \* | "commit_ser" | "replay" | "done"
    commit_path,       \* "none" | "par" | "ser" | "replay"
    next_p,            \* next_chunk counter: 1..NumParents+1
    min_fail,          \* atomic min_fail_parent (NoParent = none)
    \* Atomic FpSet128 state (general_bfs_fpset.zig:106-116)
    afps_ctrl,         \* [fp \in AllFps |-> "empty" | "cur" | "old"]
    afps_owner,        \* [fp \in AllFps |-> 1..NoParent] (owner_sids)
    afps_ids,          \* [fp \in AllFps |-> 0..(StateBase+2)] (ids)
    \* Per-worker buffers (general_bfs_worker.zig)
    w_pc,              \* [w \in Workers |-> "idle" | "run" | "done"]
    w_cur_p,           \* [w \in Workers |-> 0..NumParents]
    w_idx,             \* [w \in Workers |-> 1..3]
    w_old_edges,       \* [w \in Workers |-> Seq of [p, to]]
    w_staged,          \* [w \in Workers |-> Seq of [p, fp, slot, has_row, won]]
    w_table_full,      \* [w \in Workers |-> BOOLEAN]
    \* Parallel commit metadata (ChunkMeta prefix sums)
    chunk_dst_off,     \* [p \in 1..NumParents |-> Nat]
    total_won,         \* total winning new states in batch
    \* Committed graph & state store
    next_states,       \* Seq of <<owner_p, fp, new_id>>
    edge_set,          \* Set of <<from_id, to_id>>
    dup_edge_written,  \* TRUE if any parent emits duplicate <<from, to>> edge
    dup_winner,        \* TRUE if scatter_record_chunk ever claims same fp twice
    bad_dst_seen,      \* TRUE if scatter_record_edges reads dst_id < StateBase for new-level edge
    preserve_skipped,  \* TRUE once SMT preservation skipped inv=1 on a verified parent
    \* Serial replay cursor & final verdict
    replay_p,
    replay_idx,
    verdict,           \* "none" | "ok" | "fail"
    fail_p,
    fail_inv

vars == <<fail_mode, phase, commit_path, next_p, min_fail,
          afps_ctrl, afps_owner, afps_ids,
          w_pc, w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
          chunk_dst_off, total_won, next_states, edge_set,
          dup_edge_written, dup_winner, bad_dst_seen, preserve_skipped,
          replay_p, replay_idx, verdict, fail_p, fail_inv>>

Init ==
    /\ fail_mode \in {FALSE, TRUE}
    /\ phase = "expand"
    /\ commit_path = "none"
    /\ next_p = 1
    /\ min_fail = NoParent
    /\ afps_ctrl = [fp \in AllFps |-> IF fp \in OldFps THEN "old" ELSE "empty"]
    /\ afps_owner = [fp \in AllFps |-> NoParent]
    /\ afps_ids = InitIds
    /\ w_pc = [w \in Workers |-> "idle"]
    /\ w_cur_p = [w \in Workers |-> 0]
    /\ w_idx = [w \in Workers |-> 1]
    /\ w_old_edges = [w \in Workers |-> <<>>]
    /\ w_staged = [w \in Workers |-> <<>>]
    /\ w_table_full = [w \in Workers |-> FALSE]
    /\ chunk_dst_off = [p \in 1..NumParents |-> 0]
    /\ total_won = 0
    /\ next_states = <<>>
    /\ edge_set = {}
    /\ dup_edge_written = FALSE
    /\ dup_winner = FALSE
    /\ bad_dst_seen = FALSE
    /\ preserve_skipped = FALSE
    /\ replay_p = 1
    /\ replay_idx = 1
    /\ verdict = "none"
    /\ fail_p = 0
    /\ fail_inv = 0

\* Helper: parent_has_old_edge (general_bfs_worker_packed.zig:575)
ParentHasOldEdge(w, p, old_id) ==
    \E i \in 1..Len(w_old_edges[w]) :
        w_old_edges[w][i].p = p /\ w_old_edges[w][i].to = old_id

\* Helper: parent_has_staged_fp (general_bfs_worker_packed.zig:585)
ParentHasStagedFp(w, p, fp) ==
    \E i \in 1..Len(w_staged[w]) :
        w_staged[w][i].p = p /\ w_staged[w][i].fp = fp

\* Worker fetches next parent chunk (src/general_bfs_pool.zig:535-545)
FetchParent(w) ==
    /\ phase = "expand"
    /\ w_pc[w] = "idle"
    /\ IF next_p > NumParents \/ next_p >= min_fail THEN
           /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
           /\ UNCHANGED <<next_p, w_cur_p, w_idx>>
       ELSE
           /\ w_cur_p' = [w_cur_p EXCEPT ![w] = next_p]
           /\ w_idx' = [w_idx EXCEPT ![w] = 1]
           /\ next_p' = next_p + 1
           /\ w_pc' = [w_pc EXCEPT ![w] = "run"]
    /\ UNCHANGED <<fail_mode, phase, commit_path, min_fail,
                   afps_ctrl, afps_owner, afps_ids,
                   w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, next_states, edge_set,
                   dup_edge_written, dup_winner, bad_dst_seen, preserve_skipped,
                   replay_p, replay_idx, verdict, fail_p, fail_inv>>

\* Worker finishes current parent (src/general_bfs_worker_packed.zig:555-572)
FinishParent(w) ==
    /\ phase = "expand"
    /\ w_pc[w] = "run"
    /\ w_idx[w] > Len(SuccsOf(w_cur_p[w], fail_mode))
    /\ w_pc' = [w_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<fail_mode, phase, commit_path, next_p, min_fail,
                   afps_ctrl, afps_owner, afps_ids,
                   w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, next_states, edge_set,
                   dup_edge_written, dup_winner, bad_dst_seen, preserve_skipped,
                   replay_p, replay_idx, verdict, fail_p, fail_inv>>

\* Worker expands one successor in packed record atomic mode
\* (src/general_bfs_worker_packed.zig:606-650, src/general_bfs_fpset.zig:515-593,
\*  src/general_bfs_worker_packed_succ.zig:320-355)
StepSucc(w, table_full) ==
    /\ phase = "expand"
    /\ w_pc[w] = "run"
    /\ w_idx[w] <= Len(SuccsOf(w_cur_p[w], fail_mode))
    /\ (~table_full \/ (AllowTableFull /\ ~fail_mode))
    /\ LET p == w_cur_p[w]
           s == SuccsOf(p, fail_mode)[w_idx[w]]
           fp == s.fp
       IN IF p >= min_fail THEN
              /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
              /\ UNCHANGED <<min_fail, afps_ctrl, afps_owner, w_idx,
                             w_old_edges, w_staged, w_table_full, preserve_skipped>>
          ELSE IF afps_ctrl[fp] = "old" THEN
              \* Old-level hit: skip invariants (unseen = FALSE), record old edge once per parent
              /\ w_old_edges' =
                     IF ParentHasOldEdge(w, p, afps_ids[fp]) THEN w_old_edges
                     ELSE [w_old_edges EXCEPT ![w] = Append(@, [p |-> p, to |-> afps_ids[fp]])]
              /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
              /\ UNCHANGED <<min_fail, afps_ctrl, afps_owner, w_pc,
                             w_staged, w_table_full, preserve_skipped>>
          ELSE IF table_full /\ afps_ctrl[fp] = "empty" THEN
              \* atomic_insert_level checks atomic_match_in_group BEFORE capacity guard
              \* (general_bfs_fpset.zig:548-564), so .table_full only fires on an absent fp.
              \* Real code calls stage_packed_succ WITHOUT parent_has_staged_fp (worker_packed.zig:644)!
              LET finv == GatedFirstFailInv(s, TRUE)
                  did_skip == SmtPreserves(s.ai, 1)
              IN IF finv /= 0 THEN
                     /\ min_fail' = IF p < min_fail THEN p ELSE min_fail
                     /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
                     /\ w_table_full' = [w_table_full EXCEPT ![w] = TRUE]
                     /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                     /\ UNCHANGED <<afps_ctrl, afps_owner, w_idx, w_old_edges, w_staged>>
                 ELSE
                     /\ w_table_full' = [w_table_full EXCEPT ![w] = TRUE]
                     /\ w_staged' = [w_staged EXCEPT ![w] = Append(@,
                            [p |-> p, fp |-> fp, slot |-> NoSlot, has_row |-> TRUE, won |-> FALSE])]
                     /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
                     /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                     /\ UNCHANGED <<min_fail, afps_ctrl, afps_owner, w_pc, w_old_edges>>
          ELSE
              \* atomic_insert_level: either .inserted (empty -> cur) or .cur_level (fetchMin)
              LET is_ins == afps_ctrl[fp] = "empty"
                  need_stage == is_ins \/ (p < afps_owner[fp])
                  new_owner == IF is_ins THEN p
                               ELSE IF p < afps_owner[fp] THEN p
                               ELSE afps_owner[fp]
                  finv == IF need_stage THEN GatedFirstFailInv(s, TRUE) ELSE 0
                  did_skip == need_stage /\ SmtPreserves(s.ai, 1)
              IN IF finv /= 0 THEN
                     /\ afps_ctrl' = [afps_ctrl EXCEPT ![fp] = "cur"]
                     /\ afps_owner' = [afps_owner EXCEPT ![fp] = new_owner]
                     /\ min_fail' = IF p < min_fail THEN p ELSE min_fail
                     /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
                     /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                     /\ UNCHANGED <<w_idx, w_old_edges, w_staged, w_table_full>>
                 ELSE
                     /\ afps_ctrl' = [afps_ctrl EXCEPT ![fp] = "cur"]
                     /\ afps_owner' = [afps_owner EXCEPT ![fp] = new_owner]
                     /\ w_staged' =
                            IF need_stage THEN
                                [w_staged EXCEPT ![w] = Append(@,
                                    [p |-> p, fp |-> fp, slot |-> fp,
                                     has_row |-> TRUE, won |-> FALSE])]
                            ELSE IF ParentHasStagedFp(w, p, fp) THEN
                                \* stage_packed_edge_only dedups duplicate same-parent fp
                                w_staged
                            ELSE
                                [w_staged EXCEPT ![w] = Append(@,
                                    [p |-> p, fp |-> fp, slot |-> fp,
                                     has_row |-> FALSE, won |-> FALSE])]
                     /\ w_idx' = [w_idx EXCEPT ![w] = @ + 1]
                     /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                     /\ UNCHANGED <<min_fail, w_pc, w_old_edges, w_table_full>>
    /\ UNCHANGED <<fail_mode, phase, commit_path, next_p, afps_ids,
                   w_cur_p, chunk_dst_off, total_won, next_states, edge_set,
                   dup_edge_written, dup_winner, bad_dst_seen,
                   replay_p, replay_idx, verdict, fail_p, fail_inv>>

\* Barrier join after expand (src/general_bfs_ck_par_packed.zig:254-275,
\* src/general_bfs_ck_par_commit.zig:630-649)
BarrierJoin ==
    /\ phase = "expand"
    /\ \A w \in Workers : w_pc[w] = "done"
    /\ IF min_fail /= NoParent THEN
           \* replay_batch -> strip_uncommitted -> serial FIFO replay (ck_par_commit.zig:313-342)
           /\ phase' = "replay"
           /\ commit_path' = "replay"
           /\ afps_ctrl' = [fp \in AllFps |-> IF fp \in OldFps THEN "old" ELSE "empty"]
           /\ afps_owner' = [fp \in AllFps |-> NoParent]
           /\ w_old_edges' = [w \in Workers |-> <<>>]
           /\ w_staged' = [w \in Workers |-> <<>>]
           /\ replay_p' = 1
           /\ replay_idx' = 1
           /\ UNCHANGED <<chunk_dst_off, total_won>>
       ELSE IF \E w \in Workers : w_table_full[w] THEN
           \* can_parallel_commit_packed_record=FALSE -> strip_uncommitted -> commit_chunks_packed_record
           /\ phase' = "commit_ser"
           /\ commit_path' = "ser"
           /\ afps_ctrl' = [fp \in AllFps |-> IF fp \in OldFps THEN "old" ELSE "empty"]
           /\ afps_owner' = [fp \in AllFps |-> NoParent]
           /\ UNCHANGED <<w_old_edges, w_staged, chunk_dst_off, total_won, replay_p, replay_idx>>
       ELSE
           \* commit_chunks_packed_record_parallel (ck_par_packed.zig:519)
           /\ phase' = "commit_count"
           /\ commit_path' = "par"
           /\ UNCHANGED <<afps_ctrl, afps_owner, w_old_edges, w_staged,
                          chunk_dst_off, total_won, replay_p, replay_idx>>
    /\ UNCHANGED <<fail_mode, next_p, min_fail, afps_ids,
                   w_pc, w_cur_p, w_idx, w_table_full,
                   next_states, edge_set, dup_edge_written, dup_winner,
                   bad_dst_seen, preserve_skipped, verdict, fail_p, fail_inv>>

\* Worker that expanded parent p (unique because next_p hands each p to one worker)
WorkerOf(p) ==
    CHOOSE w \in Workers :
        (\E i \in 1..Len(w_staged[w]) : w_staged[w][i].p = p)
        \/ (\E i \in 1..Len(w_old_edges[w]) : w_old_edges[w][i].p = p)
        \/ (\A w2 \in Workers :
                (~\E i \in 1..Len(w_staged[w2]) : w_staged[w2][i].p = p)
                /\ (~\E i \in 1..Len(w_old_edges[w2]) : w_old_edges[w2][i].p = p))

StagedFor(p) == SelectSeq(w_staged[WorkerOf(p)], LAMBDA r : r.p = p)
OldEdgesFor(p) == SelectSeq(w_old_edges[WorkerOf(p)], LAMBDA r : r.p = p)

\* Whether staged record r wins in run_commit_count_mode(..., record=TRUE)
\* (src/general_bfs_pool.zig:284-292, src/general_bfs_fpset.zig:595-614)
IsWinner(r) ==
    r.has_row /\ r.slot /= NoSlot /\ afps_ctrl[r.slot] = "cur" /\ afps_owner[r.slot] = r.p

WonCountFor(p) ==
    Len(SelectSeq(StagedFor(p), LAMBDA r : IsWinner(r)))

RECURSIVE PrefixSumWon(_, _)
PrefixSumWon(p, acc) ==
    IF p = 0 THEN acc
    ELSE PrefixSumWon(p - 1, acc + WonCountFor(p))

RECURSIVE MarkWinnersSeq(_, _, _)
MarkWinnersSeq(seq, idx, out) ==
    IF idx > Len(seq) THEN out
    ELSE LET r == seq[idx]
         IN MarkWinnersSeq(seq, idx + 1, Append(out, [r EXCEPT !.won = IsWinner(r)]))

\* Phase 1 of commit_chunks_packed_record_parallel:
\* .commit_count_packed_record + serial prefix sum (pool.zig:254-305, ck_par_packed.zig:493-516)
DoCommitCount ==
    /\ phase = "commit_count"
    /\ w_staged' = [w \in Workers |-> MarkWinnersSeq(w_staged[w], 1, <<>>)]
    /\ afps_ctrl' = [fp \in AllFps |->
           IF afps_ctrl[fp] = "cur" /\ \E w \in Workers : \E i \in 1..Len(w_staged[w]) :
                  w_staged[w][i].slot = fp /\ IsWinner(w_staged[w][i])
           THEN "old" ELSE afps_ctrl[fp]]
    /\ chunk_dst_off' = [p \in 1..NumParents |-> PrefixSumWon(p - 1, 0)]
    /\ total_won' = PrefixSumWon(NumParents, 0)
    /\ phase' = "scatter_states"
    /\ UNCHANGED <<fail_mode, commit_path, next_p, min_fail, afps_owner, afps_ids,
                   w_pc, w_cur_p, w_idx, w_old_edges, w_table_full,
                   next_states, edge_set, dup_edge_written, dup_winner,
                   bad_dst_seen, preserve_skipped, replay_p, replay_idx,
                   verdict, fail_p, fail_inv>>

\* Helper: scatter winning states for all parents in FIFO order (scatter_record_chunk, pool.zig:397-432)
RECURSIVE ScatterStates(_, _, _, _, _, _)
ScatterStates(p, idx, out_idx, ids, states, dupw) ==
    IF p > NumParents THEN
        [ids |-> ids, states |-> states, dupw |-> dupw]
    ELSE
        LET seq == StagedFor(p)
        IN IF idx > Len(seq) THEN
               ScatterStates(p + 1, 1, out_idx, ids, states, dupw)
           ELSE
               LET r == seq[idx]
               IN IF r.won THEN
                      LET new_id == StateBase + out_idx
                      IN ScatterStates(p, idx + 1, out_idx + 1,
                                       [ids EXCEPT ![r.slot] = new_id],
                                       Append(states, <<r.p, r.fp, new_id>>),
                                       dupw \/ (ids[r.slot] /= NoId))
                  ELSE
                      ScatterStates(p, idx + 1, out_idx, ids, states, dupw)

\* Phase 2 of commit_chunks_packed_record_parallel:
\* .commit_scatter_record_states (ck_par_packed.zig:483-502, pool.zig:397-432)
DoScatterStates ==
    /\ phase = "scatter_states"
    /\ LET res == ScatterStates(1, 1, 0, afps_ids, next_states, dup_winner)
       IN /\ afps_ids' = res.ids
          /\ next_states' = res.states
          /\ dup_winner' = res.dupw
          /\ phase' = "scatter_edges"
    /\ UNCHANGED <<fail_mode, commit_path, next_p, min_fail, afps_ctrl, afps_owner,
                   w_pc, w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, edge_set, dup_edge_written,
                   bad_dst_seen, preserve_skipped, replay_p, replay_idx,
                   verdict, fail_p, fail_inv>>

\* Helper: scatter old edges + new-level edges via afps_ids[ps.fp_slot]
\* (run_commit_scatter_record_edges, pool.zig:434-465)
RECURSIVE ScatterOldEdges(_, _, _, _, _)
ScatterOldEdges(p, idx, seq, edges, dup_e) ==
    IF idx > Len(seq) THEN [edges |-> edges, dup_e |-> dup_e]
    ELSE
        LET e == <<p, seq[idx].to>>
        IN ScatterOldEdges(p, idx + 1, seq, edges \cup {e}, dup_e \/ (e \in edges))

RECURSIVE ScatterNewEdges(_, _, _, _, _, _)
ScatterNewEdges(p, idx, seq, edges, dup_e, bad_d) ==
    IF idx > Len(seq) THEN [edges |-> edges, dup_e |-> dup_e, bad_d |-> bad_d]
    ELSE
        LET r == seq[idx]
        IN IF FaultDropEdge /\ ~r.has_row THEN
               \* Negative control: dropping edge_only entries loses graph edges
               ScatterNewEdges(p, idx + 1, seq, edges, dup_e, bad_d)
           ELSE
               LET raw_dst == afps_ids[r.slot]
                   dst_id == IF FaultBadDst /\ ~r.won THEN 1 ELSE raw_dst
                   e == <<p, dst_id>>
               IN ScatterNewEdges(p, idx + 1, seq,
                                  edges \cup {e},
                                  dup_e \/ (e \in edges),
                                  bad_d \/ (dst_id < StateBase))

RECURSIVE ScatterAllEdges(_, _, _, _)
ScatterAllEdges(p, edges, dup_e, bad_d) ==
    IF p > NumParents THEN [edges |-> edges, dup_e |-> dup_e, bad_d |-> bad_d]
    ELSE
        LET r1 == ScatterOldEdges(p, 1, OldEdgesFor(p), edges, dup_e)
            r2 == ScatterNewEdges(p, 1, StagedFor(p), r1.edges, r1.dup_e, bad_d)
        IN ScatterAllEdges(p + 1, r2.edges, r2.dup_e, r2.bad_d)

\* Phase 3 of commit_chunks_packed_record_parallel:
\* .commit_scatter_record_edges (ck_par_packed.zig:533-550, pool.zig:434-465)
DoScatterEdges ==
    /\ phase = "scatter_edges"
    /\ LET res == ScatterAllEdges(1, edge_set, dup_edge_written, bad_dst_seen)
       IN /\ edge_set' = res.edges
          /\ dup_edge_written' = res.dup_e
          /\ bad_dst_seen' = res.bad_d
          /\ verdict' = "ok"
          /\ phase' = "done"
    /\ UNCHANGED <<fail_mode, commit_path, next_p, min_fail,
                   afps_ctrl, afps_owner, afps_ids,
                   w_pc, w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, next_states, dup_winner,
                   preserve_skipped, replay_p, replay_idx, fail_p, fail_inv>>

\* Serial record fallback after strip_uncommitted when had_table_full=TRUE
\* (src/general_bfs_ck_par_commit.zig:40-135, commit_chunks_packed_record)
\* Note: fast_edges=TRUE because old_len <= 64 /\ succ_len <= 64, so append_edge_fast
\* writes edges without deduping duplicate same-parent table_full entries!
RECURSIVE SerCommitSuccs(_, _, _, _, _, _, _, _)
SerCommitSuccs(p, idx, seq, ids, states, edges, dup_e, next_id) ==
    IF idx > Len(seq) THEN
        [ids |-> ids, states |-> states, edges |-> edges, dup_e |-> dup_e, next_id |-> next_id]
    ELSE
        LET r == seq[idx]
            known == ids[r.fp] /= NoId
        IN IF known THEN
               LET e == <<p, ids[r.fp]>>
               IN SerCommitSuccs(p, idx + 1, seq, ids, states,
                                 edges \cup {e}, dup_e \/ (e \in edges), next_id)
           ELSE
               LET e == <<p, next_id>>
               IN SerCommitSuccs(p, idx + 1, seq,
                                 [ids EXCEPT ![r.fp] = next_id],
                                 Append(states, <<p, r.fp, next_id>>),
                                 edges \cup {e}, dup_e \/ (e \in edges),
                                 next_id + 1)

RECURSIVE SerCommitAll(_, _, _, _, _, _)
SerCommitAll(p, ids, states, edges, dup_e, next_id) ==
    IF p > NumParents THEN
        [ids |-> ids, states |-> states, edges |-> edges, dup_e |-> dup_e]
    ELSE
        LET r1 == ScatterOldEdges(p, 1, OldEdgesFor(p), edges, dup_e)
            r2 == SerCommitSuccs(p, 1, StagedFor(p), ids, states, r1.edges, r1.dup_e, next_id)
        IN SerCommitAll(p + 1, r2.ids, r2.states, r2.edges, r2.dup_e, r2.next_id)

DoCommitSer ==
    /\ phase = "commit_ser"
    /\ LET res == SerCommitAll(1, afps_ids, next_states, edge_set, dup_edge_written, StateBase)
       IN /\ afps_ids' = res.ids
          /\ afps_ctrl' = [fp \in AllFps |->
                 IF res.ids[fp] /= NoId THEN "old" ELSE "empty"]
          /\ next_states' = res.states
          /\ edge_set' = res.edges
          /\ dup_edge_written' = res.dup_e
          /\ verdict' = "ok"
          /\ phase' = "done"
    /\ UNCHANGED <<fail_mode, commit_path, next_p, min_fail, afps_owner,
                   w_pc, w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, dup_winner, bad_dst_seen,
                   preserve_skipped, replay_p, replay_idx, fail_p, fail_inv>>

\* Deterministic serial FIFO replay from batch start (ck_par_commit.zig:313-342)
\* Uses the same SMT preservation gating as check_serial_packed_preds (ck_packed_serial.zig:449).
DoReplayStep ==
    /\ phase = "replay"
    /\ IF replay_p > NumParents THEN
           /\ verdict' = "ok"
           /\ phase' = "done"
           /\ UNCHANGED <<afps_ctrl, afps_ids, next_states, edge_set,
                          preserve_skipped, replay_p, replay_idx, fail_p, fail_inv>>
       ELSE IF replay_idx > Len(SuccsOf(replay_p, fail_mode)) THEN
           /\ replay_p' = replay_p + 1
           /\ replay_idx' = 1
           /\ UNCHANGED <<phase, afps_ctrl, afps_ids, next_states, edge_set,
                          preserve_skipped, verdict, fail_p, fail_inv>>
       ELSE
           LET s == SuccsOf(replay_p, fail_mode)[replay_idx]
               known == afps_ids[s.fp] /= NoId
           IN IF known THEN
                  /\ edge_set' = edge_set \cup {<<replay_p, afps_ids[s.fp]>>}
                  /\ replay_idx' = replay_idx + 1
                  /\ UNCHANGED <<phase, afps_ctrl, afps_ids, next_states,
                                 preserve_skipped, replay_p, verdict, fail_p, fail_inv>>
              ELSE
                  LET finv == GatedFirstFailInv(s, TRUE)
                      did_skip == SmtPreserves(s.ai, 1)
                      new_id == StateBase + Len(next_states)
                  IN IF finv /= 0 THEN
                         /\ verdict' = "fail"
                         /\ fail_p' = replay_p
                         /\ fail_inv' = finv
                         /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                         /\ phase' = "done"
                         /\ UNCHANGED <<afps_ctrl, afps_ids, next_states, edge_set,
                                        replay_p, replay_idx>>
                     ELSE
                         /\ afps_ctrl' = [afps_ctrl EXCEPT ![s.fp] = "old"]
                         /\ afps_ids' = [afps_ids EXCEPT ![s.fp] = new_id]
                         /\ next_states' = Append(next_states, <<replay_p, s.fp, new_id>>)
                         /\ edge_set' = edge_set \cup {<<replay_p, new_id>>}
                         /\ preserve_skipped' = (preserve_skipped \/ did_skip)
                         /\ replay_idx' = replay_idx + 1
                         /\ UNCHANGED <<phase, replay_p, verdict, fail_p, fail_inv>>
    /\ UNCHANGED <<fail_mode, commit_path, next_p, min_fail, afps_owner,
                   w_pc, w_cur_p, w_idx, w_old_edges, w_staged, w_table_full,
                   chunk_dst_off, total_won, dup_edge_written, dup_winner, bad_dst_seen>>

DoneStutter ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ (\E w \in Workers : FetchParent(w) \/ FinishParent(w)
                           \/ StepSucc(w, FALSE) \/ StepSucc(w, TRUE))
    \/ BarrierJoin
    \/ DoCommitCount
    \/ DoScatterStates
    \/ DoScatterEdges
    \/ DoCommitSer
    \/ DoReplayStep
    \/ DoneStutter

\* ---- Safety Invariants ----
TypeOK ==
    /\ fail_mode \in BOOLEAN
    /\ phase \in {"expand", "commit_count", "scatter_states", "scatter_edges",
                  "commit_ser", "replay", "done"}
    /\ commit_path \in {"none", "par", "ser", "replay"}
    /\ next_p \in 1..NoParent
    /\ min_fail \in 1..NoParent
    /\ total_won \in 0..Cardinality(NewFps)
    /\ verdict \in {"none", "ok", "fail"}
    /\ fail_p \in 0..NumParents
    /\ fail_inv \in 0..2
    /\ dup_edge_written \in BOOLEAN
    /\ dup_winner \in BOOLEAN
    /\ bad_dst_seen \in BOOLEAN
    /\ preserve_skipped \in BOOLEAN

\* scatter_record_chunk never assigns two distinct state IDs to the same fp
NoDuplicateWinner ==
    phase \in {"scatter_edges", "done"} => ~dup_winner

\* run_commit_scatter_record_edges always resolves new-level edges to dst_id >= StateBase
ValidDstIds ==
    phase = "done" => ~bad_dst_seen

\* Parallel record commit never emits duplicate (from, to) edges
NoDuplicateParEdge ==
    (phase = "done" /\ commit_path = "par") => ~dup_edge_written

\* Stronger hunt invariant: zero duplicate edges even on table_full serial fallback
\* (violated by real MASKED defect BUG-4 in finish_atomic_succ_packed + commit_chunks_packed_record!)
NoDuplicateEdgesAnywhere ==
    phase = "done" => ~dup_edge_written

\* Exact 1w FIFO graph + predicate oracle equivalence (catches bad dst_id, dropped edge,
\* wrong FIFO state IDs, and unsound SMT preservation skips!)
ExactRecordGraphAndOracleEquiv ==
    phase = "done" =>
        LET ref == RefOracle(fail_mode)
        IN /\ verdict = ref.verdict
           /\ fail_p = ref.fail_p
           /\ fail_inv = ref.fail_inv
           /\ afps_ids = ref.ids
           /\ next_states = ref.ord
           /\ edge_set = ref.edges

\* ---- Positive observations for ttla quality ----
ReachedCommitCount == phase = "commit_count"
ReachedScatterStates == phase = "scatter_states"
ReachedScatterEdges == phase = "scatter_edges"
ReachedCommitSer == phase = "commit_ser"
ReachedReplay == phase = "replay"
ReachedDone == phase = "done"
ReachedPreserveSkip == phase = "done" /\ preserve_skipped
====
