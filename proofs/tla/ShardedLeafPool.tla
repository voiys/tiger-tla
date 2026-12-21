---- MODULE ShardedLeafPool ----
\* Unified bounded exhaustive model of Track 1B ShardedLeafPool + ShardedLeafIndex
\* (src/packed_row_leaf_shard.zig, src/packed_row_leaf_arena.zig, src/packed_row_leaf.zig):
\*   1. Capacity-guard accounting (.monotonic coherence history, atomic_batch_sz local
\*      batching, IndexFull before cas_claim, EarlyExitFlush) coupled directly into
\*      the index insert/abort state machine.
\*   2. Lock-free 4-way slot state machine (0=empty, 1=claiming, >=2=published immutable
\*      shard LeafId) with release/acquire publishing across shard len and index meta.
\*   3. AbortClaim recovery: if shard append fails after claiming 0 -> 1, errdefer
\*      restores meta 1 -> 0 (.release) without bumping local_ins or actual_ins, then
\*      the worker retries or exits early via EarlyExitFlush; losing racers wait past 1
\*      and re-inspect the exact same lane.
\*   4. ObserveClaiming: real concurrent observation of Claiming slots verifying
\*      NoReadDuringClaiming non-vacuously.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,         \* {1, 2}
    Keys,            \* {1, 2, 3, 4}
    IdxCap,          \* 4
    BatchSz,         \* 2
    Guard,           \* Cardinality(Workers) * (BatchSz + 1) = 6
    Limit,           \* > 2 * Guard (e.g. 13)
    InitSize,        \* Limit - Guard - 1 (e.g. 6)
    UseRelease,      \* TRUE in prod
    UseAcquire,      \* TRUE in prod
    SkipOnAbort,     \* FALSE in prod; TRUE skips lane when loser sees 0 after abort
    PublishEarly,    \* FALSE in prod; TRUE publishes meta before shard len
    DropAbortReset,  \* FALSE in prod; TRUE leaves meta=1 on abort (deadlock)
    ReadDuringClaim, \* FALSE in prod; TRUE reads slot_key/shard while meta=Claiming
    DropExitFlush,   \* FALSE in prod; TRUE skips flushing local_ins on exit
    BumpOnAbort      \* FALSE in prod; TRUE bumps local_ins on AbortClaim

ASSUME
    /\ Cardinality(Workers) >= 2
    /\ Cardinality(Keys) >= 4
    /\ IdxCap >= 4
    /\ BatchSz >= 1
    /\ Guard >= 1
    /\ Limit > 2 * Guard
    /\ InitSize >= 0
    /\ InitSize <= Limit - Guard
    /\ UseRelease \in BOOLEAN
    /\ UseAcquire \in BOOLEAN
    /\ SkipOnAbort \in BOOLEAN
    /\ PublishEarly \in BOOLEAN
    /\ DropAbortReset \in BOOLEAN
    /\ ReadDuringClaim \in BOOLEAN
    /\ DropExitFlush \in BOOLEAN
    /\ BumpOnAbort \in BOOLEAN

Empty == 0
Claiming == 1
NoKey == 0
NoLid == 0
NoRes == "none"

\* Encode a published immutable shard LeafId uniquely as (wid * 10 + slot).
EncodeLid(w, s) == w * 10 + s

VARIABLES
    phase,            \* "run" | "done"
    plan,             \* "collide" | "disjoint"
    \* Coupled capacity guard (.monotonic coherence history)
    atomic_size,
    mo_vals,
    min_view,
    local_ins,
    actual_ins,
    \* Per-worker append-only shard slabs
    shard_len,        \* [w \in Workers -> 0..IdxCap]
    shard_key,        \* [w \in Workers -> [1..IdxCap -> NoKey \cup Keys]]
    shard_rel,        \* [w \in Workers -> [1..IdxCap -> BOOLEAN]]
    \* Global lock-free index (0=empty, 1=claiming, >=2=encoded LeafId)
    slot_meta,        \* [l \in 1..IdxCap -> Nat]
    slot_key,         \* [l \in 1..IdxCap -> NoKey \cup Keys]
    slot_rel,         \* [l \in 1..IdxCap -> BOOLEAN]
    \* Unified per-worker machine
    w_op,             \* [w \in Workers -> 1..2]
    w_pc,             \* "probe"|"guard"|"cas"|"append"|"publish"|"recheck"|"bflush"|"next_op"|"flush"|"done"
    w_lane,           \* [w \in Workers -> 1..IdxCap]
    w_lid,            \* [w \in Workers -> Nat]
    w_res,            \* [w \in Workers -> "none"|"inserted"|"hit"|"full"|"aborted"]
    w_aborts,         \* [w \in Workers -> 0..1]
    saw_claiming,
    bad_claim_read,
    dangling_ref

vars == <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
          shard_len, shard_key, shard_rel,
          slot_meta, slot_key, slot_rel,
          w_op, w_pc, w_lane, w_lid, w_res, w_aborts,
          saw_claiming, bad_claim_read, dangling_ref>>

OpKey(w, op) ==
    IF w = 1 THEN
        IF op = 1 THEN 1 ELSE 2
    ELSE IF plan = "collide" THEN
        IF op = 1 THEN 1 ELSE 2
    ELSE
        IF op = 1 THEN 3 ELSE 4

Init ==
    /\ phase = "run"
    /\ plan \in {"collide", "disjoint"}
    /\ atomic_size = InitSize
    /\ mo_vals = {InitSize}
    /\ min_view = [w \in Workers |-> InitSize]
    /\ local_ins = [w \in Workers |-> 0]
    /\ actual_ins = InitSize
    /\ shard_len = [w \in Workers |-> 0]
    /\ shard_key = [w \in Workers |-> [s \in 1..IdxCap |-> NoKey]]
    /\ shard_rel = [w \in Workers |-> [s \in 1..IdxCap |-> FALSE]]
    /\ slot_meta = [l \in 1..IdxCap |-> Empty]
    /\ slot_key = [l \in 1..IdxCap |-> NoKey]
    /\ slot_rel = [l \in 1..IdxCap |-> FALSE]
    /\ w_op = [w \in Workers |-> 1]
    /\ w_pc = [w \in Workers |-> "probe"]
    /\ w_lane = [w \in Workers |-> 1]
    /\ w_lid = [w \in Workers |-> NoLid]
    /\ w_res = [w \in Workers |-> NoRes]
    /\ w_aborts \in [Workers -> {0, 1}]
    /\ saw_claiming = FALSE
    /\ bad_claim_read = FALSE
    /\ dangling_ref = FALSE

ReadPublished(lid, l) ==
    LET wid == (lid - 2) \div 10
        s == (lid - 2) % 10
    IN
        ~(wid \in Workers /\ s >= 1 /\ s <= shard_len[wid] /\
          shard_rel[wid][s] /\ slot_rel[l] /\ UseAcquire /\
          slot_key[l] = shard_key[wid][s])

\* Real observation of Claiming slot: prod spins safely; mutant reads payload while Claiming.
ObserveClaiming(w) ==
    /\ phase = "run"
    /\ w_pc[w] \in {"probe", "recheck"}
    /\ slot_meta[w_lane[w]] = Claiming
    /\ (~saw_claiming \/ (ReadDuringClaim /\ ~bad_claim_read))
    /\ saw_claiming' = TRUE
    /\ bad_claim_read' = IF ReadDuringClaim THEN TRUE ELSE bad_claim_read
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_pc, w_lane, w_lid, w_res, w_aborts, dangling_ref>>

IndexProbe(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "probe"
    /\ LET l == w_lane[w]
           cur == slot_meta[l]
           k == OpKey(w, w_op[w])
       IN
        /\ cur /= Claiming
        /\ IF cur >= 2 THEN
              /\ dangling_ref' = IF ReadPublished(cur, l) THEN TRUE ELSE dangling_ref
              /\ IF slot_key[l] = k THEN
                    /\ w_pc' = [w_pc EXCEPT ![w] = "next_op"]
                    /\ w_res' = [w_res EXCEPT ![w] = "hit"]
                    /\ w_lid' = [w_lid EXCEPT ![w] = cur - 2]
                    /\ w_lane' = w_lane
                 ELSE IF l < IdxCap THEN
                    /\ w_lane' = [w_lane EXCEPT ![w] = l + 1]
                    /\ UNCHANGED <<w_pc, w_res, w_lid>>
                 ELSE
                    /\ w_pc' = [w_pc EXCEPT ![w] = "flush"]
                    /\ w_res' = [w_res EXCEPT ![w] = "full"]
                    /\ UNCHANGED <<w_lane, w_lid>>
           ELSE
              /\ w_pc' = [w_pc EXCEPT ![w] = "guard"]
              /\ UNCHANGED <<w_lane, w_lid, w_res, dangling_ref>>
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_aborts, saw_claiming, bad_claim_read>>

\* Capacity guard checked strictly BEFORE cas_claim (mirrors probe_or_claim_lane).
CheckGuard(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "guard"
    /\ \E v \in mo_vals :
        /\ v >= min_view[w]
        /\ min_view' = [min_view EXCEPT ![w] = v]
        /\ IF v >= Limit - Guard THEN
              /\ w_pc' = [w_pc EXCEPT ![w] = "flush"]
              /\ w_res' = [w_res EXCEPT ![w] = "full"]
           ELSE
              /\ w_pc' = [w_pc EXCEPT ![w] = "cas"]
              /\ w_res' = w_res
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_lane, w_lid, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

IndexCas(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "cas"
    /\ LET l == w_lane[w] IN
        IF slot_meta[l] = Empty THEN
           /\ slot_meta' = [slot_meta EXCEPT ![l] = Claiming]
           /\ slot_rel' = [slot_rel EXCEPT ![l] = FALSE]
           /\ slot_key' = [slot_key EXCEPT ![l] = NoKey]
           /\ w_pc' = [w_pc EXCEPT ![w] = "append"]
        ELSE
           /\ w_pc' = [w_pc EXCEPT ![w] = "recheck"]
           /\ UNCHANGED <<slot_meta, slot_key, slot_rel>>
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel,
                   w_op, w_lane, w_lid, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

IndexRecheck(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "recheck"
    /\ LET l == w_lane[w]
           cur == slot_meta[l]
           k == OpKey(w, w_op[w])
       IN
        /\ cur /= Claiming
        /\ IF cur >= 2 THEN
              /\ dangling_ref' = IF ReadPublished(cur, l) THEN TRUE ELSE dangling_ref
              /\ IF slot_key[l] = k THEN
                    /\ w_pc' = [w_pc EXCEPT ![w] = "next_op"]
                    /\ w_res' = [w_res EXCEPT ![w] = "hit"]
                    /\ w_lid' = [w_lid EXCEPT ![w] = cur - 2]
                    /\ w_lane' = w_lane
                 ELSE IF l < IdxCap THEN
                    /\ w_lane' = [w_lane EXCEPT ![w] = l + 1]
                    /\ w_pc' = [w_pc EXCEPT ![w] = "probe"]
                    /\ UNCHANGED <<w_res, w_lid>>
                 ELSE
                    /\ w_pc' = [w_pc EXCEPT ![w] = "flush"]
                    /\ w_res' = [w_res EXCEPT ![w] = "full"]
                    /\ UNCHANGED <<w_lane, w_lid>>
           ELSE IF SkipOnAbort /\ l < IdxCap THEN
              \* Bug mutant: skipping past aborted lane 0 lets duplicates enter lane l+1.
              /\ w_lane' = [w_lane EXCEPT ![w] = l + 1]
              /\ w_pc' = [w_pc EXCEPT ![w] = "probe"]
              /\ UNCHANGED <<w_lid, w_res, dangling_ref>>
           ELSE
              \* Prod: re-inspect the exact same lane after observing abort 1 -> 0.
              /\ w_pc' = [w_pc EXCEPT ![w] = "probe"]
              /\ UNCHANGED <<w_lane, w_lid, w_res, dangling_ref>>
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_aborts, saw_claiming, bad_claim_read>>

AppendShard(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "append"
    /\ shard_len[w] < IdxCap
    /\ LET s == shard_len[w] + 1
           lid == EncodeLid(w, s)
           k == OpKey(w, w_op[w])
       IN
        /\ shard_key' = [shard_key EXCEPT ![w][s] = k]
        /\ shard_len' = [shard_len EXCEPT ![w] = s]
        /\ shard_rel' = [shard_rel EXCEPT ![w][s] = UseRelease]
        /\ w_lid' = [w_lid EXCEPT ![w] = lid]
        /\ w_pc' = [w_pc EXCEPT ![w] = "publish"]
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   slot_meta, slot_key, slot_rel,
                   w_op, w_lane, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

PublishEarlyBug(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "append"
    /\ PublishEarly
    /\ LET l == w_lane[w]
           lid == EncodeLid(w, shard_len[w] + 1)
           k == OpKey(w, w_op[w])
       IN
        /\ slot_key' = [slot_key EXCEPT ![l] = k]
        /\ slot_meta' = [slot_meta EXCEPT ![l] = lid + 2]
        /\ slot_rel' = [slot_rel EXCEPT ![l] = UseRelease]
        /\ w_lid' = [w_lid EXCEPT ![w] = lid]
        /\ actual_ins' = actual_ins + 1
        /\ local_ins' = [local_ins EXCEPT ![w] = @ + 1]
        /\ w_pc' = [w_pc EXCEPT ![w] = "flush"]
        /\ w_res' = [w_res EXCEPT ![w] = "inserted"]
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view,
                   shard_len, shard_key, shard_rel,
                   w_op, w_lane, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

\* Append failed after cas_claim: reset meta 1 -> 0 without bumping local_ins or actual_ins,
\* then either retry or exit early via EarlyExitFlush.
AbortClaim(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "append"
    /\ w_aborts[w] > 0
    /\ LET l == w_lane[w] IN
        /\ slot_meta' = [slot_meta EXCEPT ![l] = IF DropAbortReset THEN Claiming ELSE Empty]
        /\ slot_key' = [slot_key EXCEPT ![l] = NoKey]
        /\ slot_rel' = [slot_rel EXCEPT ![l] = FALSE]
        /\ w_aborts' = [w_aborts EXCEPT ![w] = @ - 1]
        /\ local_ins' = IF BumpOnAbort THEN [local_ins EXCEPT ![w] = @ + 1] ELSE local_ins
        /\ w_res' = [w_res EXCEPT ![w] = "aborted"]
        /\ w_pc' \in { [w_pc EXCEPT ![w] = "probe"], [w_pc EXCEPT ![w] = "flush"] }
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, actual_ins,
                   shard_len, shard_key, shard_rel,
                   w_op, w_lane, w_lid,
                   saw_claiming, bad_claim_read, dangling_ref>>

PublishSlot(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "publish"
    /\ LET l == w_lane[w]
           wid == w_lid[w] \div 10
           s == w_lid[w] % 10
           k == OpKey(w, w_op[w])
           nxt_ins == local_ins[w] + 1
       IN
        /\ slot_key' = [slot_key EXCEPT ![l] = k]
        /\ slot_meta' = [slot_meta EXCEPT ![l] = w_lid[w] + 2]
        /\ slot_rel' = [slot_rel EXCEPT ![l] = IF UseRelease THEN shard_rel[wid][s] ELSE FALSE]
        /\ actual_ins' = actual_ins + 1
        /\ local_ins' = [local_ins EXCEPT ![w] = nxt_ins]
        /\ w_pc' = [w_pc EXCEPT ![w] = IF nxt_ins >= BatchSz THEN "bflush" ELSE "next_op"]
        /\ w_res' = [w_res EXCEPT ![w] = "inserted"]
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view,
                   shard_len, shard_key, shard_rel,
                   w_op, w_lane, w_lid, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

BatchFlush(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "bflush"
    /\ LET newSz == atomic_size + local_ins[w] IN
        /\ atomic_size' = newSz
        /\ mo_vals' = mo_vals \cup {newSz}
        /\ min_view' = [min_view EXCEPT ![w] = newSz]
        /\ local_ins' = [local_ins EXCEPT ![w] = 0]
        /\ w_pc' = [w_pc EXCEPT ![w] = "next_op"]
    /\ UNCHANGED <<phase, plan, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_lane, w_lid, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

NextOp(w) ==
    /\ phase = "run"
    /\ w_pc[w] = "next_op"
    /\ IF w_op[w] < 2 THEN
          /\ w_op' = [w_op EXCEPT ![w] = @ + 1]
          /\ w_lane' = [w_lane EXCEPT ![w] = 1]
          /\ w_pc' = [w_pc EXCEPT ![w] = "probe"]
       ELSE
          /\ w_pc' = [w_pc EXCEPT ![w] = "flush"]
          /\ UNCHANGED <<w_op, w_lane>>
    /\ UNCHANGED <<phase, plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_lid, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

\* Models defer flush_worker_leaf_ins on normal exit, IndexFull, or error early exit.
EarlyExitFlush(w) ==
    /\ phase = "run"
    /\ w_pc[w] \in {"flush", "next_op"}
    /\ IF DropExitFlush THEN
          /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
          /\ UNCHANGED <<atomic_size, mo_vals, min_view, local_ins>>
       ELSE
          /\ LET newSz == atomic_size + local_ins[w] IN
              /\ atomic_size' = newSz
              /\ mo_vals' = mo_vals \cup {newSz}
              /\ min_view' = [min_view EXCEPT ![w] = newSz]
              /\ local_ins' = [local_ins EXCEPT ![w] = 0]
              /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, plan, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_lane, w_lid, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

Finish ==
    /\ phase = "run"
    /\ \A w \in Workers : w_pc[w] = "done"
    /\ phase' = "done"
    /\ UNCHANGED <<plan, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   shard_len, shard_key, shard_rel, slot_meta, slot_key, slot_rel,
                   w_op, w_pc, w_lane, w_lid, w_res, w_aborts,
                   saw_claiming, bad_claim_read, dangling_ref>>

DoneStutter ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers :
        \/ ObserveClaiming(w)
        \/ IndexProbe(w)
        \/ CheckGuard(w)
        \/ IndexCas(w)
        \/ IndexRecheck(w)
        \/ AppendShard(w)
        \/ PublishEarlyBug(w)
        \/ AbortClaim(w)
        \/ PublishSlot(w)
        \/ BatchFlush(w)
        \/ NextOp(w)
        \/ EarlyExitFlush(w)
    \/ Finish
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ phase \in {"run", "done"}
    /\ plan \in {"collide", "disjoint"}
    /\ actual_ins \in 0..(Limit + 10)
    /\ atomic_size \in 0..(Limit + 10)
    /\ \A w \in Workers : local_ins[w] \in 0..(BatchSz + 2)
    /\ \A w \in Workers : shard_len[w] \in 0..IdxCap
    /\ \A l \in 1..IdxCap : slot_meta[l] = Empty \/ slot_meta[l] = Claiming \/ slot_meta[l] >= 2

NoCapacityOverflow ==
    actual_ins <= Limit

CounterNeverExceedsActual ==
    atomic_size <= actual_ins

NoReadDuringClaiming ==
    ~bad_claim_read

NoDanglingShardRef ==
    /\ ~dangling_ref
    /\ \A l \in 1..IdxCap :
        slot_meta[l] >= 2 =>
            LET wid == (slot_meta[l] - 2) \div 10
                s == (slot_meta[l] - 2) % 10
            IN
                /\ wid \in Workers
                /\ s >= 1
                /\ s <= shard_len[wid]
                /\ shard_key[wid][s] = slot_key[l]

UniqueLeafIdPerKey ==
    \A l1 \in 1..IdxCap : \A l2 \in 1..IdxCap :
        (l1 /= l2 /\ slot_meta[l1] >= 2 /\ slot_meta[l2] >= 2) =>
            slot_key[l1] /= slot_key[l2]

FlushedAtDone ==
    phase = "done" => atomic_size = actual_ins
====
