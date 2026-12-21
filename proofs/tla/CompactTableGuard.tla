---- MODULE CompactTableGuard ----
\* Parameterized model of parallel atomic_insert_level + guard capacity accounting
\* and commit winner election for both:
\*   - CompactIdTable (src/general_bfs_compact_tbl.zig:352-513)
\*   - FpSet128       (src/general_bfs_fpset.zig:399,422-578)
\*
\* Scaled constants keep exhaustive BFS fast while exercising:
\*   1. .monotonic stale-read coherence on atomic_size near Limit - Guard
\*   2. atomic_batch_sz local batching + end-of-level flush (general_bfs_pool.zig:533)
\*   3. .monotonic CAS / fetchMin winner election on a shared key/slot
\*   4. FpSet128 ctrl_claiming acquire/release publication vs CompactIdTable single-word CAS
EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,    \* e.g. {1, 2}
    BatchSz,    \* scaled atomic_batch_sz (prod: 128)
    Guard,      \* Card(Workers) * (BatchSz + 1)
    Limit,      \* scaled max_load() (> 2 * Guard per prepare_atomic)
    InitSize,   \* starting occupancy near Limit - Guard to exercise the boundary
    Mode        \* "compact" or "fpset"

ASSUME
    /\ Cardinality(Workers) >= 2
    /\ BatchSz >= 1
    /\ Guard >= 1
    /\ Limit > 2 * Guard
    /\ InitSize >= 0
    /\ InitSize <= Limit - Guard
    /\ Mode \in {"compact", "fpset"}

NoSid == 99

VARIABLES
    phase,          \* "expand" | "commit" | "done"
    atomic_size,    \* latest modification-order value of atomic_size
    mo_vals,        \* set of values ever written to atomic_size (.monotonic history)
    min_view,       \* [w \in Workers -> coherence lower bound in mo_vals]
    local_ins,      \* [w \in Workers -> unflushed successful inserts]
    actual_ins,     \* ground-truth number of slots claimed (InitSize + inserts)
    cap_pc,         \* [w \in Workers -> capacity-accounting PC]
    \* Contested single key/slot winner-election state:
    slot_state,     \* "empty" | "claiming" | "cur_level" | "claimed"
    slot_owner,     \* owner sid (smaller wins) or NoSid when empty
    slot_visible,   \* TRUE once fps/owner_sids published via release store (fpset)
    w_sid,          \* [w \in Workers -> parent sid inserting contested key]
    w_key_pc,       \* [w \in Workers -> "init" | "claiming" | "try_min" | "staged_wait" | "done"]
    w_staged,       \* [w \in Workers -> BOOLEAN] (TRUE if worker staged the contested key)
    w_read_during_claim, \* TRUE if a reader ever inspected owner_sid while ctrl_claiming
    winners         \* set of workers for which commit_slot_parallel returned TRUE

vars == <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
          slot_state, slot_owner, slot_visible, w_sid, w_key_pc, w_staged,
          w_read_during_claim, winners>>

MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y

\* Distinct parent sids (worker 1 gets larger sid, worker 2 gets smaller sid)
\* so the second worker races via fetchMin / atomicRmw(.Min) against the first.
Init ==
    /\ phase = "expand"
    /\ atomic_size = InitSize
    /\ mo_vals = {InitSize}
    /\ min_view = [w \in Workers |-> InitSize]
    /\ local_ins = [w \in Workers |-> 0]
    /\ actual_ins = InitSize
    /\ cap_pc = [w \in Workers |-> "idle"]
    /\ slot_state = "empty"
    /\ slot_owner = NoSid
    /\ slot_visible = (Mode = "compact")
    /\ w_sid = [w \in Workers |-> (Cardinality(Workers) + 1) - w]
    /\ w_key_pc = [w \in Workers |-> "init"]
    /\ w_staged = [w \in Workers |-> FALSE]
    /\ w_read_during_claim = FALSE
    /\ winners = {}

\* ---- Part 1: Guard & atomic_batch_sz capacity accounting ----
\* Corresponds to general_bfs_compact_tbl.zig:429-447 and general_bfs_fpset.zig:531-551.

CapCheckGuard(w) ==
    /\ phase = "expand"
    /\ cap_pc[w] = "idle"
    /\ \E v \in mo_vals :
        /\ v >= min_view[w]
        /\ min_view' = [min_view EXCEPT ![w] = v]
        /\ IF v >= Limit - Guard
           THEN cap_pc' = [cap_pc EXCEPT ![w] = "flush"]
           ELSE cap_pc' = [cap_pc EXCEPT ![w] = "passed"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, local_ins, actual_ins,
                   slot_state, slot_owner, slot_visible, w_sid, w_key_pc,
                   w_staged, w_read_during_claim, winners>>

\* Worker succeeded on empty-slot CAS and increments local_ins.
\* In compact mode, flush happens immediately after CAS; in fpset mode,
\* flush happens before the release store publishing ctrl.
CapClaimSlot(w) ==
    /\ phase = "expand"
    /\ cap_pc[w] = "passed"
    /\ actual_ins' = actual_ins + 1
    /\ local_ins' = [local_ins EXCEPT ![w] = @ + 1]
    /\ IF local_ins[w] + 1 >= BatchSz
       THEN cap_pc' = [cap_pc EXCEPT ![w] = "batch_flush"]
       ELSE cap_pc' = [cap_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view,
                   slot_state, slot_owner, slot_visible, w_sid, w_key_pc,
                   w_staged, w_read_during_claim, winners>>

\* fetchAdd(local_ins, .monotonic) advances modification order and worker coherence floor.
CapBatchFlush(w) ==
    /\ phase = "expand"
    /\ cap_pc[w] = "batch_flush"
    /\ LET newSz == atomic_size + local_ins[w] IN
        /\ atomic_size' = newSz
        /\ mo_vals' = mo_vals \cup {newSz}
        /\ min_view' = [min_view EXCEPT ![w] = newSz]
        /\ local_ins' = [local_ins EXCEPT ![w] = 0]
        /\ cap_pc' = [cap_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<phase, actual_ins, slot_state, slot_owner, slot_visible,
                   w_sid, w_key_pc, w_staged, w_read_during_claim, winners>>

\* End-of-worker flush in general_bfs_pool.zig:533-538.
CapFinalFlush(w) ==
    /\ phase = "expand"
    /\ cap_pc[w] = "flush"
    /\ LET newSz == atomic_size + local_ins[w] IN
        /\ atomic_size' = newSz
        /\ mo_vals' = mo_vals \cup {newSz}
        /\ min_view' = [min_view EXCEPT ![w] = newSz]
        /\ local_ins' = [local_ins EXCEPT ![w] = 0]
        /\ cap_pc' = [cap_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, actual_ins, slot_state, slot_owner, slot_visible,
                   w_sid, w_key_pc, w_staged, w_read_during_claim, winners>>

\* ---- Part 2: Contested key CAS / fetchMin winner election ----
\* CompactIdTable: single-word u64/u32 cmpxchgWeak(0, cur_level_bit|sid) + atomicRmw(.Min)
\* FpSet128: ctrl_empty -> ctrl_claiming (CAS), store owner_sids, release store ctrl, fetchMin

KeyCasEmpty(w) ==
    /\ phase = "expand"
    /\ w_key_pc[w] = "init"
    /\ slot_state = "empty"
    /\ IF Mode = "compact"
       THEN /\ slot_state' = "cur_level"
            /\ slot_owner' = w_sid[w]
            /\ slot_visible' = TRUE
            /\ w_staged' = [w_staged EXCEPT ![w] = TRUE]
            /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "done"]
       ELSE /\ slot_state' = "claiming"
            /\ slot_owner' = NoSid
            /\ slot_visible' = FALSE
            /\ w_staged' = w_staged
            /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "claiming"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   cap_pc, w_sid, w_read_during_claim, winners>>

\* FpSet128 only: store owner_sids and release-store ctrl = tag | ctrl_level_bit.
KeyPublishFpSet(w) ==
    /\ phase = "expand"
    /\ Mode = "fpset"
    /\ w_key_pc[w] = "claiming"
    /\ slot_state = "claiming"
    /\ slot_owner' = w_sid[w]
    /\ slot_state' = "cur_level"
    /\ slot_visible' = TRUE
    /\ w_staged' = [w_staged EXCEPT ![w] = TRUE]
    /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   cap_pc, w_sid, w_read_during_claim, winners>>

\* Loser observes cur_level slot (FpSet128 waits until ctrl /= ctrl_claiming).
KeyObserveCurLevel(w) ==
    /\ phase = "expand"
    /\ w_key_pc[w] = "init"
    /\ slot_state = "cur_level"
    /\ slot_visible
    /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "try_min"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   cap_pc, slot_state, slot_owner, slot_visible, w_sid, w_staged,
                   w_read_during_claim, winners>>

\* Atomic Min update (compact: @atomicRmw(.Min), fpset: owner_sids.fetchMin(.acq_rel)).
KeyFetchMin(w) ==
    /\ phase = "expand"
    /\ w_key_pc[w] = "try_min"
    /\ slot_state = "cur_level"
    /\ IF w_sid[w] < slot_owner
       THEN /\ slot_owner' = w_sid[w]
            /\ w_staged' = [w_staged EXCEPT ![w] = TRUE]
       ELSE /\ slot_owner' = slot_owner
            /\ w_staged' = w_staged
    /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   cap_pc, slot_state, slot_visible, w_sid,
                   w_read_during_claim, winners>>

\* ---- Barrier between expand and commit ----
EnterCommit ==
    /\ phase = "expand"
    /\ \A w \in Workers : cap_pc[w] = "done" /\ w_key_pc[w] = "done"
    /\ phase' = "commit"
    /\ w_key_pc' = [w \in Workers |-> IF w_staged[w] THEN "staged_wait" ELSE "done"]
    /\ UNCHANGED <<atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   slot_state, slot_owner, slot_visible, w_sid, w_staged,
                   w_read_during_claim, winners>>

\* commit_slot_parallel (compact: cmpxchgStrong, fpset: owner_sid check + clear level bit)
CommitSlot(w) ==
    /\ phase = "commit"
    /\ w_key_pc[w] = "staged_wait"
    /\ w_key_pc' = [w_key_pc EXCEPT ![w] = "done"]
    /\ IF Mode = "compact"
       THEN IF slot_state = "cur_level" /\ slot_owner = w_sid[w]
            THEN /\ slot_state' = "claimed"
                 /\ winners' = winners \cup {w}
            ELSE /\ slot_state' = slot_state
                 /\ winners' = winners
       ELSE IF slot_owner = w_sid[w] /\ slot_state = "cur_level"
            THEN /\ slot_state' = "claimed"
                 /\ winners' = winners \cup {w}
            ELSE /\ slot_state' = slot_state
                 /\ winners' = winners
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins,
                   cap_pc, slot_owner, slot_visible, w_sid, w_staged,
                   w_read_during_claim>>

Finish ==
    /\ phase = "commit"
    /\ \A w \in Workers : w_key_pc[w] = "done"
    /\ phase' = "done"
    /\ UNCHANGED <<atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   slot_state, slot_owner, slot_visible, w_sid, w_key_pc,
                   w_staged, w_read_during_claim, winners>>

DoneStutter ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers :
        \/ CapCheckGuard(w)
        \/ CapClaimSlot(w)
        \/ CapBatchFlush(w)
        \/ CapFinalFlush(w)
        \/ KeyCasEmpty(w)
        \/ KeyPublishFpSet(w)
        \/ KeyObserveCurLevel(w)
        \/ KeyFetchMin(w)
        \/ CommitSlot(w)
    \/ EnterCommit
    \/ Finish
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ phase \in {"expand", "commit", "done"}
    /\ actual_ins \in 0..(Limit + 10)
    /\ atomic_size \in 0..(Limit + 10)
    /\ slot_state \in {"empty", "claiming", "cur_level", "claimed"}
    /\ winners \subseteq Workers

NoCapacityOverflow ==
    actual_ins <= Limit

CounterNeverExceedsActual ==
    atomic_size <= actual_ins

FlushedAtCommit ==
    phase \in {"commit", "done"} => atomic_size = actual_ins

SingleWinner ==
    Cardinality(winners) <= 1

WinnerIsMinSid ==
    phase = "done" =>
        /\ Cardinality(winners) = 1
        /\ LET winW == CHOOSE x \in winners : TRUE
               minSid == MinOf({w_sid[u] : u \in Workers})
           IN w_sid[winW] = minSid

NoReadDuringClaiming ==
    ~w_read_during_claim
====
