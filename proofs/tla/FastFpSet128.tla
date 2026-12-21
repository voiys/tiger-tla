---- MODULE FastFpSet128 ----
\* Bounded exhaustive model of FastFpSet128 (src/general_bfs_fast_fpset.zig):
\*   1. 2-sentinel 64-bit-only publish protocol for keys with fp.lo >= 2:
\*        0 = empty, 1 = claiming, >= 2 = published (lo released after hi stored)
\*      with split probe -> CAS (failed-CAS -> recheck -> wait_past_claiming ->
\*      duplicate-hit recovery) and weak-memory visibility via release/acquire.
\*   2. .monotonic coherence capacity guard with atomic_batch_sz local batching
\*      and end-of-worker flush before the expand barrier.
\*   3. Lossless lock-free special table for fp.lo <= 1 (tag: 0=empty, 1=claiming,
\*      2 for lo=0, 3 for lo=1), exercising both same-key races and table_full.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,    \* e.g. {1, 2}
    Lanes,      \* e.g. {1, 2}
    SpecialCap, \* e.g. 2
    BatchSz,    \* scaled atomic_batch_sz (prod: 128)
    Guard,      \* Cardinality(Workers) * (BatchSz + 1)
    Limit,      \* > 2 * Guard
    InitSize,   \* Limit - Guard - 1
    UseRelease, \* TRUE in prod; FALSE models dropping .release on publish
    UseAcquire  \* TRUE in prod; FALSE models dropping .acquire on load

ASSUME
    /\ Cardinality(Workers) >= 2
    /\ Cardinality(Lanes) >= 2
    /\ SpecialCap >= 2
    /\ BatchSz >= 1
    /\ Guard >= 1
    /\ Limit > 2 * Guard
    /\ InitSize >= 0
    /\ InitSize <= Limit - Guard
    /\ UseRelease \in BOOLEAN
    /\ UseAcquire \in BOOLEAN

NoVal == 0
Empty == 0
Claiming == 1
MainLo == 2
HiA == 10
HiB == 20
NoRes == "none"

VARIABLES
    phase,          \* "run" | "done"
    \* Part 1: capacity guard (.monotonic coherence history)
    atomic_size,
    mo_vals,
    min_view,
    local_ins,
    actual_ins,
    cap_pc,
    \* Part 2: main 2-lane bucket (lo >= 2)
    bkt_lo,         \* [l \in Lanes -> 0 | 1 | MainLo]
    bkt_hi,         \* [l \in Lanes -> 0 | HiA | HiB]
    bkt_hi_ok,      \* [l \in Lanes -> BOOLEAN] (hi written since claim)
    bkt_hi_rel,     \* [l \in Lanes -> BOOLEAN] (hi made visible by .release publish)
    w_main_hi,      \* [w \in Workers -> HiA | HiB]
    w_main_pc,      \* [w -> "probe" | "cas" | "write_hi" | "publish" | "recheck" | "done"]
    w_main_lane,    \* [w \in Workers -> Lanes]
    w_main_res,     \* [w \in Workers -> "none" | "inserted" | "hit"]
    torn_read,
    \* Part 3: lock-free special table (lo <= 1)
    sp_tag,         \* [s \in 1..SpecialCap -> 0 | 1 | 2 | 3]
    sp_hi,          \* [s \in 1..SpecialCap -> 0 | 7]
    sp_hi_ok,       \* [s \in 1..SpecialCap -> BOOLEAN]
    sp_hi_rel,      \* [s \in 1..SpecialCap -> BOOLEAN]
    w_sp_lo,        \* [w \in Workers -> 0 | 1]
    w_sp_hi,        \* [w \in Workers -> 0 | 7]
    w_sp_pc,        \* [w -> "probe" | "cas" | "write_hi" | "publish" | "recheck" | "done"]
    w_sp_slot,      \* [w \in Workers -> 1..SpecialCap]
    w_sp_res        \* [w \in Workers -> "none" | "inserted" | "hit" | "full"]

vars == <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
          bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
          w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
          sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
          w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

BaseInit ==
    /\ phase = "run"
    /\ atomic_size = InitSize
    /\ mo_vals = {InitSize}
    /\ min_view = [w \in Workers |-> InitSize]
    /\ local_ins = [w \in Workers |-> 0]
    /\ actual_ins = InitSize
    /\ cap_pc = [w \in Workers |-> "idle"]
    /\ bkt_lo = [l \in Lanes |-> Empty]
    /\ bkt_hi = [l \in Lanes |-> NoVal]
    /\ bkt_hi_ok = [l \in Lanes |-> FALSE]
    /\ bkt_hi_rel = [l \in Lanes |-> FALSE]
    /\ w_main_pc = [w \in Workers |-> "probe"]
    /\ w_main_lane = [w \in Workers |-> 1]
    /\ w_main_res = [w \in Workers |-> NoRes]
    /\ torn_read = FALSE
    /\ w_sp_pc = [w \in Workers |-> "probe"]
    /\ w_sp_slot = [w \in Workers |-> 1]
    /\ w_sp_res = [w \in Workers |-> NoRes]

\* Disjunct 1: same-key main race + distinct special keys
InitDistinctSpecial ==
    /\ BaseInit
    /\ w_main_hi = [w \in Workers |-> HiA]
    /\ sp_tag = [s \in 1..SpecialCap |-> Empty]
    /\ sp_hi = [s \in 1..SpecialCap |-> 0]
    /\ sp_hi_ok = [s \in 1..SpecialCap |-> FALSE]
    /\ sp_hi_rel = [s \in 1..SpecialCap |-> FALSE]
    /\ w_sp_lo = [w \in Workers |-> IF w = 1 THEN 0 ELSE 1]
    /\ w_sp_hi = [w \in Workers |-> 0]

\* Disjunct 2: colliding-lo main race + same-key special race (NoDuplicateSpecial)
InitSameKeySpecial ==
    /\ BaseInit
    /\ w_main_hi = [w \in Workers |-> IF w = 1 THEN HiA ELSE HiB]
    /\ sp_tag = [s \in 1..SpecialCap |-> Empty]
    /\ sp_hi = [s \in 1..SpecialCap |-> 0]
    /\ sp_hi_ok = [s \in 1..SpecialCap |-> FALSE]
    /\ sp_hi_rel = [s \in 1..SpecialCap |-> FALSE]
    /\ w_sp_lo = [w \in Workers |-> 0]
    /\ w_sp_hi = [w \in Workers |-> 7]

\* Disjunct 3: pre-filled special table exercising w_sp_res = "full"
InitFullSpecial ==
    /\ BaseInit
    /\ w_main_hi = [w \in Workers |-> HiA]
    /\ sp_tag = [s \in 1..SpecialCap |-> 3]
    /\ sp_hi = [s \in 1..SpecialCap |-> IF s = 1 THEN 0 ELSE 7]
    /\ sp_hi_ok = [s \in 1..SpecialCap |-> TRUE]
    /\ sp_hi_rel = [s \in 1..SpecialCap |-> TRUE]
    /\ w_sp_lo = [w \in Workers |-> 0]
    /\ w_sp_hi = [w \in Workers |-> IF w = 1 THEN 0 ELSE 7]

CombinedInit ==
    \/ InitDistinctSpecial
    \/ InitSameKeySpecial
    \/ InitFullSpecial

\* ---- Part 1: capacity guard ----
CapCheckGuard(w) ==
    /\ phase = "run"
    /\ cap_pc[w] = "idle"
    /\ \E v \in mo_vals :
        /\ v >= min_view[w]
        /\ min_view' = [min_view EXCEPT ![w] = v]
        /\ cap_pc' = [cap_pc EXCEPT ![w] = IF v >= Limit - Guard THEN "flush" ELSE "passed"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, local_ins, actual_ins,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

CapClaimSlot(w) ==
    /\ phase = "run"
    /\ cap_pc[w] = "passed"
    /\ actual_ins' = actual_ins + 1
    /\ local_ins' = [local_ins EXCEPT ![w] = @ + 1]
    /\ cap_pc' = [cap_pc EXCEPT ![w] = IF local_ins[w] + 1 >= BatchSz THEN "bflush" ELSE "idle"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

CapBatchFlush(w) ==
    /\ phase = "run"
    /\ cap_pc[w] = "bflush"
    /\ LET newSz == atomic_size + local_ins[w] IN
        /\ atomic_size' = newSz
        /\ mo_vals' = mo_vals \cup {newSz}
        /\ min_view' = [min_view EXCEPT ![w] = newSz]
        /\ local_ins' = [local_ins EXCEPT ![w] = 0]
        /\ cap_pc' = [cap_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<phase, actual_ins,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

CapFinalFlush(w) ==
    /\ phase = "run"
    /\ cap_pc[w] = "flush"
    /\ LET newSz == atomic_size + local_ins[w] IN
        /\ atomic_size' = newSz
        /\ mo_vals' = mo_vals \cup {newSz}
        /\ min_view' = [min_view EXCEPT ![w] = newSz]
        /\ local_ins' = [local_ins EXCEPT ![w] = 0]
        /\ cap_pc' = [cap_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<phase, actual_ins,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

\* ---- Part 2: main table 2-sentinel 0/1/>=2 insert ----
MainProbe(w) ==
    /\ phase = "run"
    /\ w_main_pc[w] = "probe"
    /\ LET l == w_main_lane[w]
           cur == bkt_lo[l]
       IN
        /\ cur /= Claiming
        /\ IF cur = MainLo THEN
              /\ IF ~(bkt_hi_ok[l] /\ bkt_hi_rel[l] /\ UseAcquire) THEN
                    torn_read' = TRUE
                 ELSE
                    torn_read' = torn_read
              /\ IF bkt_hi[l] = w_main_hi[w] THEN
                    /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "done"]
                    /\ w_main_res' = [w_main_res EXCEPT ![w] = "hit"]
                    /\ w_main_lane' = w_main_lane
                 ELSE
                    /\ w_main_lane' = [w_main_lane EXCEPT ![w] = l + 1]
                    /\ w_main_pc' = w_main_pc
                    /\ w_main_res' = w_main_res
           ELSE
              \* Observed Empty: proceed to explicit CAS step
              /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "cas"]
              /\ UNCHANGED <<w_main_lane, w_main_res, torn_read>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel, w_main_hi,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

MainCas(w) ==
    /\ phase = "run"
    /\ w_main_pc[w] = "cas"
    /\ LET l == w_main_lane[w] IN
        IF bkt_lo[l] = Empty THEN
           /\ bkt_lo' = [bkt_lo EXCEPT ![l] = Claiming]
           /\ bkt_hi_ok' = [bkt_hi_ok EXCEPT ![l] = FALSE]
           /\ bkt_hi_rel' = [bkt_hi_rel EXCEPT ![l] = FALSE]
           /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "write_hi"]
        ELSE
           \* Failed CAS: enter recheck (wait_past_claiming + duplicate-hit recovery)
           /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "recheck"]
           /\ UNCHANGED <<bkt_lo, bkt_hi_ok, bkt_hi_rel>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_hi, w_main_hi, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

MainRecheck(w) ==
    /\ phase = "run"
    /\ w_main_pc[w] = "recheck"
    /\ LET l == w_main_lane[w]
           cur == bkt_lo[l]
       IN
        /\ cur /= Claiming
        /\ IF cur = MainLo THEN
              /\ IF ~(bkt_hi_ok[l] /\ bkt_hi_rel[l] /\ UseAcquire) THEN
                    torn_read' = TRUE
                 ELSE
                    torn_read' = torn_read
              /\ IF bkt_hi[l] = w_main_hi[w] THEN
                    /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "done"]
                    /\ w_main_res' = [w_main_res EXCEPT ![w] = "hit"]
                    /\ w_main_lane' = w_main_lane
                 ELSE
                    /\ w_main_lane' = [w_main_lane EXCEPT ![w] = l + 1]
                    /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "probe"]
                    /\ w_main_res' = w_main_res
           ELSE
              /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "probe"]
              /\ UNCHANGED <<w_main_lane, w_main_res, torn_read>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel, w_main_hi,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

MainWriteHi(w) ==
    /\ phase = "run"
    /\ w_main_pc[w] = "write_hi"
    /\ LET l == w_main_lane[w] IN
        /\ bkt_hi' = [bkt_hi EXCEPT ![l] = w_main_hi[w]]
        /\ bkt_hi_ok' = [bkt_hi_ok EXCEPT ![l] = TRUE]
        /\ bkt_hi_rel' = [bkt_hi_rel EXCEPT ![l] = FALSE]
        /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "publish"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, w_main_hi, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

MainPublishLo(w) ==
    /\ phase = "run"
    /\ w_main_pc[w] = "publish"
    /\ LET l == w_main_lane[w] IN
        /\ bkt_lo' = [bkt_lo EXCEPT ![l] = MainLo]
        /\ bkt_hi_rel' = [bkt_hi_rel EXCEPT ![l] = IF UseRelease THEN bkt_hi_ok[l] ELSE FALSE]
        /\ w_main_pc' = [w_main_pc EXCEPT ![w] = "done"]
        /\ w_main_res' = [w_main_res EXCEPT ![w] = "inserted"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_hi, bkt_hi_ok, w_main_hi, w_main_lane, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

\* ---- Part 3: lock-free special table (lo <= 1) ----
SpecialProbe(w) ==
    /\ phase = "run"
    /\ w_sp_pc[w] = "probe"
    /\ LET s == w_sp_slot[w]
           want == w_sp_lo[w] + 2
           cur == sp_tag[s]
       IN
        /\ cur /= Claiming
        /\ IF cur = want THEN
              /\ IF ~(sp_hi_ok[s] /\ sp_hi_rel[s] /\ UseAcquire) THEN
                    torn_read' = TRUE
                 ELSE
                    torn_read' = torn_read
              /\ IF sp_hi[s] = w_sp_hi[w] THEN
                    /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
                    /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "hit"]
                    /\ w_sp_slot' = w_sp_slot
                 ELSE IF s < SpecialCap THEN
                    /\ w_sp_slot' = [w_sp_slot EXCEPT ![w] = s + 1]
                    /\ w_sp_pc' = w_sp_pc
                    /\ w_sp_res' = w_sp_res
                 ELSE
                    /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
                    /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "full"]
                    /\ w_sp_slot' = w_sp_slot
           ELSE IF cur = Empty THEN
              /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "cas"]
              /\ UNCHANGED <<w_sp_slot, w_sp_res, torn_read>>
           ELSE IF s < SpecialCap THEN
              /\ w_sp_slot' = [w_sp_slot EXCEPT ![w] = s + 1]
              /\ UNCHANGED <<w_sp_pc, w_sp_res, torn_read>>
           ELSE
              /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
              /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "full"]
              /\ UNCHANGED <<w_sp_slot, torn_read>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel, w_sp_lo, w_sp_hi>>

SpecialCas(w) ==
    /\ phase = "run"
    /\ w_sp_pc[w] = "cas"
    /\ LET s == w_sp_slot[w] IN
        IF sp_tag[s] = Empty THEN
           /\ sp_tag' = [sp_tag EXCEPT ![s] = Claiming]
           /\ sp_hi_ok' = [sp_hi_ok EXCEPT ![s] = FALSE]
           /\ sp_hi_rel' = [sp_hi_rel EXCEPT ![s] = FALSE]
           /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "write_hi"]
        ELSE
           /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "recheck"]
           /\ UNCHANGED <<sp_tag, sp_hi_ok, sp_hi_rel>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_hi, w_sp_lo, w_sp_hi, w_sp_slot, w_sp_res>>

SpecialRecheck(w) ==
    /\ phase = "run"
    /\ w_sp_pc[w] = "recheck"
    /\ LET s == w_sp_slot[w]
           want == w_sp_lo[w] + 2
           cur == sp_tag[s]
       IN
        /\ cur /= Claiming
        /\ IF cur = want THEN
              /\ IF ~(sp_hi_ok[s] /\ sp_hi_rel[s] /\ UseAcquire) THEN
                    torn_read' = TRUE
                 ELSE
                    torn_read' = torn_read
              /\ IF sp_hi[s] = w_sp_hi[w] THEN
                    /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
                    /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "hit"]
                    /\ w_sp_slot' = w_sp_slot
                 ELSE IF s < SpecialCap THEN
                    /\ w_sp_slot' = [w_sp_slot EXCEPT ![w] = s + 1]
                    /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "probe"]
                    /\ w_sp_res' = w_sp_res
                 ELSE
                    /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
                    /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "full"]
                    /\ w_sp_slot' = w_sp_slot
           ELSE IF s < SpecialCap THEN
              /\ w_sp_slot' = [w_sp_slot EXCEPT ![w] = s + 1]
              /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "probe"]
              /\ UNCHANGED <<w_sp_res, torn_read>>
           ELSE
              /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
              /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "full"]
              /\ UNCHANGED <<w_sp_slot, torn_read>>
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel, w_sp_lo, w_sp_hi>>

SpecialWriteHi(w) ==
    /\ phase = "run"
    /\ w_sp_pc[w] = "write_hi"
    /\ LET s == w_sp_slot[w] IN
        /\ sp_hi' = [sp_hi EXCEPT ![s] = w_sp_hi[w]]
        /\ sp_hi_ok' = [sp_hi_ok EXCEPT ![s] = TRUE]
        /\ sp_hi_rel' = [sp_hi_rel EXCEPT ![s] = FALSE]
        /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "publish"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, w_sp_lo, w_sp_hi, w_sp_slot, w_sp_res>>

SpecialPublish(w) ==
    /\ phase = "run"
    /\ w_sp_pc[w] = "publish"
    /\ LET s == w_sp_slot[w]
           want == w_sp_lo[w] + 2
       IN
        /\ sp_tag' = [sp_tag EXCEPT ![s] = want]
        /\ sp_hi_rel' = [sp_hi_rel EXCEPT ![s] = IF UseRelease THEN sp_hi_ok[s] ELSE FALSE]
        /\ w_sp_pc' = [w_sp_pc EXCEPT ![w] = "done"]
        /\ w_sp_res' = [w_sp_res EXCEPT ![w] = "inserted"]
    /\ UNCHANGED <<phase, atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_hi, sp_hi_ok, w_sp_lo, w_sp_hi, w_sp_slot>>

Finish ==
    /\ phase = "run"
    /\ \A w \in Workers : cap_pc[w] = "done" /\ w_main_pc[w] = "done" /\ w_sp_pc[w] = "done"
    /\ phase' = "done"
    /\ UNCHANGED <<atomic_size, mo_vals, min_view, local_ins, actual_ins, cap_pc,
                   bkt_lo, bkt_hi, bkt_hi_ok, bkt_hi_rel,
                   w_main_hi, w_main_pc, w_main_lane, w_main_res, torn_read,
                   sp_tag, sp_hi, sp_hi_ok, sp_hi_rel,
                   w_sp_lo, w_sp_hi, w_sp_pc, w_sp_slot, w_sp_res>>

DoneStutter ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers :
        \/ CapCheckGuard(w)
        \/ CapClaimSlot(w)
        \/ CapBatchFlush(w)
        \/ CapFinalFlush(w)
        \/ MainProbe(w)
        \/ MainCas(w)
        \/ MainRecheck(w)
        \/ MainWriteHi(w)
        \/ MainPublishLo(w)
        \/ SpecialProbe(w)
        \/ SpecialCas(w)
        \/ SpecialRecheck(w)
        \/ SpecialWriteHi(w)
        \/ SpecialPublish(w)
    \/ Finish
    \/ DoneStutter

Spec == CombinedInit /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ phase \in {"run", "done"}
    /\ actual_ins \in 0..(Limit + 10)
    /\ atomic_size \in 0..(Limit + 10)
    /\ \A l \in Lanes : bkt_lo[l] \in {Empty, Claiming, MainLo}
    /\ \A s \in 1..SpecialCap : sp_tag[s] \in {Empty, Claiming, 2, 3}

NoCapacityOverflow ==
    actual_ins <= Limit

CounterNeverExceedsActual ==
    atomic_size <= actual_ins

FlushedAtDone ==
    phase = "done" => atomic_size = actual_ins

NoTornRead ==
    ~torn_read

NoDuplicateMain ==
    \A l1 \in Lanes : \A l2 \in Lanes :
        (l1 /= l2 /\ bkt_lo[l1] = MainLo /\ bkt_lo[l2] = MainLo) => bkt_hi[l1] /= bkt_hi[l2]

NoDuplicateSpecial ==
    \A s1 \in 1..SpecialCap : \A s2 \in 1..SpecialCap :
        (s1 /= s2 /\ sp_tag[s1] >= 2 /\ sp_tag[s2] >= 2) =>
            (sp_tag[s1] /= sp_tag[s2] \/ sp_hi[s1] /= sp_hi[s2])

KeysPresentAtDone ==
    phase = "done" =>
        /\ \A w \in Workers :
            \E l \in Lanes : bkt_lo[l] = MainLo /\ bkt_hi[l] = w_main_hi[w]
        /\ \A w \in Workers :
            w_sp_res[w] \in {"inserted", "hit"} =>
                \E s \in 1..SpecialCap : sp_tag[s] = w_sp_lo[w] + 2 /\ sp_hi[s] = w_sp_hi[w]

NoAliasZeroOne ==
    \A s \in 1..SpecialCap :
        sp_tag[s] >= 2 => (sp_tag[s] - 2) \in {0, 1}
====
