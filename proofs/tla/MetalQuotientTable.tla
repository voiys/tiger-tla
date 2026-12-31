------------------------- MODULE MetalQuotientTable -------------------------
EXTENDS Integers, FiniteSets, Sequences

(*
  Design proof for Metal v2 single-pass 32-bit-atomic bijective quotiented
  hash table (`HashStrategy.quotient_u32` / `src/gpu_msl_emit_hash.zig` +
  `src/gpu_msl_src_wide.zig`).

  Models:
    - Bijective B-bit mixer `Mix(x)` over `[0, 2^B)` with `B <= KInit + QBits`
    - 4 B/slot encoding: `0` = empty sentinel, `(q << DBits) | (d + 1)`
      with `d \in 0..MaxDisp` (`d + 1 \in 1..2^DBits-1`, never zero)
    - Concurrent two-step GPU threads (`ProbeStep` load then `CasStep` CAS)
      covering same-key CAS races, hash-collision races, and probe wraparound
    - Displacement overflow (`d > MaxDisp`) -> `tabFull = TRUE` (never wraps `d`
      or drops keys), triggering parallel GPU `rehash_table` from `KInit` to `KGrow`
    - Parallel `rehash_table` reconstructing `y = (q << old_k) | ((slot - d) % 2^old_k)`
      without needing `Unmix`, re-splitting at `KGrow`, and preserving every key
      with zero duplicates and zero losses.
*)

CONSTANTS
    Threads,
    Keys,
    B,
    KInit,
    KGrow,
    DBits,
    QBits,
    BugZeroSentinel,
    BugSkipCompareAfterCas,
    BugWrapDisp,
    BugBadRehashHome

VARIABLES
    phase,         \* "run" | "rehash" | "done"
    k,             \* KInit or KGrow
    table,         \* [0..(2^k - 1) -> Nat]: 0 = empty, else encoded (q, d)
    newTable,      \* Rehash destination table during "rehash"
    rehashDone,    \* Set of old slots migrated in "rehash"
    oracle,        \* Ground-truth set of keys logically inserted so far
    freshCount,    \* [Keys -> Nat]: number of times a thread got "fresh" for each key
    tabFull,       \* TRUE if displacement exceeded MaxDisp
    pc,            \* [Threads -> "idle" | "probe" | "cas" | "done"]
    tKey,          \* [Threads -> Keys]
    tDisp,         \* [Threads -> 0..MaxDisp+1]
    tResult        \* [Threads -> "none" | "fresh" | "dup" | "full"]

vars == <<phase, k, table, newTable, rehashDone, oracle, freshCount, tabFull,
          pc, tKey, tDisp, tResult>>

Pow2(n) == 2 ^ n
KeyMod == Pow2(B)
DispBase == Pow2(DBits)
MaxDisp == DispBase - 2
QMax == Pow2(QBits) - 1
SlotsOf(kk) == 0..(Pow2(kk) - 1)

\* Bijective mixer on [0, 2^B): odd multiplier 13 is coprime to 2^B.
Mix(x) == (13 * x + 5) % KeyMod
Home(y, kk) == y % Pow2(kk)
Quot(y, kk) == y \div Pow2(kk)
SlotAt(h, d, kk) == (h + d) % Pow2(kk)

Encode(q, d) ==
    IF BugZeroSentinel
    THEN (q * DispBase) + (d % DispBase)
    ELSE (q * DispBase) + ((d % DispBase) + 1)

DecodeQ(entry) == entry \div DispBase
DecodeD(entry) ==
    IF BugZeroSentinel
    THEN entry % DispBase
    ELSE (entry % DispBase) - 1

ReconstructY(slot, entry, kk) ==
    LET d == DecodeD(entry)
        q == DecodeQ(entry)
        h == IF BugBadRehashHome
             THEN (slot + d) % Pow2(kk)
             ELSE (slot + Pow2(kk) - d) % Pow2(kk)
    IN q * Pow2(kk) + h

StoredYs(tbl, kk) ==
    { ReconstructY(s, tbl[s], kk) : s \in { i \in SlotsOf(kk) : tbl[i] /= 0 } }

OccupiedCount(tbl, kk) ==
    Cardinality({ i \in SlotsOf(kk) : tbl[i] /= 0 })

Init ==
    /\ B <= KInit + QBits
    /\ KInit < KGrow
    /\ phase = "run"
    /\ k = KInit
    /\ table = [s \in SlotsOf(KInit) |-> 0]
    /\ newTable = [s \in SlotsOf(KGrow) |-> 0]
    /\ rehashDone = {}
    /\ oracle = {}
    /\ freshCount = [x \in Keys |-> 0]
    /\ tabFull = FALSE
    /\ pc = [t \in Threads |-> "idle"]
    /\ tKey = [t \in Threads |-> CHOOSE x \in Keys : TRUE]
    /\ tDisp = [t \in Threads |-> 0]
    /\ tResult = [t \in Threads |-> "none"]

\* Thread picks a key (from idle or done) to insert while wave is active.
StartInsert(t, x) ==
    /\ phase = "run"
    /\ ~tabFull
    /\ pc[t] \in {"idle", "done"}
    /\ x \in Keys
    /\ (k = KInit \/ x \notin oracle)
    /\ pc' = [pc EXCEPT ![t] = "probe"]
    /\ tKey' = [tKey EXCEPT ![t] = x]
    /\ tDisp' = [tDisp EXCEPT ![t] = 0]
    /\ tResult' = [tResult EXCEPT ![t] = "none"]
    /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount, tabFull>>

\* Relaxed atomic load at table[SlotAt(Home(Mix(x), k), d, k)].
ProbeStep(t) ==
    /\ phase = "run"
    /\ pc[t] = "probe"
    /\ IF tabFull THEN
          /\ pc' = [pc EXCEPT ![t] = "done"]
          /\ tResult' = [tResult EXCEPT ![t] = "full"]
          /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                         tabFull, tKey, tDisp>>
       ELSE
       LET y == Mix(tKey[t])
           h == Home(y, k)
           q == Quot(y, k)
           d == tDisp[t]
           slot == SlotAt(h, d, k)
           want == Encode(q, d)
           cur == table[slot]
       IN IF d > MaxDisp /\ ~BugWrapDisp THEN
             /\ tabFull' = TRUE
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "full"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tKey, tDisp>>
          ELSE IF cur = want /\ cur /= 0 THEN
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "dup"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tabFull, tKey, tDisp>>
          ELSE IF cur = 0 THEN
             /\ pc' = [pc EXCEPT ![t] = "cas"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tabFull, tKey, tDisp, tResult>>
          ELSE IF d + 1 >= Pow2(k) THEN
             /\ tabFull' = TRUE
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "full"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tKey, tDisp>>
          ELSE
             /\ tDisp' = [tDisp EXCEPT ![t] = d + 1]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tabFull, pc, tKey, tResult>>

\* Relaxed atomic CAS(table[slot], 0, want).
CasStep(t) ==
    /\ phase = "run"
    /\ pc[t] = "cas"
    /\ IF tabFull THEN
          /\ pc' = [pc EXCEPT ![t] = "done"]
          /\ tResult' = [tResult EXCEPT ![t] = "full"]
          /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                         tabFull, tKey, tDisp>>
       ELSE
       LET y == Mix(tKey[t])
           h == Home(y, k)
           q == Quot(y, k)
           d == tDisp[t]
           slot == SlotAt(h, d, k)
           want == Encode(q, d)
           cur == table[slot]
       IN IF cur = 0 THEN
             /\ table' = [table EXCEPT ![slot] = want]
             /\ oracle' = oracle \cup {tKey[t]}
             /\ freshCount' = [freshCount EXCEPT ![tKey[t]] = @ + 1]
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "fresh"]
             /\ UNCHANGED <<phase, k, newTable, rehashDone, tabFull, tKey, tDisp>>
          ELSE IF cur = want /\ ~BugSkipCompareAfterCas THEN
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "dup"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tabFull, tKey, tDisp>>
          ELSE IF d + 1 >= Pow2(k) THEN
             /\ tabFull' = TRUE
             /\ pc' = [pc EXCEPT ![t] = "done"]
             /\ tResult' = [tResult EXCEPT ![t] = "full"]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tKey, tDisp>>
          ELSE
             /\ pc' = [pc EXCEPT ![t] = "probe"]
             /\ tDisp' = [tDisp EXCEPT ![t] = d + 1]
             /\ UNCHANGED <<phase, k, table, newTable, rehashDone, oracle, freshCount,
                            tabFull, tKey, tResult>>

\* Barrier at wave end (or TAB_FULL): grow table from KInit to KGrow via parallel rehash.
FinishWaveAndRehash ==
    /\ phase = "run"
    /\ k = KInit
    /\ \A t \in Threads : pc[t] \in {"idle", "done"}
    /\ oracle /= {}
    /\ phase' = "rehash"
    /\ newTable' = [s \in SlotsOf(KGrow) |-> 0]
    /\ rehashDone' = {}
    /\ tabFull' = FALSE
    /\ pc' = [t \in Threads |-> "idle"]
    /\ tDisp' = [t \in Threads |-> 0]
    /\ tResult' = [t \in Threads |-> "none"]
    /\ UNCHANGED <<k, table, oracle, freshCount, tKey>>

\* Parallel GPU rehash_table: migrate one old slot s into newTable at KGrow.
RehashSlot(s) ==
    /\ phase = "rehash"
    /\ s \in SlotsOf(k)
    /\ s \notin rehashDone
    /\ LET entry == table[s]
       IN IF entry = 0 THEN
             /\ rehashDone' = rehashDone \cup {s}
             /\ UNCHANGED newTable
          ELSE
             LET y == ReconstructY(s, entry, k)
                 nh == Home(y, KGrow)
                 nq == Quot(y, KGrow)
                 avail == { d \in 0..MaxDisp : newTable[SlotAt(nh, d, KGrow)] = 0 }
             IN /\ avail /= {}
                /\ LET d_new == CHOOSE d \in avail : \A d2 \in avail : d <= d2
                       nslot == SlotAt(nh, d_new, KGrow)
                   IN /\ newTable' = [newTable EXCEPT ![nslot] = Encode(nq, d_new)]
                      /\ rehashDone' = rehashDone \cup {s}
    /\ UNCHANGED <<phase, k, table, oracle, freshCount, tabFull,
                   pc, tKey, tDisp, tResult>>

CompleteRehash ==
    /\ phase = "rehash"
    /\ rehashDone = SlotsOf(k)
    /\ phase' = "run"
    /\ k' = KGrow
    /\ table' = newTable
    /\ rehashDone' = {}
    /\ UNCHANGED <<newTable, oracle, freshCount, tabFull, pc, tKey, tDisp, tResult>>

FinishAll ==
    /\ phase = "run"
    /\ k = KGrow
    /\ ~tabFull
    /\ \A t \in Threads : pc[t] \in {"idle", "done"}
    /\ phase' = "done"
    /\ pc' = [t \in Threads |-> "idle"]
    /\ tDisp' = [t \in Threads |-> 0]
    /\ tResult' = [t \in Threads |-> "none"]
    /\ UNCHANGED <<k, table, newTable, rehashDone, oracle, freshCount, tabFull, tKey>>

Restart ==
    /\ phase = "done"
    /\ phase' = "run"
    /\ k' = KInit
    /\ table' = [s \in SlotsOf(KInit) |-> 0]
    /\ newTable' = [s \in SlotsOf(KGrow) |-> 0]
    /\ rehashDone' = {}
    /\ oracle' = {}
    /\ freshCount' = [x \in Keys |-> 0]
    /\ tabFull' = FALSE
    /\ pc' = [t \in Threads |-> "idle"]
    /\ tKey' = [t \in Threads |-> CHOOSE x \in Keys : TRUE]
    /\ tDisp' = [t \in Threads |-> 0]
    /\ tResult' = [t \in Threads |-> "none"]

Next ==
    \/ \E t \in Threads, x \in Keys : StartInsert(t, x)
    \/ \E t \in Threads : ProbeStep(t) \/ CasStep(t)
    \/ FinishWaveAndRehash
    \/ \E s \in SlotsOf(KInit) : RehashSlot(s)
    \/ CompleteRehash
    \/ FinishAll
    \/ Restart

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ phase \in {"run", "rehash", "done"}
    /\ k \in {KInit, KGrow}
    /\ oracle \subseteq Keys
    /\ tabFull \in BOOLEAN
    /\ rehashDone \subseteq SlotsOf(KInit)
    /\ pc \in [Threads -> {"idle", "probe", "cas", "done"}]
    /\ tKey \in [Threads -> Keys]
    /\ tDisp \in [Threads -> 0..(Pow2(k) - 1)]
    /\ tResult \in [Threads -> {"none", "fresh", "dup", "full"}]
    /\ freshCount \in [Keys -> 0..2]
    /\ tabFull => phase = "run"

PhaseConsistency ==
    /\ (phase = "rehash" => k = KInit /\ ~tabFull /\ oracle /= {} /\
        \A t \in DOMAIN pc : pc[t] = "idle" /\ tDisp[t] = 0 /\ tResult[t] = "none")
    /\ (phase = "done" => k = KGrow /\ ~tabFull /\
        \A t \in DOMAIN pc : pc[t] = "idle" /\ tDisp[t] = 0 /\ tResult[t] = "none")
    /\ (phase = "run" => rehashDone = {})
    /\ (\A t \in DOMAIN pc :
         /\ (pc[t] \in {"idle", "probe", "cas"} => tResult[t] = "none")
         /\ (pc[t] = "done" => tResult[t] \in {"fresh", "dup", "full"})
         /\ (tResult[t] \in {"fresh", "dup"} => tKey[t] \in oracle))

\* 1. Mixer is a true bijection over active oracle keys.
MixerInjective ==
    oracle /= {} =>
        \A x1, x2 \in oracle : Mix(x1) = Mix(x2) => x1 = x2

\* 2. Every key in oracle is present in table (no lost keys / zero-sentinel clobber).
NoLostKeys ==
    phase \in {"run", "done"} =>
        { Mix(x) : x \in oracle } \subseteq StoredYs(table, k)

\* 3. Every occupied slot decodes to a key actually in oracle (no corruption / bad rehash).
NoSpuriousKeys ==
    phase \in {"run", "done"} =>
        StoredYs(table, k) \subseteq { Mix(x) : x \in oracle }

\* 4. No duplicate entries exist anywhere in table and no key ever returns fresh twice.
NoDuplicateEntries ==
    /\ (oracle /= {} => \A x \in oracle : freshCount[x] = 1)
    /\ (Keys \ oracle /= {} => \A x \in Keys \ oracle : freshCount[x] = 0)
    /\ phase \in {"run", "done"} => OccupiedCount(table, k) = Cardinality(oracle)

\* 5. Every non-empty slot has valid displacement in 0..MaxDisp and quotient in 0..QMax.
ValidSlotEncoding ==
    phase \in {"run", "done"} =>
        \A s \in SlotsOf(k) :
            table[s] /= 0 =>
                /\ DecodeD(table[s]) >= 0
                /\ DecodeD(table[s]) <= MaxDisp
                /\ DecodeQ(table[s]) >= 0
                /\ DecodeQ(table[s]) <= QMax

ExactKeySetAgreement ==
    /\ MixerInjective
    /\ NoLostKeys
    /\ NoSpuriousKeys
    /\ NoDuplicateEntries
    /\ ValidSlotEncoding

\* Pure state-predicate reachability observations (for ttla suite)
ObsReachedDone == phase = "done"
ObsReachedTabFull == tabFull
ObsReachedRehash == phase = "rehash" /\ rehashDone /= {}
ObsReachedWrapSlot ==
    phase = "run" /\ k = KInit /\
    \E s \in SlotsOf(KInit) : table[s] /= 0 /\ s < DecodeD(table[s])
ObsReachedDupHit ==
    phase = "run" /\ \E t \in Threads : tResult[t] = "dup"
=============================================================================
