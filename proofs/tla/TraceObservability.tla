------------------------ MODULE TraceObservability -------------------------
EXTENDS Integers, FiniteSets, Sequences

(*
  Design proof for Issue #28 (`trace: Observability sufficiency analysis` /
  `src/trace_observe.zig`).

  Models four observability scenarios over a LeaseFence-style write log:
    - "ambig_k1":   BaseSchema = {"dbWrites"} lets a stale write masquerade as
                    legal; {"dbEpoch"} (size 1) rejects it while keeping all
                    legal executions valid; "staleFlag" breaks a legal retry;
                    "ghostEpoch" is spec-only and excluded by AllowExt.
    - "ambig_k2":   BaseSchema is ambiguous and no size-1 addition suffices;
                    {"dbEpoch", "dbOwner"} (size 2) is the unique minimal fix.
    - "already_ok": BaseSchema already rejects every bad trace (bestSize = 0).
    - "unfixable":  Only un-loggable "ghostEpoch" distinguishes (minSets = {}).

  Proves:
    1. AmbiguityDetected: projected ambiguity is detected iff BaseSchema accepts
       the bad history.
    2. OnlyLoggableFields: synthesized additions lie strictly inside Allow \ Base.
    3. SoundRejection: every synthesized field set rejects the bad history.
    4. PreservesAllLegal: every synthesized field set accepts all held-out legal
       histories.
    5. ExactMinimality & Completeness: at `done`, `minSets` equals the exact set
       of minimum-cardinality valid distinguishers (and `bestSize` matches).
*)

CONSTANTS
    BugAllowGhostField,    \* Ignore Allow allowlist and include ghostEpoch
    BugNonMinimal,         \* Continue past minimal cardinality and collect supersets
    BugSkipLegalCheck,     \* Ignore held-out legal trace acceptance check
    BugMissAmbiguity       \* Evaluate full BadTrace instead of Proj(BadTrace, Base)

VARIABLES
    scenario,      \* "ambig_k1" | "ambig_k2" | "already_ok" | "unfixable"
    phase,         \* "check_base" | "search" | "done"
    ambiguous,     \* TRUE iff Proj(BadTrace, BaseSchema) masquerades as legal
    curSize,       \* Current subset cardinality k = 1..|CandPool|
    tested,        \* Subsets of CandPool already tested at curSize
    minSets,       \* Minimal distinguishing field additions found
    bestSize       \* Cardinality of minimal distinguishing set (0 or 99)

vars == <<scenario, phase, ambiguous, curSize, tested, minSets, bestSize>>

Scenarios == {"ambig_k1", "ambig_k2", "already_ok", "unfixable"}
BaseSchema == {"dbWrites"}
FieldsExt == {"dbWrites", "dbEpoch", "dbOwner", "staleFlag", "ghostEpoch"}
AllowExt == {"dbWrites", "dbEpoch", "dbOwner", "staleFlag"}
TrueCand == AllowExt \ BaseSchema

CandPool ==
    IF BugAllowGhostField
    THEN FieldsExt \ BaseSchema
    ELSE TrueCand

LegalTraces == {"legal_retry", "legal_handoff"}

AcceptsLegal(tr, schema) ==
    IF tr = "legal_retry"
    THEN "staleFlag" \notin schema
    ELSE TRUE

AcceptsBad(sc, schema) ==
    IF sc = "already_ok" THEN
        FALSE
    ELSE IF sc = "ambig_k1" THEN
        /\ "dbEpoch" \notin schema
        /\ "ghostEpoch" \notin schema
        /\ "staleFlag" \notin schema
    ELSE IF sc = "ambig_k2" THEN
        /\ ~({"dbEpoch", "dbOwner"} \subseteq schema)
        /\ "ghostEpoch" \notin schema
    ELSE
        "ghostEpoch" \notin schema

ValidDistinguisher(sc, add) ==
    LET full == BaseSchema \cup add
    IN /\ ~AcceptsBad(sc, full)
       /\ (BugSkipLegalCheck \/ \A lt \in LegalTraces : AcceptsLegal(lt, full))

TrueDistinguisher(sc, add) ==
    LET full == BaseSchema \cup add
    IN /\ add \subseteq TrueCand
       /\ ~AcceptsBad(sc, full)
       /\ \A lt \in LegalTraces : AcceptsLegal(lt, full)

AllTrueDist(sc) ==
    { add \in SUBSET TrueCand : add /= {} /\ TrueDistinguisher(sc, add) }

OracleMinSets(sc) ==
    IF ~AcceptsBad(sc, BaseSchema) THEN
        {{}}
    ELSE
        LET all == AllTrueDist(sc)
        IN { s \in all : \A t \in all : Cardinality(s) <= Cardinality(t) }

OracleBestSize(sc) ==
    IF ~AcceptsBad(sc, BaseSchema) THEN
        0
    ELSE IF sc = "ambig_k1" THEN
        1
    ELSE IF sc = "ambig_k2" THEN
        2
    ELSE
        99

SubsetsOfSize(S, sz) ==
    { sub \in SUBSET S : Cardinality(sub) = sz }

Init ==
    /\ scenario \in Scenarios
    /\ phase = "check_base"
    /\ ambiguous = FALSE
    /\ curSize = 1
    /\ tested = {}
    /\ minSets = {}
    /\ bestSize = 99

CheckBase ==
    /\ phase = "check_base"
    /\ LET baseAccepted ==
               IF BugMissAmbiguity
               THEN AcceptsBad(scenario, FieldsExt)
               ELSE AcceptsBad(scenario, BaseSchema)
       IN IF baseAccepted THEN
             /\ ambiguous' = TRUE
             /\ phase' = "search"
             /\ curSize' = 1
             /\ tested' = {}
             /\ UNCHANGED <<scenario, minSets, bestSize>>
          ELSE
             /\ ambiguous' = FALSE
             /\ phase' = "done"
             /\ bestSize' = 0
             /\ minSets' = {{}}
             /\ UNCHANGED <<scenario, curSize, tested>>

TestSubset(sub) ==
    /\ phase = "search"
    /\ sub \in SubsetsOfSize(CandPool, curSize)
    /\ sub \notin tested
    /\ tested' = tested \cup {sub}
    /\ IF ValidDistinguisher(scenario, sub) THEN
          /\ minSets' = minSets \cup {sub}
          /\ bestSize' = IF curSize < bestSize THEN curSize ELSE bestSize
       ELSE
          /\ UNCHANGED <<minSets, bestSize>>
    /\ UNCHANGED <<scenario, phase, ambiguous, curSize>>

AdvanceSize ==
    /\ phase = "search"
    /\ tested = SubsetsOfSize(CandPool, curSize)
    /\ IF (minSets /= {} /\ ~BugNonMinimal) \/ curSize = Cardinality(CandPool) THEN
          /\ phase' = "done"
          /\ UNCHANGED <<scenario, ambiguous, curSize, tested, minSets, bestSize>>
       ELSE
          /\ curSize' = curSize + 1
          /\ tested' = {}
          /\ UNCHANGED <<scenario, phase, ambiguous, minSets, bestSize>>

Restart(nextSc) ==
    /\ phase = "done"
    /\ nextSc \in Scenarios
    /\ scenario' = nextSc
    /\ phase' = "check_base"
    /\ ambiguous' = FALSE
    /\ curSize' = 1
    /\ tested' = {}
    /\ minSets' = {}
    /\ bestSize' = 99

Next ==
    \/ CheckBase
    \/ \E sub \in SUBSET CandPool : TestSubset(sub)
    \/ AdvanceSize
    \/ \E sc \in Scenarios : Restart(sc)

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ scenario \in Scenarios
    /\ phase \in {"check_base", "search", "done"}
    /\ ambiguous \in BOOLEAN
    /\ curSize \in 1..Cardinality(FieldsExt)
    /\ tested \subseteq SUBSET FieldsExt
    /\ minSets \subseteq SUBSET FieldsExt
    /\ bestSize \in (0..Cardinality(FieldsExt)) \cup {99}
    /\ (ambiguous => phase \in {"search", "done"})

PhaseConsistency ==
    /\ (phase = "check_base" =>
            ~ambiguous /\ curSize = 1 /\ minSets = {} /\ tested = {} /\ bestSize = 99)
    /\ (phase = "search" =>
            /\ ambiguous
            /\ curSize <= Cardinality(TrueCand)
            /\ tested \subseteq SubsetsOfSize(TrueCand, curSize)
            /\ minSets = { s \in tested : TrueDistinguisher(scenario, s) }
            /\ bestSize = IF minSets = {} THEN 99 ELSE curSize
            /\ \A k \in 1..(curSize - 1) :
                   \A s \in SubsetsOfSize(TrueCand, k) : ~TrueDistinguisher(scenario, s))
    /\ (phase = "done" =>
            /\ (ambiguous <=> AcceptsBad(scenario, BaseSchema))
            /\ minSets = OracleMinSets(scenario)
            /\ bestSize = OracleBestSize(scenario))

AmbiguityDetected ==
    (phase = "done" /\ AcceptsBad(scenario, BaseSchema)) => ambiguous

OnlyLoggableFields ==
    minSets /= {} =>
        \A s \in minSets : s \subseteq TrueCand

SoundRejection ==
    minSets /= {} =>
        \A s \in minSets : ~AcceptsBad(scenario, BaseSchema \cup s)

PreservesAllLegal ==
    minSets /= {} =>
        \A s \in minSets, lt \in LegalTraces : AcceptsLegal(lt, BaseSchema \cup s)

ExactMinimality ==
    (phase = "done" /\ minSets /= {}) =>
        \A s \in minSets :
            \A alt \in SUBSET TrueCand :
                TrueDistinguisher(scenario, alt) => Cardinality(s) <= Cardinality(alt)

ProtocolSound ==
    /\ PhaseConsistency
    /\ AmbiguityDetected
    /\ OnlyLoggableFields
    /\ SoundRejection
    /\ PreservesAllLegal
    /\ ExactMinimality

\* Pure state-predicate reachability observations
ObsDoneK1 == phase = "done" /\ scenario = "ambig_k1" /\ minSets = {{"dbEpoch"}}
ObsDoneK2 == phase = "done" /\ scenario = "ambig_k2" /\ minSets = {{"dbEpoch", "dbOwner"}}
ObsDoneAlreadyOk == phase = "done" /\ scenario = "already_ok" /\ ~ambiguous /\ minSets = {{}}
ObsDoneUnfixable == phase = "done" /\ scenario = "unfixable" /\ ambiguous /\ minSets = {}
=============================================================================
