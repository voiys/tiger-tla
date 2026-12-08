------------------------- MODULE LeaseFenceTrace -------------------------
EXTENDS LeaseFence, Sequences, Json, TLC

(*
  Standard Java TLC trace-validation wrapper for LeaseFence JSONL write logs.
  Reads the exact same JSON Lines file validated by `fasttlc conform -trace`
  and checks that every recorded database/lease row observation corresponds to
  a legal transition of LeaseFence!Init / LeaseFence!Next while satisfying all
  safety invariants.

  Semantics:
    - Valid trace of length N: reaches l = N and stutters -> exit 0 (ok).
    - Illegal observation at line 1: 0 initial states -> rejected at line 1.
    - Illegal transition at line k (k >= 2): no valid Next step matches TraceLog[k]
      from l = k - 1 -> Deadlock reached at l = k - 1 (exact illegal line k).
*)

CONSTANT TraceFile

VARIABLE l

TraceLog == ndJsonDeserialize(TraceFile)

MatchField(rec, field, val) ==
  (field \in DOMAIN rec) => (rec[field] = val)

MatchInitState(obs) ==
  IF "state" \in DOMAIN obs
  THEN LET s == obs.state
       IN /\ MatchField(s, "owner", owner)
          /\ MatchField(s, "leaseEpoch", leaseEpoch)
          /\ MatchField(s, "leasePhase", leasePhase)
          /\ MatchField(s, "wakePending", wakePending)
          /\ MatchField(s, "stopEpoch", stopEpoch)
          /\ MatchField(s, "workerToken", workerToken)
          /\ MatchField(s, "workerState", workerState)
          /\ MatchField(s, "dbEpoch", dbEpoch)
          /\ MatchField(s, "prevDbEpoch", prevDbEpoch)
          /\ MatchField(s, "lastWriteLeaseEpoch", lastWriteLeaseEpoch)
          /\ MatchField(s, "dbOwner", dbOwner)
          /\ MatchField(s, "dbWrites", dbWrites)
          /\ MatchField(s, "badRelease", badRelease)
  ELSE TRUE

MatchNextState(obs) ==
  IF "state" \in DOMAIN obs
  THEN LET s == obs.state
       IN /\ MatchField(s, "owner", owner')
          /\ MatchField(s, "leaseEpoch", leaseEpoch')
          /\ MatchField(s, "leasePhase", leasePhase')
          /\ MatchField(s, "wakePending", wakePending')
          /\ MatchField(s, "stopEpoch", stopEpoch')
          /\ MatchField(s, "workerToken", workerToken')
          /\ MatchField(s, "workerState", workerState')
          /\ MatchField(s, "dbEpoch", dbEpoch')
          /\ MatchField(s, "prevDbEpoch", prevDbEpoch')
          /\ MatchField(s, "lastWriteLeaseEpoch", lastWriteLeaseEpoch')
          /\ MatchField(s, "dbOwner", dbOwner')
          /\ MatchField(s, "dbWrites", dbWrites')
          /\ MatchField(s, "badRelease", badRelease')
  ELSE TRUE

TraceInit ==
  /\ l = 1
  /\ Init
  /\ MatchInitState(TraceLog[1])

TraceStep ==
  /\ l < Len(TraceLog)
  /\ Next
  /\ l' = l + 1
  /\ MatchNextState(TraceLog[l'])

TraceNext == TraceStep

TraceAccepted == TLCGet("stats").diameter >= Len(TraceLog)

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, l>>

=============================================================================
