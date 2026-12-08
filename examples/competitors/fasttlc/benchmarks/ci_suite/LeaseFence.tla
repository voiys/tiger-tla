---------------------------- MODULE LeaseFence ----------------------------
EXTENDS Integers, FiniteSets

(*
  Distributed worker turn-lease protocol with monotonic fencing epochs,
  wake/stop handoffs, and fenced database row writes.

  Designed as a clean, open-source CI verification workload covering:
    1. Exhaustive concurrent race-condition checking (750,000+ transitions)
    2. Negative fault-injection configs (NoFence, NoWakeStopFence, StaleEpoch,
       DroppedGuard, DeadlockBug, TypeViolation, LivenessStarvation)
    3. Live execution trace checking (`fasttlc conform -trace` vs Java TLC)
*)

CONSTANTS
  Workers,
  NoWorker,
  MaxEpoch,
  MaxWrites,
  CheckWriteFence,
  CheckWakeStopFence,
  AllowStaleEpoch,
  DropReleaseGuard,
  AllowDeadlock,
  AllowTypeOverflow

VARIABLES
  owner,               \* Current lease holder (Workers \cup {NoWorker})
  leaseEpoch,          \* Monotonic fencing token issued by lease coordinator (0..MaxEpoch)
  leasePhase,          \* "idle" | "active" | "stopping"
  wakePending,         \* Pending wake-up trigger waiting for active turn to stop
  stopEpoch,           \* Epoch recorded when a stop fence was requested
  workerToken,         \* [Workers -> 0..MaxEpoch]: fencing token cached by each worker
  workerState,         \* [Workers -> {"idle", "running", "writing", "paused"}]
  dbEpoch,             \* Fencing token recorded by the last committed database write
  prevDbEpoch,         \* Previous committed database epoch (checks monotonic non-regression)
  lastWriteLeaseEpoch, \* Coordinator leaseEpoch at the moment of the last committed write
  dbOwner,             \* Worker ID of the last committed database write
  dbWrites,            \* Total committed writes (bounded 0..MaxWrites)
  badRelease           \* Fault-detection latch: TRUE if a non-owner cleared the lease

vars == <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
          workerToken, workerState, dbEpoch, prevDbEpoch, lastWriteLeaseEpoch,
          dbOwner, dbWrites, badRelease>>

Epochs == 0..MaxEpoch
WorkerStates == {"idle", "running", "writing", "paused"}
LeasePhases == {"idle", "active", "stopping"}

TypeOK ==
  /\ owner \in Workers \cup {NoWorker}
  /\ leaseEpoch \in Epochs
  /\ leasePhase \in LeasePhases
  /\ wakePending \in BOOLEAN
  /\ stopEpoch \in Epochs
  /\ workerToken \in [Workers -> Epochs]
  /\ workerState \in [Workers -> WorkerStates]
  /\ dbEpoch \in Epochs
  /\ prevDbEpoch \in Epochs
  /\ lastWriteLeaseEpoch \in Epochs
  /\ dbOwner \in Workers \cup {NoWorker}
  /\ dbWrites \in 0..MaxWrites
  /\ badRelease \in BOOLEAN

Init ==
  /\ owner = NoWorker
  /\ leaseEpoch = 0
  /\ leasePhase = "idle"
  /\ wakePending = FALSE
  /\ stopEpoch = 0
  /\ workerToken = [w \in Workers |-> 0]
  /\ workerState = [w \in Workers |-> "idle"]
  /\ dbEpoch = 0
  /\ prevDbEpoch = 0
  /\ lastWriteLeaseEpoch = 0
  /\ dbOwner = NoWorker
  /\ dbWrites = 0
  /\ badRelease = FALSE

\* Acquire an idle lease, advancing the monotonic fencing epoch.
Acquire(w) ==
  /\ ~AllowDeadlock \/ leaseEpoch < 1
  /\ leasePhase = "idle"
  /\ owner = NoWorker
  /\ workerState[w] = "idle"
  /\ leaseEpoch < MaxEpoch
  /\ owner' = w
  /\ leaseEpoch' = IF AllowTypeOverflow /\ leaseEpoch = 1
                   THEN MaxEpoch + 1
                   ELSE leaseEpoch + 1
  /\ leasePhase' = "active"
  /\ workerToken' = [workerToken EXCEPT ![w] = leaseEpoch + 1]
  /\ workerState' = [workerState EXCEPT ![w] = "running"]
  /\ wakePending' = FALSE
  /\ UNCHANGED <<stopEpoch, dbEpoch, prevDbEpoch, lastWriteLeaseEpoch,
                 dbOwner, dbWrites, badRelease>>

\* A running worker prepares a database write with its cached fencing token.
PrepareWrite(w) ==
  /\ workerState[w] = "running"
  /\ workerToken[w] > 0
  /\ dbWrites < MaxWrites
  /\ workerState' = [workerState EXCEPT ![w] = "writing"]
  /\ UNCHANGED <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
                 workerToken, dbEpoch, prevDbEpoch, lastWriteLeaseEpoch,
                 dbOwner, dbWrites, badRelease>>

\* A running or writing worker gets paused by GC/network stall while holding its old token.
StallWorker(w) ==
  /\ workerState[w] \in {"running", "writing"}
  /\ workerState' = [workerState EXCEPT ![w] = "paused"]
  /\ UNCHANGED <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
                 workerToken, dbEpoch, prevDbEpoch, lastWriteLeaseEpoch,
                 dbOwner, dbWrites, badRelease>>

\* A paused worker resumes and attempts to finish its buffered write.
ResumeWorker(w) ==
  /\ workerState[w] = "paused"
  /\ workerToken[w] > 0
  /\ workerState' = [workerState EXCEPT ![w] = "writing"]
  /\ UNCHANGED <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
                 workerToken, dbEpoch, prevDbEpoch, lastWriteLeaseEpoch,
                 dbOwner, dbWrites, badRelease>>

\* Coordinator expires an active lease after heartbeat timeout and fences old owner.
ExpireLease ==
  /\ leasePhase = "active"
  /\ owner # NoWorker
  /\ leasePhase' = "idle"
  /\ owner' = NoWorker
  /\ UNCHANGED <<leaseEpoch, wakePending, stopEpoch, workerToken, workerState,
                 dbEpoch, prevDbEpoch, lastWriteLeaseEpoch, dbOwner, dbWrites, badRelease>>

\* External wake signal arrives while lease is active: requests a fenced stop.
RequestWakeStop ==
  /\ leasePhase = "active"
  /\ owner # NoWorker
  /\ ~wakePending
  /\ wakePending' = TRUE
  /\ leasePhase' = "stopping"
  /\ stopEpoch' = leaseEpoch
  /\ UNCHANGED <<owner, leaseEpoch, workerToken, workerState,
                 dbEpoch, prevDbEpoch, lastWriteLeaseEpoch, dbOwner, dbWrites, badRelease>>

\* Complete a fenced wake-stop transition cleanly (or unsafely if CheckWakeStopFence = FALSE).
CompleteWakeStop(w) ==
  /\ wakePending
  /\ leasePhase = "stopping"
  /\ IF CheckWakeStopFence
     THEN w = owner /\ workerToken[w] = stopEpoch
     ELSE w \in Workers
  /\ leasePhase' = "idle"
  /\ owner' = NoWorker
  /\ wakePending' = FALSE
  /\ workerState' = [workerState EXCEPT ![w] = "idle"]
  /\ UNCHANGED <<leaseEpoch, stopEpoch, workerToken, dbEpoch, prevDbEpoch,
                 lastWriteLeaseEpoch, dbOwner, dbWrites, badRelease>>

\* Database commits a worker's write if fencing check passes (or bypasses if CheckWriteFence = FALSE).
CommitWrite(w) ==
  /\ workerState[w] = "writing"
  /\ dbWrites < MaxWrites
  /\ IF CheckWriteFence
     THEN /\ owner = w
          /\ leasePhase = "active"
          /\ workerToken[w] = leaseEpoch
          /\ workerToken[w] >= dbEpoch
     ELSE TRUE
  /\ prevDbEpoch' = dbEpoch
  /\ dbEpoch' = IF AllowStaleEpoch /\ dbEpoch > 0
                THEN dbEpoch - 1
                ELSE workerToken[w]
  /\ lastWriteLeaseEpoch' = IF AllowStaleEpoch /\ dbEpoch > 0
                            THEN dbEpoch - 1
                            ELSE leaseEpoch
  /\ dbOwner' = w
  /\ dbWrites' = dbWrites + 1
  /\ workerState' = [workerState EXCEPT ![w] = "running"]
  /\ UNCHANGED <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
                 workerToken, badRelease>>

\* Database rejects a stale worker write because its fencing token is behind the current lease.
RejectStaleWrite(w) ==
  /\ workerState[w] = "writing"
  /\ (owner # w \/ workerToken[w] < leaseEpoch)
  /\ workerState' = [workerState EXCEPT ![w] = "idle"]
  /\ workerToken' = [workerToken EXCEPT ![w] = 0]
  /\ UNCHANGED <<owner, leaseEpoch, leasePhase, wakePending, stopEpoch,
                 dbEpoch, prevDbEpoch, lastWriteLeaseEpoch, dbOwner, dbWrites, badRelease>>

\* Owner voluntarily releases its lease (or any worker releases if DropReleaseGuard = TRUE).
ReleaseLease(w) ==
  /\ leasePhase = "active"
  /\ IF DropReleaseGuard THEN TRUE ELSE owner = w
  /\ owner' = NoWorker
  /\ leasePhase' = "idle"
  /\ workerState' = [workerState EXCEPT ![w] = "idle"]
  /\ badRelease' = (badRelease \/ (owner # w))
  /\ UNCHANGED <<leaseEpoch, wakePending, stopEpoch, workerToken,
                 dbEpoch, prevDbEpoch, lastWriteLeaseEpoch, dbOwner, dbWrites>>

\* Terminal idle stutter prevents artificial deadlock at MaxEpoch/MaxWrites unless AllowDeadlock=TRUE.
IdleDone ==
  /\ ~AllowDeadlock
  /\ leasePhase = "idle"
  /\ owner = NoWorker
  /\ (leaseEpoch = MaxEpoch \/ dbWrites = MaxWrites)
  /\ UNCHANGED vars

Next ==
  \/ ExpireLease
  \/ RequestWakeStop
  \/ IdleDone
  \/ \E w \in Workers :
       \/ Acquire(w)
       \/ PrepareWrite(w)
       \/ StallWorker(w)
       \/ ResumeWorker(w)
       \/ CompleteWakeStop(w)
       \/ CommitWrite(w)
       \/ RejectStaleWrite(w)
       \/ ReleaseLease(w)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
SpecNoFair == Init /\ [][Next]_vars

\* --- Safety Invariants ---

\* Every committed write must carry the active coordinator lease epoch at commit time (no split-brain).
NoSplitBrainWrite ==
  dbWrites > 0 => (dbEpoch > 0 /\ dbEpoch = lastWriteLeaseEpoch)

\* After a wake-stop completes at stopEpoch, no worker holding stopEpoch may still be running or writing.
WakeStopConsistency ==
  /\ (leasePhase = "stopping" => (wakePending /\ stopEpoch = leaseEpoch /\ owner # NoWorker))
  /\ (leasePhase = "idle" => ~wakePending)
  /\ (~wakePending /\ leasePhase = "idle" /\ stopEpoch > 0 /\ stopEpoch = leaseEpoch =>
        \A w \in Workers : workerToken[w] = stopEpoch => workerState[w] = "idle")

\* Committed database epoch must be monotonically non-decreasing across writes.
MonotonicDbEpoch ==
  /\ dbEpoch <= leaseEpoch
  /\ dbEpoch >= prevDbEpoch
  /\ (dbWrites > 0 => dbEpoch >= 1)

\* Only the current owner may release an active lease.
ReleaseOnlyByOwner == ~badRelease

\* --- Liveness Property ---
EventuallyCommitsOrExhausts == <>(dbWrites > 0 \/ leaseEpoch = MaxEpoch)

=============================================================================
