---- MODULE Mutex ----
CONSTANT Procs
VARIABLES lock, pc

Init ==
  /\ lock = "free"
  /\ pc = [p \in Procs |-> "idle"]

\* Buggy acquire: reads lock="free" in step 1, sets lock in step 2 (TOCTOU race!)
ReadFree(p) ==
  /\ pc[p] = "idle"
  /\ lock = "free"
  /\ pc' = [pc EXCEPT ![p] = "checked"]
  /\ UNCHANGED lock

TakeLock(p) ==
  /\ pc[p] = "checked"
  /\ lock' = p
  /\ pc' = [pc EXCEPT ![p] = "cs"]

AtomicAcquire(p) ==
  /\ pc[p] = "idle"
  /\ lock = "free"
  /\ lock' = p
  /\ pc' = [pc EXCEPT ![p] = "cs"]

Release(p) ==
  /\ pc[p] = "cs"
  /\ lock' = "free"
  /\ pc' = [pc EXCEPT ![p] = "idle"]

NextBuggy ==
  \E p \in Procs : ReadFree(p) \/ TakeLock(p) \/ Release(p)

NextSafe ==
  \E p \in Procs : AtomicAcquire(p) \/ Release(p)

MutualExclusion ==
  \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
====
