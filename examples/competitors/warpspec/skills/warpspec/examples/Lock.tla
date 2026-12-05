---- MODULE Lock ----
EXTENDS Naturals

CONSTANTS Procs              \* model values, set in the cfg

VARIABLES pc, lock

\* one conjunct per variable gives the checker each variable's type
TypeOK == /\ pc \in [Procs -> {"idle", "waiting", "cs"}]
          /\ lock \in BOOLEAN

Init == pc = [p \in Procs |-> "idle"] /\ lock = FALSE

Request(p) == /\ pc[p] = "idle"
              /\ pc' = [pc EXCEPT ![p] = "waiting"]
              /\ UNCHANGED lock

Acquire(p) == /\ pc[p] = "waiting"
              /\ ~lock
              /\ lock' = TRUE
              /\ pc' = [pc EXCEPT ![p] = "cs"]

Release(p) == /\ pc[p] = "cs"
              /\ lock' = FALSE
              /\ pc' = [pc EXCEPT ![p] = "idle"]

Next == \E p \in Procs : Request(p) \/ Acquire(p) \/ Release(p)

\* the safety property: never two processes in the critical section
MutualExclusion == \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
====
