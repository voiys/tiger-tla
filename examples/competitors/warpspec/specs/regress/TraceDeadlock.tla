---------------------------- MODULE TraceDeadlock ----------------------------
\* two processes take two locks in opposite orders; once each holds its first lock,
\* neither can move, a deadlock four steps from the start
EXTENDS Naturals
CONSTANTS P, Q, None
VARIABLES owner, pc
Locks == {"a", "b"}
Order == [p \in {P, Q} |-> IF p = P THEN <<"a", "b">> ELSE <<"b", "a">>]
TypeOK == /\ owner \in [Locks -> {P, Q, None}]
          /\ pc \in [{P, Q} -> 0..3]
Init == /\ owner = [l \in Locks |-> None]
        /\ pc = [p \in {P, Q} |-> 0]
Acquire(p) == /\ pc[p] < 2
              /\ owner[Order[p][pc[p] + 1]] = None
              /\ owner' = [owner EXCEPT ![Order[p][pc[p] + 1]] = p]
              /\ pc' = [pc EXCEPT ![p] = pc[p] + 1]
Release(p) == /\ pc[p] = 2
              /\ owner' = [l \in Locks |-> IF owner[l] = p THEN None ELSE owner[l]]
              /\ pc' = [pc EXCEPT ![p] = 3]
Next == \E p \in {P, Q} : Acquire(p) \/ Release(p)
=============================================================================
