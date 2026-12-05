------------------------------ MODULE Symmetric ------------------------------
(* Processes entering a critical section one at a time. The processes are *)
(* model values and interchangeable, so SYMMETRY reduces the state space.  *)
EXTENDS TLC

CONSTANT Procs

VARIABLE pc

Init == pc = [p \in Procs |-> "idle"]

Enter(p) ==
    /\ pc[p] = "wait"
    /\ \A q \in Procs : pc[q] /= "cs"
    /\ pc' = [pc EXCEPT ![p] = "cs"]

Next == \E p \in Procs :
    \/ pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"]
    \/ Enter(p)
    \/ pc[p] = "cs" /\ pc' = [pc EXCEPT ![p] = "idle"]

Mutex == \A p, q \in Procs : p /= q => ~(pc[p] = "cs" /\ pc[q] = "cs")

Perms == Permutations(Procs)

Spec == Init /\ [][Next]_pc

=============================================================================
