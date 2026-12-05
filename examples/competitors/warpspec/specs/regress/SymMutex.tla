---- MODULE SymMutex ----
\* A lock shared by symmetric processes under weak or strong fairness. LockFreed and
\* ServedCycles, made of []<> alone, are checked over the symmetry-reduced graph as TLC checks
\* them. Starve and SomeoneEnters need a tableau and are refused under SYMMETRY: Starve holds
\* under SFSpec, yet TLC reports it violated with SYMMETRY, a verdict that depends on which
\* state of each orbit its search meets first
EXTENDS Naturals, TLC
CONSTANTS a, b, c
Procs == {a, b, c}
VARIABLES pc, lock, served
vars == <<pc, lock, served>>
Init == /\ pc = [p \in Procs |-> "idle"]
        /\ lock = "free"
        /\ served = 0
Want(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"] /\ UNCHANGED <<lock, served>>
Take(p) == /\ pc[p] = "wait" /\ lock = "free"
           /\ pc' = [pc EXCEPT ![p] = "cs"] /\ lock' = "held"
           /\ served' = (served + 1) % 3
Leave(p) == pc[p] = "cs" /\ pc' = [pc EXCEPT ![p] = "idle"] /\ lock' = "free" /\ UNCHANGED served
Next == \E p \in Procs : Want(p) \/ Take(p) \/ Leave(p)
WFSpec == Init /\ [][Next]_vars /\ \A p \in Procs : WF_vars(Take(p)) /\ WF_vars(Leave(p))
SFSpec == Init /\ [][Next]_vars /\ \A p \in Procs : SF_vars(Take(p)) /\ WF_vars(Leave(p))
NextFair == Init /\ [][Next]_vars /\ WF_vars(Next)
Perms == Permutations(Procs)
Starve == \A p \in Procs : pc[p] = "wait" ~> pc[p] = "cs"
SomeoneEnters == (\E p \in Procs : pc[p] = "wait") ~> (\E p \in Procs : pc[p] = "cs")
LockFreed == []<>(lock = "free")
EventuallyStable == <>[](lock = "free")
ServedCycles == []<>(served = 0)
NoCS == [](\A p \in Procs : pc[p] # "cs")
TypeOK == served \in 0..2
====
