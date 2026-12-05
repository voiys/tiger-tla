---- MODULE LiveTerm ----
\* Counts to N and stops; <>[] and ~> hold under weak fairness of each process's step
EXTENDS Naturals
CONSTANT N, Procs
VARIABLE x, done

Init == x = 0 /\ done = [p \in Procs |-> FALSE]
Step(p) == x < N /\ ~done[p] /\ x' = x + 1 /\ done' = [done EXCEPT ![p] = TRUE]
Next == \E p \in Procs : Step(p)
vars == <<x, done>>
Spec == Init /\ [][Next]_vars /\ \A p \in Procs : WF_vars(Step(p))

Settles == <>[](x = N)
EachDone == \A p \in Procs : <>(done[p])
Progress == \A p \in Procs : (x = 0) ~> (done[p] \/ x = N)
====
