---- MODULE SymLive ----
\* Initial-state, [][A]_v and []P properties, which TLC checks under SYMMETRY without a
\* warning, and liveness properties. NeverAllDone, made of <>[] alone, is checked over the
\* symmetry-reduced graph with TLC's warning: with all done, Pass moves the turn to a symmetric
\* state, a step TLC keeps as a self-loop of that state, which makes the cycle there fair and
\* NeverAllDone fail. EventuallyDone and LeadsTo need a tableau and are refused under SYMMETRY
EXTENDS Naturals, TLC
CONSTANTS a, b
Procs == {a, b}
VARIABLES pc, turn
Init == pc = [p \in Procs |-> "idle"] /\ turn \in Procs
Go(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "busy"] /\ UNCHANGED turn
Done(p) == pc[p] = "busy" /\ turn = p /\ pc' = [pc EXCEPT ![p] = "done"] /\ UNCHANGED turn
Pass(p) == turn = p /\ pc[p] # "busy" /\ turn' \in Procs \ {p} /\ UNCHANGED pc
Next == \E p \in Procs : Go(p) \/ Done(p) \/ Pass(p)
vars == <<pc, turn>>
Spec == Init /\ [][Next]_vars /\ \A p \in Procs : WF_vars(Done(p)) /\ WF_vars(Go(p)) /\ WF_vars(Pass(p))
Perms == Permutations(Procs)
Safe == \A p \in Procs : pc[p] \in {"idle", "busy", "done"}
AlwaysSafe == []Safe
StepOK == [][\A p \in Procs : pc[p] = "done" => pc'[p] = "done"]_vars
InitOK == turn \in Procs
EventuallyDone == <>(\A p \in Procs : pc[p] = "done")
LeadsTo == \A p \in Procs : pc[p] = "busy" ~> pc[p] = "done"
NeverAllDone == <>[](\E p \in Procs : pc[p] # "done")
====
