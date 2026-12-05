---- MODULE Turns ----
(* Processes that take turns in a critical section, and a counter of the turns. The VIEW V hides the
   counter, of which P4 speaks: the search keeps one state for each value of the view, and TLC checks
   a temporal property on the graph it builds from those (docs/TLC_NOTES.md, "Temporal properties under a
   VIEW"), so the verdict depends on which of the states with one view each step is taken to lead to.
   Used by test/liveness.test.ts. *)
EXTENDS Naturals
CONSTANT Procs
VARIABLES pc, sem, cnt
vars == <<pc, sem, cnt>>
Init == pc = [p \in Procs |-> "idle"] /\ sem = 1 /\ cnt = 0
Try(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"] /\ UNCHANGED <<sem, cnt>>
Enter(p) == pc[p] = "wait" /\ sem = 1 /\ sem' = 0 /\ pc' = [pc EXCEPT ![p] = "cs"] /\ UNCHANGED cnt
Exit(p) == pc[p] = "cs" /\ sem' = 1 /\ pc' = [pc EXCEPT ![p] = "idle"] /\ cnt' = (cnt + 1) % 2
Skip(p) == pc[p] = "wait" /\ UNCHANGED vars
Step(p) == Try(p) \/ Enter(p) \/ Exit(p)
Tick == cnt' = cnt /\ UNCHANGED <<pc, sem>>
Next == (\E p \in Procs : Step(p) \/ Skip(p)) \/ Tick \/ (\E q \in Procs : Exit(q))
Base == Init /\ [][Next]_vars
S1 == Base /\ \A p \in Procs : WF_vars(Step(p))
S2 == Base /\ \A p \in Procs : SF_vars(Enter(p)) /\ WF_vars(Exit(p)) /\ WF_vars(Try(p))
S8 == Base /\ SF_vars(\E p \in Procs : Enter(p)) /\ WF_vars(\E p \in Procs : Exit(p) \/ Try(p)) /\ WF_cnt(Tick)
P4 == <>(cnt = 1)
V == <<pc, sem>>
NoLimit == TRUE
====
