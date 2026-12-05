---- MODULE Hidden ----
(* A VIEW that hides a variable the steps change. The search keeps one state for each value of the
   view, and a step may lead to a state that is not the one kept: the step back to x = 0 leaves h
   as it is, while the state kept for x = 0 has h = 0. Temporal properties are evaluated on the
   states the steps really lead to (as TLC does): only there does Back happen at all. Used by
   test/liveness.test.ts. *)
EXTENDS Naturals
VARIABLES x, h
vars == <<x, h>>
Init == x = 0 /\ h = 0
Up == x < 3 /\ x' = x + 1 /\ h' = 1 - h
Back == x = 3 /\ x' = 0 /\ h' = h
Next == Up \/ Back
Spec == Init /\ [][Next]_vars /\ WF_vars(Up) /\ WF_vars(Back)
V == x
Round == []<>(x = 0)
Low == []<>(x = 3 /\ h = 0)
====
