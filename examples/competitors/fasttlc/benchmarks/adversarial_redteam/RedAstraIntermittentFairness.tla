---- MODULE RedAstraIntermittentFairness ----
VARIABLES ready, done
vars == <<ready,done>>
Init == /\ ready = FALSE /\ done = FALSE
Tick == /\ ready' = ~ready /\ UNCHANGED done
Take == /\ ready /\ ~done /\ done' = TRUE /\ UNCHANGED ready
Next == Tick \/ Take
Spec == Init /\ [][Next]_vars /\ WF_vars(Tick)
Distinguish == WF_vars(Take) => SF_vars(Take)
====
