---- MODULE WfIntermittentLasso ----
EXTENDS Naturals
VARIABLES gate, done
vars == <<gate, done>>

Init == gate = 0 /\ done = FALSE

Toggle == ~done /\ gate' = 1 - gate /\ UNCHANGED done
Win    == ~done /\ gate = 1 /\ done' = TRUE /\ UNCHANGED gate
Stutter == done /\ UNCHANGED vars

Next == Toggle \/ Win \/ Stutter
Spec == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ WF_vars(Win)

TypeOK == gate \in {0, 1} /\ done \in BOOLEAN
EventuallyDone == <>done
====
