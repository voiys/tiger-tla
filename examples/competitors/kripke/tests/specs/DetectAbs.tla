---------------------------- MODULE DetectAbs ----------------------------
\* An abstract detector whose fairness assigns its variable `seen`, which
\* Detect substitutes with an expression of its own variables.
VARIABLES on, seen

Init   == on \in BOOLEAN /\ seen = FALSE
Detect == ~on /\ seen' = TRUE /\ UNCHANGED on
Stop   == on /\ on' = FALSE /\ UNCHANGED seen
Next   == Detect \/ Stop
Spec   == Init /\ [][Next]_<<on, seen>> /\ WF_<<on, seen>>(Detect)
======================================================================
