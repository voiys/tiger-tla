---- MODULE FairScopeC ----
VARIABLES a, b
Step == a' = 1 /\ b' = 2
Read == a
Identity(T) == T
Fair(A) == WF_a(A)
Own == WF_a(Step)
Init == a = 0 /\ b = 0
Next == UNCHANGED <<a, b>>
Spec == Init /\ [][Next]_<<a, b>> /\ WF_a(Step)
====
