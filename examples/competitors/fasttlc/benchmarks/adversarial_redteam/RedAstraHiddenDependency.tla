---- MODULE RedAstraHiddenDependency ----
EXTENDS Naturals
VARIABLES gate, x
Init == /\ gate = TRUE /\ x = 0
Next == /\ UNCHANGED gate /\ x' = 1 - x
Accept(n) == LET Allowed == {0} IN n \in Allowed
CurrentOK == Accept(x)
Inv == /\ gate \in BOOLEAN
       /\ (gate => CurrentOK)
====
