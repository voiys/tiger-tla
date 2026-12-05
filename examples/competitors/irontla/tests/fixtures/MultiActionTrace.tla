---- MODULE MultiActionTrace ----
EXTENDS Naturals
VARIABLE val
Init == val = 0
StepA == val = 10 /\ val' = 11
StepB(x) == val = 0 /\ val' = x
Next == StepA \/ (\E x \in {1, 2} : StepB(x))
Spec == Init /\ [][Next]_val
Inv == val < 2
====
