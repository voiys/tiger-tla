---- MODULE Flip ----
\* A violation only a fair behavior shows: the counterexample must flip
\* forever, not stutter, though stuttering keeps x = 1 as long.
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
P == <>[](x = 0)
====
