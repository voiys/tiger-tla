---- MODULE RecArity ----
EXTENDS Naturals
VARIABLE x
RECURSIVE SumCount
SumCount(S) == IF S = {} THEN 0 ELSE 1 + SumCount(S \ {CHOOSE e \in S : TRUE})
Init == x = 0
Next == x' = x
Spec == Init /\ [][Next]_x
Inv == SumCount({1, 2}) = 2
====
