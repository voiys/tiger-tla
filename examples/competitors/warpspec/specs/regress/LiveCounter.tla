---- MODULE LiveCounter ----
\* A counter that climbs to N and then may reset; liveness passes only with fairness
EXTENDS Naturals
CONSTANT N
VARIABLE x

Init == x = 0
Inc == x < N /\ x' = x + 1
Reset == x = N /\ x' = 0
Next == Inc \/ Reset
vars == <<x>>

Fair == Init /\ [][Next]_vars /\ WF_vars(Next)
Unfair == Init /\ [][Next]_vars

ReachesN == <>(x = N)
InfOftenZero == []<>(x = 0)
ZeroLeadsToN == (x = 0) ~> (x = N)
Steps == [][x' = x + 1 \/ x' = 0]_vars
StaysLow == <>[](x < N)
OnlyInc == [][x' = x + 1]_vars
StartsHigh == x = N /\ []<>(x = 0)
====
