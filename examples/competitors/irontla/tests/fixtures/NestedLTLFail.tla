---- MODULE NestedLTLFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\ [][Next]_x
P1 == (<>[](x = 0)) => ([]<>(x = 1))
====
