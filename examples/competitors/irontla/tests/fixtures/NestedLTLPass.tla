---- MODULE NestedLTLPass ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
P1 == (<>[](x \in {0, 1})) => ([]<>(x = 1))
P2 == []<>(<<Next>>_x)
====
