---- MODULE LivenessFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x \/ x' = x
Spec == Init /\ [][Next]_x
Live == []<>(x = 1)
====
