---- MODULE UnsupportedTemporal ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = IF x < 3 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x
BadProp == \E y \in {1, 2} : []<>(x = y)
====
