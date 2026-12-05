---- MODULE ActionPropFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == IF x < 2 THEN x' = x + 1 ELSE x' = 0
Spec == Init /\ [][Next]_x
Mono == [][x' >= x]_x
====
