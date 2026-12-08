---- MODULE RedAstraActionPrefix ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (IF x < 2 THEN x + 1 ELSE 2)
Spec == Init /\ [][Next]_x
Allowed == x' = 1
EdgeProperty == [][Allowed]_x
====
