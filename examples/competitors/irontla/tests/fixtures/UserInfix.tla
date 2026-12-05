---- MODULE UserInfix ----
EXTENDS Naturals
VARIABLE x
a ++ b == a + b + 1
Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x
Inv == (2 ++ 3) = 6 /\ (x ++ 1) = x + 2
====
