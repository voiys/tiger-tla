---- MODULE AbstractCounter ----
EXTENDS Naturals
VARIABLE c
Init == c = 0
Next == c' = IF c < 2 THEN c + 1 ELSE 0
Spec == Init /\ [][Next]_c
====
