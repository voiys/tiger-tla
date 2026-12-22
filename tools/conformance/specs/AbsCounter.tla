---- MODULE AbsCounter ----
EXTENDS Integers
VARIABLE c

Init == c = 0
Next == c < 3 /\ c' = c + 1
Spec == Init /\ [][Next]_c
====
