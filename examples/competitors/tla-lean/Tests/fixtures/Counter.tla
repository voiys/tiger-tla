---- MODULE Counter ----
EXTENDS Naturals
VARIABLE x

Init == x = 0
Inc == x < 5 /\ x' = x + 1
Next == Inc

Small == x < 3
====
