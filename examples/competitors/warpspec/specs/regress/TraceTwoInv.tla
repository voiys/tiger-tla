---- MODULE TraceTwoInv ----
\* Two invariants fail at the same depth, so a trace must lead to the one the run reported
\* even when the other has the lower code
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 \/ x' = 2
A == x # 2
B == x # 1
====
