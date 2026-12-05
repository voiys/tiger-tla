---- MODULE ContinueAll ----
EXTENDS Integers
VARIABLES s
Init == s = 0
Next == UNCHANGED s
\* the initial state violates both invariants; TLC -continue reports both
Inv1 == s # s
Inv2 == s # s
====
