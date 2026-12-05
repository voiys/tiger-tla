---- MODULE FunKeyLater ----
\* RecordKeyLater for functions: the domains 1..2 and {1, 3} differ before TLC compares "s"
\* with 0
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [i \in 1..2 |-> IF i = 1 THEN "s" ELSE x] # [i \in {1, 3} |-> 0]
====
