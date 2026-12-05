---- MODULE StatelessInit ----
EXTENDS Naturals
ASSUME 1 + 1 = 2
Init == TRUE
Spec == Init /\ [][TRUE]_<<>>
====
