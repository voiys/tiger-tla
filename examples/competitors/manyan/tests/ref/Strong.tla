---- MODULE Strong ----
\* B is enabled only every other step: weak fairness does not force it,
\* strong fairness does.
EXTENDS Naturals
VARIABLES x, y
vars == <<x, y>>
Init == x = 0 /\ y = FALSE
A == x' = 1 - x /\ UNCHANGED y
B == x = 0 /\ y' = TRUE /\ UNCHANGED x
Weak == Init /\ [][A \/ B]_vars /\ WF_vars(A) /\ WF_vars(B)
Spec == Init /\ [][A \/ B]_vars /\ WF_vars(A) /\ SF_vars(B)
P == <>y
====
