---- MODULE RuntimePrintPruned ----
\* Next prints, and Inv fails on x = 2, which Con prunes; TLC still checks Inv there, so the
\* run stops on it, having printed each step once
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 3 /\ PrintT(<<"step", x>>) /\ x' = x + 1
Con == x < 2
Inv == x < 2
====
