---- MODULE RuntimePrintPrunedFamily ----
\* RuntimePrintPruned with a family slot that also writes a register: Inv fails on x = 3,
\* which Con prunes, and each step still prints and writes once
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == \E i \in 1..2 : x < 4 /\ PrintT(<<"step", x, i>>) /\ TLCSet(1, x) /\ x' = x + i
Con == x < 2
Inv == x # 3
====
