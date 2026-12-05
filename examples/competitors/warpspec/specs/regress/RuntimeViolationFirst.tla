---- MODULE RuntimeViolationFirst ----
\* The first initial state's successor fails Inv, so TLC stops there: it never expands the
\* second, which would deadlock, and prints nothing for it
EXTENDS Naturals, TLC
VARIABLE x
Init == x \in {0, 1}
Next == PrintT(<<"next", x>>) /\ x = 0 /\ x' = 2
Inv == x # 2
====
