----------------------------- MODULE Hypothesis -----------------------------
\* A temporal formula in the specification beyond its fairness, which TLC
\* checks the properties under: every behavior here ends in x = 2 for ever.
EXTENDS Naturals

VARIABLE x

Init == x = 0
Next == x' \in {0, 1, 2}
Spec == Init /\ [][Next]_x /\ <>[](x = 2)

Reaches == <>(x = 2)
Recurs == []<>(x = 0)
=============================================================================
