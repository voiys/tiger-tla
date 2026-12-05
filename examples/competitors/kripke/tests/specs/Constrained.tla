----------------------------- MODULE Constrained -----------------------------
\* -dump dot,constrained: the step to x = 2, outside the constraint, drawn
\* with the constraint's place as its label and the state filled.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 4 /\ x' = x + 1
Small == x < 2
=============================================================================
