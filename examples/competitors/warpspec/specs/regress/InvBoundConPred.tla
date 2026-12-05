---- MODULE InvBoundConPred ----
\* An invariant bound under a CONSTRAINT checked at run time (x \in 0..2 folds into no
\* bound). The checker prunes on it before checking invariants, where TLC checks them
\* first, so x = 3 widened past Inv's bound would be pruned and its violation missed:
\* the bound stays as written and x = 3 stops the run as an overflow
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 3 \/ (x < 1 /\ x' = x + 1)
Inv == x <= 1
Limit == x \in 0..2
====
