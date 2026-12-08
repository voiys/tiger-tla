---- MODULE Constrained ----
\* TLC's state and action constraints: states outside are found, not
\* explored, and an initial state outside is no state of the model.
EXTENDS Naturals
VARIABLE x
Init == x \in {0, 1, 7}
Next == x' = x + 2
Small == x < 5
NoJumpFrom2 == ~(x = 2 /\ x' = 4)
Inv == x # 5
====
