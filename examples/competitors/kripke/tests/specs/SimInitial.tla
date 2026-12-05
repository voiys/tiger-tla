---------------------------- MODULE SimInitial ----------------------------
\* A property's initial condition, which an exhaustive search checks and a
\* simulation, as TLC's, does not.
EXTENDS Naturals
VARIABLE x
Init == x \in {0, 1}
Next == x' = x
Zero == x = 0
=============================================================================
