---------------------------- MODULE ParamPassOp ----------------------------
\* An operator constant a parameterized instance substitutes by a LAMBDA that
\* reads the parameter, both applied and passed to another operator
EXTENDS Naturals

VARIABLE x

---- MODULE Ops ----
CONSTANT F(_)
VARIABLE y
Twice(G(_), a) == G(G(a))
Direct == F(1)
Passed == Twice(F, 1)
====

P(k) == INSTANCE Ops WITH F <- LAMBDA v : k + v, y <- x

Init == x = 0

Next == x < 6 /\ x' = x + P(2)!Direct /\ P(1)!Passed = 3

Inv == x \in {0, 3, 6}
==========================================================================
