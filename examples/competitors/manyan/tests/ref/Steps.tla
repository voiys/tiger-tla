---- MODULE Steps ----
\* Counter's Step substituted by LAMBDA, by a parameter's LAMBDA, and by
\* an operator's name.
EXTENDS Naturals
VARIABLE v
Twice(a, b) == b = 2 * a + 1
I == INSTANCE Counter WITH Step <- LAMBDA a, b : b = a + 1
J(k) == INSTANCE Counter WITH Step <- LAMBDA a, b : b = a + k
K == INSTANCE Counter WITH Step <- Twice
Init == v = 0
Next == I!Next \/ J(3)!Next \/ K!Next
====
