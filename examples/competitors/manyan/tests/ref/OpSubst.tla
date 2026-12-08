---- MODULE OpSubst ----
\* An operator constant G(_) of an instance substituted by an operator: a
\* definition, the instance's parameter, a LAMBDA; G applied, and G alone
\* as an argument.
EXTENDS Naturals
Double(x) == 2 * x
I(F(_)) == INSTANCE OpSubstN WITH G <- F
J == INSTANCE OpSubstN WITH G <- Double
K == INSTANCE OpSubstN WITH G <- LAMBDA y : y + 5
ASSUME I(Double)!Twice(1) = 4
ASSUME I(LAMBDA y : y + 5)!Twice(1) = 11
ASSUME I(Double)!Ap(3) = 6
ASSUME J!Twice(1) = 4
ASSUME J!Ap(3) = 6
ASSUME K!Ap(3) = 8
====
