---- MODULE OpSubstN ----
EXTENDS Naturals
CONSTANT G(_)
Apply(Op(_), x) == Op(x)
Twice(x) == G(G(x))
Ap(x) == Apply(G, x)
====
