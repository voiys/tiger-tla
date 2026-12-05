---- MODULE SelectorLambda ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Apply(F(_)) == F(0)
Use(F(_), v) == F(v)
D == Apply(LAMBDA z : z + x)
Inv == Use(D!1, 1) = x + 1
====
