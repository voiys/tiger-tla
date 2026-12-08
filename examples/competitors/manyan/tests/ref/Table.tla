---- MODULE Table ----
\* Constant operators the configuration gives row by row: F by its rows,
\* G by C's, substituted.
EXTENDS Naturals
CONSTANTS F(_), C(_, _)
G(a, b) == a + b
VARIABLE x
Init == x = 0
Next == x' = F(x)
Inv == G(x, 0) = 0
====
