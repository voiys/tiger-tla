---- MODULE SelectorFn ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
F[i \in 1..2] == i + x
Inv == DOMAIN (F!:) = 1..2
====
