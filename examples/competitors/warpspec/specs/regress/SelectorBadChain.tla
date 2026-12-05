---- MODULE SelectorBadChain ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
F(p) == p + x
Alias == F(1)!2
Inv == Alias!1 = x
====
