---- MODULE SelectorChain ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Q == x + 0
Alias == Q!1
Inv == Alias!1 = x
====
