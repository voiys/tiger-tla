---- MODULE BagNonFunction ----
EXTENDS Bags
VARIABLE x
Init == x \in {0, 1}
Next == UNCHANGED x
Inv == ~IsABag(x)
====
