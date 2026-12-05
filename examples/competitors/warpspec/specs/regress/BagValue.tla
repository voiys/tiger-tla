---- MODULE BagValue ----
EXTENDS Bags
VARIABLE x
Init == x \in {{"a"}, {"b"}}
Next == UNCHANGED x
Inv == ~IsABag(<<x>>) /\ ~IsABag(x)
====
