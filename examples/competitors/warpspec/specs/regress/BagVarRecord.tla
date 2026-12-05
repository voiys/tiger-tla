---- MODULE BagVarRecord ----
EXTENDS Naturals, Bags
VARIABLE R
Init == R \in {[a |-> 1, b |-> 0], [a |-> 1]}
Next == UNCHANGED R
TypeOK == R \in ([a : Nat, b : Nat] \cup [a : Nat])
Inv == IsABag(R) = (DOMAIN R = {"a"})
InvValue == ~IsABag(<<R>>)
====
