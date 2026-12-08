---- MODULE BagScope ----
\* Bags instances Naturals LOCAL-ly: extending it gives no + and no
\* Cardinality, so this module's Ok has no meaning (SANY: unknown operator).
EXTENDS Bags
VARIABLE x
Init == x = EmptyBag
Next == UNCHANGED x
Ok == Cardinality(BagToSet(x)) = 0
====
