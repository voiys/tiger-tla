--------------------------- MODULE MapMixedTrace ----------------------------
\* a function over a universe of strings and other keys prints as TLC prints it: a record
\* where every key in its domain is a name
EXTENDS Integers
CONSTANT m
VARIABLE f
Init == f \in {[i \in {m} |-> 3], [i \in {m, 0} |-> 4]}
Next == f' = [i \in {"a"} |-> 3]
Inv == m \in DOMAIN f
=============================================================================
