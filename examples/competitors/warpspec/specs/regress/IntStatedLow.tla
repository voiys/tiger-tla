---- MODULE IntStatedLow ----
\* the invariant's lower bound replaces the one Init gives x, and x keeps its room above
\* Init's values, so 16 is encoded
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' \in {0, 16}
Inv == x >= -20
====
