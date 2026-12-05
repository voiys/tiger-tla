--------------------------- MODULE MapLiteralFirst ---------------------------
\* TLC searches a set literal in the order the spec writes it and stops at the first equal
\* member, so G, whose values it cannot compare with 1 or 2, is reached only past an
\* unequal one
EXTENDS Integers
VARIABLE f
Init == f \in {<<>>, [i \in {0} |-> 1]}
Next == UNCHANGED f
G == [j \in DOMAIN f |-> "a"]
Holds == DOMAIN f = {0} => [i \in {0} |-> 1] \in {[i \in {0} |-> 1], G}
Late == DOMAIN f = {0} => [i \in {0} |-> 2] \in {[i \in {0} |-> 1], G}
=============================================================================
