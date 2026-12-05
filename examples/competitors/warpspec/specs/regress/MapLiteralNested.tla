-------------------------- MODULE MapLiteralNested --------------------------
\* a record holding a map, searched for in a set literal: TLC stops at the first equal
\* member, so G, whose values it cannot compare with f's, is compared only past an unequal one
EXTENDS Integers
VARIABLE f
Init == f \in {[i \in {0} |-> 1], [i \in {0, 1} |-> 1]}
Next == UNCHANGED f
G == [i \in DOMAIN f |-> "a"]
Holds == [a |-> f] \in {[a |-> f], [a |-> G]}
Late == [a |-> [i \in DOMAIN f |-> 2]] \in {[a |-> f], [a |-> G]}
=============================================================================
