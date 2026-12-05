---------------------------- MODULE MapVariantEq ----------------------------
\* a record of one of several field sets compared with a map on strings, and a map stored
\* from a value TypeOK lets be none, which no reachable state holds
EXTENDS Integers
CONSTANT none
VARIABLES v, d, f, g
TypeOK == /\ v \in ([a : Int] \cup [a : Int, b : Int])
          /\ g \in {none, [i \in {0} |-> 4]}
Init == /\ v = [a |-> 1]
        /\ d \in {{"a"}, {"a", "b"}}
        /\ f \in {[i \in {0} |-> 4], [i \in {0, 1} |-> 4]}
        /\ g = [i \in {0} |-> 4]
Next == /\ f' = g
        /\ UNCHANGED <<v, d, g>>
Inv == d = {"a"} => v = [i \in d |-> 1]
=============================================================================
