---------------------------- MODULE MapTupleKey ----------------------------
\* a tuple bound beside another bound keys the function by a pair whose first component
\* is the tuple, both where the domain varies and where it is fixed
EXTENDS Integers
VARIABLE d
Init == d \in {{<<1, 2>>}, {<<1, 2>>, <<3, 4>>}}
Next == UNCHANGED d
Inv == /\ DOMAIN [<<x, y>> \in d, z \in {0} |-> x + y + z] = {<<e, 0>> : e \in d}
       /\ [<<x, y>> \in d, z \in {0} |-> x + y + z][<<<<1, 2>>, 0>>] = 3
       /\ DOMAIN [<<x, y>> \in {<<1, 2>>}, z \in {0} |-> x] = {<<<<1, 2>>, 0>>}
=============================================================================
