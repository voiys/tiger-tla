---------------------------- MODULE MapTypedKeys ----------------------------
\* domains of model values: TLC orders model values in an order the run does not know, so
\* where the domains differ in a typed model value that may meet one of another type the
\* run stops, while typed values of one type, or untyped ones, are only unequal
EXTENDS Integers
CONSTANTS A_a, A_b, B_b, z, y
VARIABLE d
Init == d \in {{A_a, z}, {A_a}}
Next == UNCHANGED d
Same == [i \in d |-> 0] /= [i \in {A_b, y} |-> 0]
Other == [i \in d |-> 0] /= [i \in {B_b, y} |-> 0]
=============================================================================
