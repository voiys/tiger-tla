--------------------------- MODULE MapNestedClash ---------------------------
\* maps whose values are tuples: TLC compares two tuples element by element up to the first
\* that differs, and stops on an integer and a string it reaches
EXTENDS Integers
VARIABLES d, x
Init == /\ d \in {{0}, {0, 1}}
        /\ x \in 1..2
Next == UNCHANGED <<d, x>>
Clash == [i \in d |-> <<x>>] /= [i \in d |-> <<"a">>]
Holds == [i \in d |-> <<x, 1>>] /= [i \in d |-> <<3, "a">>]
=============================================================================
