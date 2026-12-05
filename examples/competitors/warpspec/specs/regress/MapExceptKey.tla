---------------------------- MODULE MapExceptKey ----------------------------
\* TLC looks an EXCEPT key up by comparing it with the domain's keys, tuples element by
\* element, and stops on a pair it cannot compare, such as 0 and "a" in <<0>> and <<"a">>
EXTENDS Integers
VARIABLE f
Init == f \in {<<>>, [i \in {<<0>>} |-> 4]}
Next == UNCHANGED f
\* tuples of two lengths are unequal before their elements are compared
Holds == DOMAIN f /= {} => [f EXCEPT ![<<"a", 1>>] = 5] = f
Inner == DOMAIN f /= {} => [f EXCEPT ![<<"a">>] = 5] = f
=============================================================================
