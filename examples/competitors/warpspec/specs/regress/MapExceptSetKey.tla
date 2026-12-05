--------------------------- MODULE MapExceptSetKey --------------------------
\* an EXCEPT key that is a runtime set of sets: TLC compares it with the domain's keys member
\* by member, which sets of integers pass without error
EXTENDS Integers
VARIABLES f, k
Init == /\ f \in {[i \in {{{0}}} |-> 3], [i \in {{{0}}, {{1}}} |-> 3]}
        /\ k \in {{{0}}, {{1}}}
Next == UNCHANGED <<f, k>>
Inv == [f EXCEPT ![k] = 3] = f
=============================================================================
