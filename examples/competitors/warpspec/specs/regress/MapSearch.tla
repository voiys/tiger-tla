---------------------------- MODULE MapSearch ----------------------------
\* TLC searches a set literal in the order the spec writes it, stopping at the first equal
\* element, and a runtime set only among the members it holds, so a map is never compared
\* with an element the search does not reach. A literal set of maps can be ranged over
EXTENDS Naturals
VARIABLES d, s, h
F == [i \in d |-> 1]
A == [k \in {0} |-> 1]
B == [k \in {"a"} |-> 1]
Init == /\ d \in {{0}, {0, 1}}
        /\ \/ h = A /\ s = {A}
           \/ h = B /\ s = {B}
Next == UNCHANGED <<d, s, h>>
G == [i \in d \cup {2} |-> 0]
Literal == F \in {F, 0}
LiteralLate == F \in {0, F}
Runtime == h \in s
Range == \A f \in {F, G} : \A k \in DOMAIN f : f[k] \in 0..1
Holds == Literal /\ Runtime /\ Range
=============================================================================
