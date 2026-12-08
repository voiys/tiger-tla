---- MODULE SplitPrime ----
\* The filter's predicate reads D' from the LET, which TLC evaluates in the next state, where
\* s' = {1}; each initial state has one successor
EXTENDS Integers, FiniteSets
VARIABLE s
Init == s \in {{0}, {1}}
Next == /\ s' = {1}
        /\ LET D == s
           IN Cardinality({f \in [D -> {0}] : D' = {1}}) = 1
Inv == s \subseteq {0, 1}
====
