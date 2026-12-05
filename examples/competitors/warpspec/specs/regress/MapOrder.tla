---------------------------- MODULE MapOrder ----------------------------
\* TLC decides these without reaching what it cannot evaluate: a function's values compare
\* in key order up to the first that differs, [x \in S |-> e][k] evaluates e at k alone
\* with x in S, an EXCEPT key's kind may follow the domain's, and a set of functions of
\* one shape sorts without error however many it holds
EXTENDS Integers, FiniteSets
VARIABLES d, k, b
Init == /\ d \in {{0}, {0, 1}}
        /\ k \in d
        /\ b \in BOOLEAN
Next == UNCHANGED <<d, k, b>>
Listed == [i \in d |-> IF i = 0 THEN 3 ELSE [j \in d |-> 4]]
            \notin {[i \in {0, 1} |-> IF i = 0 THEN 5 ELSE 7]}
Direct == [i \in 0..2 |-> 0 \div (1 - i)][2 * k] = 0
Wide == Cardinality([i \in d |-> 0..(200 * i)][k]) = 200 * k + 1
ExceptKind == LET K == IF b THEN 0 ELSE "a"
                  F == [i \in IF b THEN {0} ELSE {"a"} |-> 4]
              IN [F EXCEPT ![K] = 5][K] = 5
Sort65 == \E g \in {[i \in d |-> v] : v \in 0..64} : g[0] = 0
Holds == Listed /\ Direct /\ Wide /\ ExceptKind /\ Sort65
=============================================================================
