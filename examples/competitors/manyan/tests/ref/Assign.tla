---- MODULE Assign ----
\* Forms TLC gives a variable its next value by, beside x' = e and
\* x' \in S: x' \subseteq S, each subset of S, and a primed name behind
\* a LET.
EXTENDS Naturals, FiniteSets
VARIABLES x, n
Init == x = {} /\ n = 0
Next == \/ n = 0 /\ x' \subseteq {1, 2} /\ x' # {1} /\ (LET m == n' IN m) = 1
        \/ n = 1 /\ UNCHANGED x /\ LET m == n' IN m = Cardinality(x) + 1
Inv == n = 2 => x = {1, 2}
====
