---- MODULE VarRecordDomain ----
EXTENDS Naturals, FiniteSets
VARIABLE R
Init == R \in {[a |-> 1, b |-> 0], [a |-> 1]}
Next == R' = IF "b" \in DOMAIN R THEN [a |-> 2] ELSE [a |-> 1, b |-> 3]
Inv == /\ Cardinality(DOMAIN R) \in {1, 2}
       /\ ("b" \in DOMAIN R) = (DOMAIN R = {"a", "b"})
       /\ \A f \in DOMAIN R : R[f] \in 0..3
Bad == DOMAIN R # {"a"}
====
