---- MODULE FunAsRecord ----
\* A function on strings is the record of those fields, as TLC holds them equal: testing
\* one against a record set, listed or described, constant or runtime, or against a
\* sparse set of records, goes field by field as it does for a record
EXTENDS Naturals, FiniteSets
VARIABLES x, s
R == [a : 1..100, b : 1..100]
F == [k \in {"a", "b"} |-> x]
Init == x \in 1..2 /\ s = {[a |-> 1, b |-> 1], [a |-> 2, b |-> 2]}
Next == /\ x' \in 1..3
        /\ s' = s
TypeOK == /\ x \in 0..9
          /\ s \subseteq R
          /\ Cardinality(s) <= 2
Inv == /\ (F \in [a : 1..2, b : 1..2]) = (x <= 2)
       /\ (F \in [a : 1..9, b : 1..9])
       /\ (F \in [a : 1..x, b : 1..x])
       /\ (F \in s) = (x <= 2)
       /\ (F \in R)
Out == F \notin [a : 1..2, b : 1..2]
====
