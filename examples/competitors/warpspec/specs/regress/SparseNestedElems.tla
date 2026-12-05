---- MODULE SparseNestedElems ----
\* A set literal of runtime values clashes as the constant set it holds, so {{b}} with b
\* TRUE against a member's {{1}} is TLC's evaluation error
EXTENDS Naturals
VARIABLES s, b
Init == s = {} /\ b = TRUE
Next == s' = {[a |-> 1, v |-> {{1}}]} /\ UNCHANGED b
TypeOK == /\ s \subseteq [a : 1..1000, v : SUBSET SUBSET (1..2)]
          /\ b \in BOOLEAN
Inv == [a |-> 1, v |-> {{b}}] \notin s
====
