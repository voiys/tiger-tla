---- MODULE SparseEqSizeKind ----
\* Sets of one size are compared member by member, so a set of one Boolean against a sparse
\* set of one integer is TLC's evaluation error
EXTENDS Naturals
VARIABLES a, b
Init == a = BOOLEAN /\ b = {1}
Next == a' = {TRUE} /\ UNCHANGED b
TypeOK == /\ a \subseteq BOOLEAN
          /\ b \subseteq 0..9999
Inv == a # b
====
