---- MODULE SparseSubsetKind ----
\* Once a holds a Boolean, a \subseteq b compares it with b's integers, TLC's evaluation error
EXTENDS Naturals
VARIABLES a, b
Init == a = {} /\ b = {1}
Next == a' = {TRUE} /\ UNCHANGED b
TypeOK == /\ a \subseteq BOOLEAN
          /\ b \subseteq 0..9999
Inv == a \subseteq b \/ a = {TRUE}
====
