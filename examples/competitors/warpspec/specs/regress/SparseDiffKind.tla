---- MODULE SparseDiffKind ----
\* Once a holds a Boolean, a \ b compares it with b's integers, TLC's evaluation error
EXTENDS Naturals
VARIABLE a, b
Init == a = {} /\ b = {0}
Next == a' = {TRUE} /\ UNCHANGED b
TypeOK == /\ a \subseteq BOOLEAN
          /\ b \subseteq 0..9999
Inv == a \ b = a
====
